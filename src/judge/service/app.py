"""HTTP-ручки сервиса судьи.

    POST /v1/checks         поставить проверку, ответ 202 с номером
    GET  /v1/checks/{id}    статус и вердикты
    GET  /health            жив ли сервис и сколько в очереди
    GET  /ready             готов ли принять проверку: 503, пока очередь полна
    GET  /metrics           счётчики в формате Prometheus

Настройки из окружения:

    JUDGE_ENGINE        b0 (по умолчанию), replay для нагрузки по следу прода
                        или модуль:фабрика закрытого двигателя
    LLM_BASE_URL        API модели вида /chat/completions; без него заглушка
    LLM_API_KEY         ключ к нему
    JUDGE_MODEL         модель судьи, mimo-v2.6-flash
    JUDGE_ESCALATE      модель для сомнений, пусто значит без передачи
    JUDGE_WORKERS       обработчиков, 4
    JUDGE_LLM_LIMIT     одновременных запросов к модели на весь сервис, 8
    JUDGE_DEADLINE      потолок на одну проверку в секундах, 2700: на проде
                        у трети проверок время больше 10 минут
    JUDGE_KEEP          сколько секунд держать законченную проверку, 3600
    JUDGE_REPO_HOSTS    откуда можно брать работы по ссылке, github.com
    JUDGE_BACKOFF       паузы перед повтором проверки, 5,30
    JUDGE_MAX_QUEUE     сколько проверок держит очередь, 1000
    LLM_RETRIES         повторов запроса к модели при 429 и сбоях, 5
    LLM_RETRY_PAUSE     первая пауза перед повтором, 2 секунды
    JUDGE_TRACE         след проверок для replay, data/eda/runs.csv
    STUB_MEDIAN         медиана задержки заглушки в секундах, 2

    uv run uvicorn judge.service.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import os
import statistics
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.datastructures import Headers

from judge.service.engine import B0, external
from judge.service.llm import OpenAICompatible, Stub

# FastAPI читает схемы во время работы, поэтому импорт не под TYPE_CHECKING
from judge.service.models import CheckView, Task  # noqa: TC001
from judge.service.queue import Checks
from judge.service.replay import Replay, load_trace

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from judge.service.engine import Engine
    from judge.service.llm import LLM


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


def build() -> tuple[LLM, Checks]:
    limit = int(_env("JUDGE_LLM_LIMIT", "8"))
    llm: LLM
    if base := os.environ.get("LLM_BASE_URL"):
        llm = OpenAICompatible(
            base,
            os.environ.get("LLM_API_KEY", ""),
            limit,
            retries=int(_env("LLM_RETRIES", "5")),
            pause=float(_env("LLM_RETRY_PAUSE", "2")),
        )
    else:
        llm = Stub(limit, median=float(_env("STUB_MEDIAN", "2")))
    spec = _env("JUDGE_ENGINE", "b0")
    engine: Engine
    if spec == "b0":
        engine = B0(
            llm,
            model=_env("JUDGE_MODEL", "mimo-v2.6-flash"),
            escalate_model=os.environ.get("JUDGE_ESCALATE", ""),
        )
    elif spec == "replay":
        trace = load_trace(Path(_env("JUDGE_TRACE", "data/eda/runs.csv")))
        engine = Replay(llm, trace, seed=int(_env("JUDGE_SEED", "0")))
    else:
        engine = external(spec, llm)
    backoff = tuple(float(x) for x in _env("JUDGE_BACKOFF", "5,30").split(","))
    checks = Checks(
        engine,
        workers=int(_env("JUDGE_WORKERS", "4")),
        deadline=float(_env("JUDGE_DEADLINE", "2700")),
        keep=float(_env("JUDGE_KEEP", "3600")),
        backoff=backoff,
        max_queue=int(_env("JUDGE_MAX_QUEUE", "1000")),
    )
    return llm, checks


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    app.state.llm, app.state.checks = build()
    app.state.checks.start()
    yield
    await app.state.checks.stop()
    if isinstance(app.state.llm, OpenAICompatible):
        await app.state.llm.aclose()


app = FastAPI(title="Судья студенческих работ", version="0.4.0", lifespan=lifespan)


MAX_BODY = 8_000_000
RETRY_AFTER = {"Retry-After": "30"}


class BodyLimit:
    """Большое тело отсекаем до разбора JSON.

    Считаем сами байты, а не верим ``Content-Length``: при передаче частями
    (``Transfer-Encoding: chunked``) этого заголовка нет.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        size = Headers(scope=scope).get("content-length", "0")
        got, parts = 0, []
        big, more = int(size) > MAX_BODY, True
        while more and not big:
            message = await receive()
            parts.append(message)
            got += len(message.get("body", b""))
            big, more = got > MAX_BODY, message.get("more_body", False)
        if big:
            refuse = JSONResponse({"detail": "задание больше 8 МБ"}, status_code=413)
            await refuse(scope, receive, send)
            return
        ready = iter(parts)

        async def replay() -> Message:
            return next(ready, None) or await receive()

        await self.app(scope, replay, send)


app.add_middleware(BodyLimit)


@app.post("/v1/checks", status_code=202)
async def submit(task: Task) -> CheckView:
    if task.work.repo is not None:
        # только известные хосты: иначе сервис ходил бы по адресам внутренней сети
        hosts = _env("JUDGE_REPO_HOSTS", "github.com").split(",")
        if urlsplit(task.work.repo.url).hostname not in hosts:
            raise HTTPException(422, "репозиторий не с разрешённого хоста")
    try:
        item = app.state.checks.submit(task)
    except asyncio.QueueFull:
        # очередь полна: клиент повторит позже, сервис не копит бесконечно
        raise HTTPException(503, "очередь проверок полна", RETRY_AFTER) from None
    return item.view()


@app.get("/v1/checks/{check_id}")
async def get(check_id: str) -> CheckView:
    item = app.state.checks.items.get(check_id)
    if item is None:
        raise HTTPException(404, "нет такой проверки")
    return item.view()


@app.get("/health")
async def health() -> dict:
    checks: Checks = app.state.checks
    return {
        "ok": True,
        "queued": checks.queue.qsize(),
        "running": checks.busy,
        "workers": checks.workers,
    }


def _q(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[int(p * 100) - 1]


@app.get("/ready")
async def ready() -> dict:
    checks: Checks = app.state.checks
    if checks.queue.full():
        raise HTTPException(503, "очередь проверок полна", RETRY_AFTER)
    return {"ok": True}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    checks: Checks = app.state.checks
    llm: LLM = app.state.llm
    t = checks.totals
    lines = [
        f"judge_queue_depth {checks.queue.qsize()}",
        f"judge_checks_running {checks.busy}",
        f'judge_checks_total{{status="done"}} {t.done}',
        f'judge_checks_total{{status="to_human"}} {t.to_human}',
        f"judge_check_retries_total {t.retries}",
        f"judge_llm_inflight {llm.stats.inflight}",
        f"judge_llm_waiting {llm.stats.waiting}",
    ]
    lines += [
        f'judge_llm_calls_total{{code="{code}"}} {n}'
        for code, n in sorted(llm.stats.calls.items())
    ]
    for name, xs in (
        ("judge_check_seconds", t.seconds),
        ("judge_queue_wait_seconds", t.waited),
        ("judge_llm_seconds", llm.stats.seconds),
    ):
        lines += [
            f'{name}{{quantile="{p}"}} {_q(xs, p):.3f}' for p in (0.5, 0.95, 0.99)
        ]
    return "\n".join(lines) + "\n"
