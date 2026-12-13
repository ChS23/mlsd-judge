"""Нагрузочный тест сервиса судьи, два опыта. Ключей и сети не нужно.

``http``: сам сервис по HTTP. B0 на заглушке модели с короткой
задержкой; клиенты в цикле ставят проверку и опрашивают её до конца.
Видно, сколько держат ручки, очередь и обработчики без провайдера.

``wave``: волна сдач перед дедлайном. Все сдачи потока приходят разом,
каждая проверка повторяет по времени и токенам случайную проверку прода
(``data/eda/runs.csv``), подставная модель держит квоту как у тарифа и
отвечает 429 сверх неё. Время ускорено в ``SCALE`` раз и в отчёте
пересчитано обратно в минуты.

    uv run python scripts/hw4_load.py http reports/hw4
    uv run python scripts/hw4_load.py wave reports/hw4
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SCALE = 120
FAKE, SERVICE = 8091, 8092
TASK = {
    "work": {
        "files": {
            "README.md": "# Проект\n\nКак запустить: make run\n",
            "docs/glossary.md": "Глоссарий\n\nСдача: pull request по работе\n",
        }
    },
    "criteria": [
        {"id": f"c{i}", "text": t}
        for i, t in enumerate(
            [
                "В README описано, как запустить проект",
                "В репозитории есть глоссарий команды",
                "Настроена проверка на CI",
                "Есть тесты на основную логику",
            ]
        )
    ],
}


def q(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[round(p * 100) - 1]


@contextmanager
def server(app: str, port: int, env: dict[str, str], app_dir: str = "src"):
    cmd = [sys.executable, "-m", "uvicorn", app, "--app-dir", app_dir]
    cmd += ["--port", str(port), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env})  # noqa: S603
    try:
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{port}/docs", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        yield proc
    finally:
        proc.terminate()
        proc.wait(10)


def rss_mb(pid: int) -> float:
    out = subprocess.run(  # noqa: S603
        ["/bin/ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return int(out.stdout.strip() or 0) / 1024


async def poll(c: httpx.AsyncClient, cid: str, every: float) -> dict:
    while True:
        view = (await c.get(f"/v1/checks/{cid}")).json()
        if view["status"] in ("done", "to_human"):
            return view
        await asyncio.sleep(every)


# опыт 1: сервис по HTTP


async def http_step(clients: int, seconds: float) -> dict:
    submit, total, codes = [], [], {}
    stop = time.monotonic() + seconds

    async def client(c: httpx.AsyncClient) -> None:
        while time.monotonic() < stop:
            t = time.monotonic()
            r = await c.post("/v1/checks", json=TASK)
            submit.append(time.monotonic() - t)
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            if r.status_code != 202:
                await asyncio.sleep(0.1)
                continue
            view = await poll(c, r.json()["id"], 0.05)
            total.append(time.monotonic() - t)
            codes[view["status"]] = codes.get(view["status"], 0) + 1

    base = f"http://127.0.0.1:{SERVICE}"
    limits = httpx.Limits(max_connections=clients + 4)
    async with httpx.AsyncClient(base_url=base, timeout=30, limits=limits) as c:
        await asyncio.gather(*(client(c) for _ in range(clients)))
    return {
        "clients": clients,
        "checks_per_s": round(len(total) / seconds, 2),
        "submit_p50_ms": round(q(submit, 0.5) * 1000, 1),
        "submit_p95_ms": round(q(submit, 0.95) * 1000, 1),
        "check_p50_s": round(q(total, 0.5), 2),
        "check_p95_s": round(q(total, 0.95), 2),
        "codes": codes,
    }


def run_http(out: Path) -> list[dict]:
    env = {
        "JUDGE_ENGINE": "b0",
        "STUB_MEDIAN": "0.3",
        "JUDGE_WORKERS": "16",
        "JUDGE_LLM_LIMIT": "32",
        "JUDGE_MAX_QUEUE": "200",
    }
    env.pop("LLM_BASE_URL", None)
    os.environ.pop("LLM_BASE_URL", None)
    steps = []
    with server("judge.service.app:app", SERVICE, env) as proc:
        for clients in (1, 4, 16, 64, 256):
            step = asyncio.run(http_step(clients, 30))
            step["rss_mb"] = round(rss_mb(proc.pid), 1)
            print(step, flush=True)
            steps.append(step)
    save(out / "http.json", {"env": env, "seconds_per_step": 30, "steps": steps})
    return steps


# опыт 2: волна сдач


async def wave(n: int) -> dict:
    base = f"http://127.0.0.1:{SERVICE}"
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:
        t0 = time.time()
        ids = [(await c.post("/v1/checks", json=TASK)).json()["id"] for _ in range(n)]
        views = await asyncio.gather(*(poll(c, i, 0.05) for i in ids))
        metrics = (await c.get("/metrics")).text
    to_min = SCALE / 60
    total = [(v["finished_at"] - v["created_at"]) * to_min for v in views]
    wait = [(v["started_at"] - v["created_at"]) * to_min for v in views]
    tokens = sum(sum(x["tokens_in"] for x in v["verdicts"]) for v in views)
    retries = next(
        float(line.split()[-1])
        for line in metrics.splitlines()
        if line.startswith("judge_check_retries_total")
    )
    return {
        "n": n,
        "wave_minutes": round((max(v["finished_at"] for v in views) - t0) * to_min, 1),
        "check_p50_min": round(q(total, 0.5), 1),
        "check_p95_min": round(q(total, 0.95), 1),
        "wait_p50_min": round(q(wait, 0.5), 1),
        "wait_p95_min": round(q(wait, 0.95), 1),
        "done": sum(v["status"] == "done" for v in views),
        "to_human": sum(v["status"] == "to_human" for v in views),
        "check_retries": int(retries),
        "tokens_in_m": round(tokens / 1e6, 1),
        "per_check_min": sorted(round(x, 2) for x in total),
    }


def wave_run(n: int, quota: int, workers: int, limit: int) -> dict:
    fake_env = {"FAKE_QUOTA": str(quota), "FAKE_SCALE": str(SCALE)}
    env = {
        "JUDGE_ENGINE": "replay",
        "LLM_BASE_URL": f"http://127.0.0.1:{FAKE}",
        "LLM_API_KEY": "fake",
        "JUDGE_WORKERS": str(workers),
        "JUDGE_LLM_LIMIT": str(limit),
        # потолки и паузы ускорены вместе со временем модели
        "JUDGE_DEADLINE": str(45 * 60 / SCALE),
        "JUDGE_BACKOFF": f"{30 / SCALE},{120 / SCALE}",
        "LLM_RETRY_PAUSE": str(2 / SCALE),
        "LLM_RETRIES": "5",
    }
    with (
        server("fake_llm:app", FAKE, fake_env, app_dir="scripts"),
        server("judge.service.app:app", SERVICE, env),
    ):
        res = asyncio.run(wave(n))
        res["llm"] = httpx.get(f"http://127.0.0.1:{FAKE}/stats").json()
    res |= {"quota": quota, "workers": workers, "limit": limit}
    short = {k: v for k, v in res.items() if k != "per_check_min"}
    print(short, flush=True)
    return res


def run_wave(out: Path) -> list[dict]:
    runs = []
    # ограничитель: обработчиков больше квоты, потолок равен квоте или снят
    for limit in (6, 64):
        runs.append(wave_run(40, quota=6, workers=12, limit=limit) | {"exp": "limit"})
    # масштаб: квота и обработчики растут вместе, волна одного и трёх потоков
    for n in (40, 120):
        for quota in (6, 12, 24, 48):
            runs.append(wave_run(n, quota, quota, quota) | {"exp": "scale"})
    save(out / "wave.json", {"scale": SCALE, "runs": runs})
    return runs


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2])
    if what in ("http", "all"):
        run_http(out)
    if what in ("wave", "all"):
        run_wave(out)
