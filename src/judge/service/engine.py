"""Двигатели судьи: как из работы и критерия получается вердикт.

Шаги общие для всех двигателей (раздел 2.2): улики по критерию → ответ
модели → правило решения → сомнение модели сильнее. Отличается сбор
улик. У B0 это поиск кусков работы по словам критерия, без агента и
песочницы. У MVP платформы это разведчик в песочнице; его код закрыт и
подключается через ``JUDGE_ENGINE=модуль:фабрика``.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import shutil
import tempfile
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from judge import b0
from judge.service.models import Criterion, Quote, State, Task, Verdict, Work

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from judge.service.llm import LLM

log = logging.getLogger("judge.service")

GIT_TIMEOUT = 120
# работа студента недоверенная: только https, без сабмодулей по другим
# протоколам, без запросов пароля и без чужих настроек git
GIT_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ALLOW_PROTOCOL": "https",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "PATH": "/usr/bin:/bin:/usr/local/bin",
}


class Engine(Protocol):
    async def judge(self, task: Task, work: Path) -> list[Verdict]: ...


@asynccontextmanager
async def checkout(work: Work) -> AsyncGenerator[Path]:
    """Работа во временной папке: файлами из задания или из git на коммите."""
    root = Path(tempfile.mkdtemp(prefix="judge-"))
    try:
        if work.files is not None:
            await asyncio.to_thread(_write, root, work.files)
        elif work.repo is not None:
            # «--» и --end-of-options: адрес и коммит не читаются как опции git
            await _git(
                "clone", "--quiet", "--filter=blob:none", "--", work.repo.url, str(root)
            )
            where = ("-C", str(root))
            await _git(
                *where, "checkout", "--quiet", "--end-of-options", work.repo.commit
            )
            await asyncio.to_thread(_drop_links, root)
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _write(root: Path, files: dict[str, str]) -> None:
    base = root.resolve()
    for rel, text in files.items():
        path = (root / rel).resolve()
        # путь из задания не выходит за папку работы
        if not path.is_relative_to(base):
            raise ValueError(f"путь вне работы: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")


def _drop_links(root: Path) -> None:
    """Симлинки из репозитория убираем: через них модель прочла бы файлы сервера."""
    for path in root.rglob("*"):
        if path.is_symlink():
            path.unlink()


async def _git(*args: str) -> None:
    cmd = next(a for a in args if a in ("clone", "checkout"))
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        env=GIT_ENV,
    )
    try:
        _, err = await asyncio.wait_for(proc.communicate(), GIT_TIMEOUT)
    except TimeoutError:
        raise RuntimeError(f"git {cmd} не уложился в потолок времени") from None
    finally:
        # отмена проверки или потолок: git не должен жить дальше без нас
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        # вывод git в ответ не отдаём: в нём бывают строки чужих файлов
        log.warning("git %s: %s", cmd, err.decode(errors="replace")[-500:])
        raise RuntimeError(f"git {cmd} завершился с кодом {proc.returncode}")


class B0:
    """Открытый бейзлайн из раздела 2.2 с правилом решения и передачей сомнения.

    ``samples`` ответов на критерий: вердикт выносится, если совпали
    хотя бы два, иначе «не уверен». При температуре 0 хватает одного.
    «Закрыт» без цитаты, найденной в работе, становится «не уверен»
    (ФТ-3). Сомнение уходит модели ``escalate_model``, если она задана.
    """

    def __init__(
        self,
        llm: LLM,
        model: str,
        escalate_model: str = "",
        samples: int = 1,
        criteria_at_once: int = 8,
    ) -> None:
        self.llm, self.model, self.escalate_model = llm, model, escalate_model
        self.samples, self.criteria_at_once = samples, criteria_at_once

    async def judge(self, task: Task, work: Path) -> list[Verdict]:
        # работа режется один раз на все критерии
        chunks = await asyncio.to_thread(b0.chunks_of, work)
        # потолок на одну проверку: большая работа не забирает себе всю квоту,
        # общий потолок на сервис держит клиент модели
        sem = asyncio.Semaphore(self.criteria_at_once)
        # TaskGroup: упал один критерий, остальные отменяются и не тратят квоту
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(self._one(c, chunks, sem)) for c in task.criteria]
        return [t.result() for t in tasks]

    async def _one(
        self, c: Criterion, chunks: list[b0.Chunk], sem: asyncio.Semaphore
    ) -> Verdict:
        crit = c.model_dump()
        picked = b0.pick(chunks, crit)
        text = b0.prompt(crit, picked)
        async with sem:
            v = await self._decide(c.id, self.model, text, picked, self.samples)
            if v.state == State.unsure and self.escalate_model:
                strong = await self._decide(c.id, self.escalate_model, text, picked, 1)
                strong.tokens_in += v.tokens_in
                strong.tokens_out += v.tokens_out
                if strong.state != State.unsure:
                    strong.escalated = True
                    return strong
                v.tokens_in, v.tokens_out = strong.tokens_in, strong.tokens_out
        return v

    async def _decide(
        self, cid: str, model: str, text: str, picked: list[b0.Chunk], n: int
    ) -> Verdict:
        async with asyncio.TaskGroup() as tg:
            asks = [
                tg.create_task(self.llm.ask(model, b0.SYSTEM, text)) for _ in range(n)
            ]
        replies = [a.result() for a in asks]
        answers = [b0.parse(r.content) for r in replies]
        states = [b0.verify(a, picked) for a in answers]
        top, votes = Counter(states).most_common(1)[0]
        state = State(top) if n == 1 or votes >= 2 else State.unsure
        best = next((a for a, s in zip(answers, states, strict=True) if s == top), {})
        return Verdict(
            criterion=cid,
            state=state,
            reason=str(best.get("reason") or ""),
            quotes=_quotes(best, picked) if state == State.closed else [],
            tokens_in=sum(r.tokens_in for r in replies),
            tokens_out=sum(r.tokens_out for r in replies),
        )


def _quotes(answer: dict, picked: list[b0.Chunk]) -> list[Quote]:
    out = []
    for q in answer.get("quotes") or []:
        try:
            chunk = picked[int(q.get("chunk")) - 1]
        except (TypeError, ValueError, IndexError):
            continue
        out.append(Quote(path=chunk.path, line=chunk.start, text=str(q.get("text"))))
    return out


def external(spec: str, llm: LLM) -> Engine:
    """Закрытый двигатель по ``модуль:фабрика``; фабрика получает клиент модели."""
    module, _, attr = spec.partition(":")
    factory = getattr(importlib.import_module(module), attr)
    return factory(llm)
