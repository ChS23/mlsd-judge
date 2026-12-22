"""Очередь проверок и обработчики.

Поведение как у центра платформы: проверка ждёт в очереди, обработчик
берёт её, на всю проверку есть потолок времени. Сорвалась, значит
повтор с паузой; после трёх попыток проверка уходит человеку, а не
пропадает (требование «сохранность сдач» из 1.2). Хранилище в памяти:
в платформе состояние держит центр в Postgres и сдача переживает
перезапуск судьи; этот сервис при перезапуске теряет свою очередь.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from judge.service.engine import TooBig, checkout
from judge.service.models import CheckView, State, Verdict

if TYPE_CHECKING:
    from judge.service.engine import Engine
    from judge.service.models import Status, Task

log = logging.getLogger("judge.service")

MAX_ATTEMPTS = 3


@dataclass
class Item:
    id: str
    task: Task
    status: Status = "queued"
    attempt: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    verdicts: list[Verdict] = field(default_factory=list)

    def view(self) -> CheckView:
        return CheckView(
            id=self.id,
            status=self.status,
            attempt=self.attempt,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            error=self.error,
            verdicts=self.verdicts,
        )


@dataclass
class Totals:
    done: int = 0
    to_human: int = 0
    retries: int = 0
    seconds: list[float] = field(default_factory=list)
    waited: list[float] = field(default_factory=list)


class Checks:
    def __init__(
        self,
        engine: Engine,
        workers: int,
        deadline: float,
        backoff: tuple[float, ...] = (5.0, 30.0),
        max_queue: int = 1000,
        keep: float = 3600.0,
    ) -> None:
        self.engine, self.workers, self.deadline = engine, workers, deadline
        self.backoff, self.keep = backoff, keep
        self.items: dict[str, Item] = {}
        self._later: set[asyncio.Task] = set()
        self.queue: asyncio.Queue[str] = asyncio.Queue(max_queue)
        self.busy = 0
        self.totals = Totals()
        self._tasks: list[asyncio.Task] = []

    def submit(self, task: Task) -> Item:
        """Поставить проверку; полная очередь бросает ``asyncio.QueueFull``."""
        item = Item(id=uuid.uuid4().hex, task=task)
        self.queue.put_nowait(item.id)
        self.items[item.id] = item
        return item

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._work(i)) for i in range(self.workers)]

    async def stop(self) -> None:
        tasks = [*self._tasks, *self._later]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _requeue(self, item_id: str, delay: float) -> None:
        await asyncio.sleep(delay)
        # put, а не put_nowait: повтор ждёт места в очереди, а не теряется
        await self.queue.put(item_id)

    def _forget_old(self) -> None:
        """Законченные проверки держим ``keep`` секунд: клиент успеет забрать."""
        edge = time.time() - self.keep
        old = [
            i
            for i, it in self.items.items()
            if it.finished_at is not None and it.finished_at <= edge
        ]
        for i in old:
            del self.items[i]

    async def _work(self, n: int) -> None:
        while True:
            item = self.items[await self.queue.get()]
            self.busy += 1
            try:
                await self._run(item, n)
            finally:
                self.busy -= 1
                self.queue.task_done()

    async def _run(self, item: Item, n: int) -> None:
        item.attempt += 1
        item.status = "running"
        if item.started_at is None:
            item.started_at = time.time()
            self.totals.waited.append(item.started_at - item.created_at)
        try:
            async with asyncio.timeout(self.deadline), checkout(item.task.work) as w:
                item.verdicts = await self.engine.judge(item.task, w)
        except Exception as e:  # любая поломка проверки ведёт к повтору
            item.error = f"{type(e).__name__}: {e}"[:300]
            log.warning(
                "проверка %s сорвалась, попытка %d, обработчик %d: %s",
                item.id,
                item.attempt,
                n,
                item.error,
            )
            if item.attempt < MAX_ATTEMPTS and not isinstance(e, TooBig):
                self.totals.retries += 1
                item.status = "queued"
                delay = self.backoff[min(item.attempt, len(self.backoff)) - 1]
                task = asyncio.create_task(self._requeue(item.id, delay))
                self._later.add(task)
                task.add_done_callback(self._later.discard)
                return
            # попытки кончились или не помогут: каждый критерий ждёт человека,
            # сдача не теряется
            item.status = "to_human"
            item.verdicts = [
                Verdict(criterion=c.id, state=State.unsure, reason="проверка не дошла")
                for c in item.task.criteria
            ]
            self.totals.to_human += 1
        else:
            item.status, item.error = "done", None
            self.totals.done += 1
        item.finished_at = time.time()
        # без ожидания в очереди: оно в своей метрике
        self.totals.seconds.append(item.finished_at - item.started_at)
        del self.totals.seconds[:-5000]
        del self.totals.waited[:-5000]
        self._forget_old()
