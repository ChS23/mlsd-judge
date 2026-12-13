"""Очередь проверок и обработчики.

Поведение как у центра платформы: проверка ждёт в очереди, обработчик
берёт её, на всю проверку есть потолок времени. Сорвалась, значит
повтор с паузой; после трёх попыток проверка уходит человеку, а не
пропадает (требование «сохранность сдач» из 1.2). Хранилище в памяти:
в платформе состояние держит центр в Postgres, здесь сервис один.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from judge.service.engine import checkout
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
    ) -> None:
        self.engine, self.workers, self.deadline = engine, workers, deadline
        self.backoff = backoff
        self.items: dict[str, Item] = {}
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
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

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
            if item.attempt < MAX_ATTEMPTS:
                self.totals.retries += 1
                item.status = "queued"
                asyncio.get_running_loop().call_later(
                    self.backoff[min(item.attempt, len(self.backoff)) - 1],
                    self.queue.put_nowait,
                    item.id,
                )
                return
            # попытки кончились: каждый критерий ждёт человека, сдача не теряется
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
        self.totals.seconds.append(item.finished_at - item.created_at)
        del self.totals.seconds[:-5000]
        del self.totals.waited[:-5000]
