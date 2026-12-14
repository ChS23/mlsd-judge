"""Двигатель-повтор для нагрузочного теста: проверки как на проде.

Каждая проверка берёт случайную запись из следа проверок прода
(``data/eda/runs.csv``: минуты и токены одной проверки) и делает столько
же работы с моделью: ``calls`` запросов подряд, на каждый приходится
своя доля времени и токенов. Запросы идут через тот же клиент модели,
что у настоящего двигателя, с его потолком и повторами, поэтому квота
бьёт по сервису так же, как по судье на проде.

Время ускоряется в ``scale`` раз: волна в несколько часов проходит за
минуты. Ускорение одно на сервис и подставную модель
(``scripts/fake_llm.py``), отсюда и пересчёт времени обратно в отчёте.
"""

from __future__ import annotations

import csv
import json
import random
from typing import TYPE_CHECKING

from judge.service.models import State, Verdict

if TYPE_CHECKING:
    from pathlib import Path

    from judge.service.llm import LLM
    from judge.service.models import Task


def load_trace(path: Path) -> list[tuple[float, int, int]]:
    """(секунды, токены на вход, на выход) законченных проверок судьи."""
    with path.open(encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["status"] == "done" and r["minutes"] and r["tokens_in"]
        ]
    return [
        (float(r["minutes"]) * 60, int(r["tokens_in"]), int(r["tokens_out"]))
        for r in rows
    ]


class Replay:
    def __init__(
        self,
        llm: LLM,
        trace: list[tuple[float, int, int]],
        calls: int = 10,
        seed: int = 0,
    ) -> None:
        self.llm, self.trace, self.calls = llm, trace, calls
        self.rng = random.Random(seed)  # noqa: S311 выбор записи следа, не секрет

    async def judge(self, task: Task, work: Path) -> list[Verdict]:  # noqa: ARG002
        seconds, tin, tout = self.rng.choice(self.trace)
        tokens_in = tokens_out = 0
        state = State.unsure
        for _ in range(self.calls):
            # время и токены вызова едут к подставной модели в тексте запроса
            ask = json.dumps(
                {
                    "seconds": seconds / self.calls,
                    "tokens_in": tin // self.calls,
                    "tokens_out": tout // self.calls,
                }
            )
            reply = await self.llm.ask("replay", "", ask)
            tokens_in += reply.tokens_in
            tokens_out += reply.tokens_out
            state = State(json.loads(reply.content).get("state", "unsure"))
        verdicts = [Verdict(criterion=c.id, state=state) for c in task.criteria]
        verdicts[0].tokens_in, verdicts[0].tokens_out = tokens_in, tokens_out
        return verdicts
