"""Клиент модели с потолком одновременных запросов.

Узкое место судьи не процессор, а квота модели: на этапе 2 восемь сдач
параллельно упёрлись сначала в частоту запросов, потом в квоту тарифа
(ошибки 429). Поэтому все обработчики делят один потолок, а 429 и сбои
провайдера повторяются с растущей паузой, а не валят проверку.

Заглушка отвечает с задержкой, похожей на настоящую, и нужна нагрузочному
тесту: так видно, что держит сам сервис, а не провайдер.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

import httpx

RETRY_CODES = {429, 500, 502, 503, 504}


@dataclass
class Reply:
    content: str
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class Stats:
    calls: Counter[str] = field(default_factory=Counter)
    waiting: int = 0
    inflight: int = 0
    seconds: list[float] = field(default_factory=list)


class LLM(Protocol):
    stats: Stats

    async def ask(self, model: str, system: str, user: str) -> Reply: ...


class Limited:
    """Общий потолок одновременных запросов и учёт очереди к модели."""

    def __init__(self, limit: int) -> None:
        self.sem = asyncio.Semaphore(limit)
        self.stats = Stats()

    async def _call(self, model: str, system: str, user: str) -> Reply:
        raise NotImplementedError

    async def ask(self, model: str, system: str, user: str) -> Reply:
        self.stats.waiting += 1
        try:
            await self.sem.acquire()
        finally:
            # и при отмене в ожидании, иначе метрика ползёт вверх
            self.stats.waiting -= 1
        try:
            self.stats.inflight += 1
            t = time.monotonic()
            try:
                return await self._call(model, system, user)
            finally:
                self.stats.inflight -= 1
                self.stats.seconds.append(time.monotonic() - t)
                # хвост держим коротким: нужен для процентилей в /metrics
                del self.stats.seconds[:-2000]
        finally:
            self.sem.release()


class OpenAICompatible(Limited):
    """Провайдер с API вида /chat/completions: MiMo, шлюз LiteLLM."""

    def __init__(
        self,
        base_url: str,
        key: str,
        limit: int,
        retries: int = 5,
        pause: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(limit)
        self.retries, self.pause = retries, pause
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(180, connect=10),
            transport=transport,
        )

    async def _call(self, model: str, system: str, user: str) -> Reply:
        pause = self.pause
        for attempt in range(self.retries + 1):
            try:
                r = await self.client.post(
                    "/chat/completions",
                    json={
                        "model": model,
                        "temperature": 0,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    },
                )
            except httpx.TransportError:
                self.stats.calls["transport"] += 1
                code = None
            else:
                code = r.status_code
                self.stats.calls[str(code)] += 1
                if code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    return Reply(
                        data["choices"][0]["message"]["content"] or "",
                        usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0),
                    )
                if code not in RETRY_CODES:
                    r.raise_for_status()
            if attempt == self.retries:
                break
            # пауза с разбросом: иначе все обработчики повторят разом
            await asyncio.sleep(pause * random.uniform(0.5, 1.5))  # noqa: S311
            pause = min(pause * 2, 60)
        raise RuntimeError(f"модель не ответила после {self.retries + 1} попыток")

    async def aclose(self) -> None:
        await self.client.aclose()


class Stub(Limited):
    """Заглушка модели для нагрузочного теста.

    Задержка логнормальная с медианой ``median`` секунд, как у ответов
    MiMo на коротком запросе. Вердикт зависит от текста запроса, поэтому
    повтор того же запроса даёт тот же ответ, как при температуре 0.
    """

    def __init__(self, limit: int, median: float = 2.0, sigma: float = 0.5):
        super().__init__(limit)
        self.median, self.sigma = median, sigma

    async def _call(self, model: str, system: str, user: str) -> Reply:  # noqa: ARG002
        await asyncio.sleep(random.lognormvariate(0, self.sigma) * self.median)
        self.stats.calls["200"] += 1
        h = int(hashlib.sha256(user.encode()).hexdigest(), 16)
        state = ("closed", "closed", "open", "unsure")[h % 4]
        answer = {"state": state, "reason": "заглушка", "quotes": []}
        if state == "closed":
            answer["quotes"] = [{"chunk": 1, "text": _first_line(user)}]
        return Reply(json.dumps(answer, ensure_ascii=False), len(user) // 4, 60)


def _first_line(user: str) -> str:
    """Первая строка первого куска: заглушка цитирует то, что ей показали."""
    lines = user.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("[1] ") and i + 1 < len(lines):
            return lines[i + 1]
    return ""
