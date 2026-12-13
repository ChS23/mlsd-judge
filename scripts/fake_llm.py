"""Подставная модель с квотой для нагрузочного теста.

API как у MiMo (/chat/completions). Запрос от двигателя-повтора несёт
время и токены вызова; модель ждёт это время, ускоренное в
``FAKE_SCALE`` раз, и отвечает. Квота как у тарифа: больше
``FAKE_QUOTA`` запросов одновременно, и сверх неё сразу ответ 429.

На этапе 2 ДЗ 3 четыре сдачи параллельно шли без 429, восемь упирались
в квоту, поэтому по умолчанию квота шесть запросов.

    FAKE_QUOTA=6 FAKE_SCALE=120 \
        uv run uvicorn fake_llm:app --app-dir scripts --port 8090
"""

import asyncio
import json
import os
import random
from collections import Counter

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

QUOTA = int(os.environ.get("FAKE_QUOTA", "6"))
SCALE = float(os.environ.get("FAKE_SCALE", "1"))

app = FastAPI()
inflight = 0
peak = 0
codes: Counter[int] = Counter()


@app.post("/chat/completions")
async def complete(request: Request) -> JSONResponse:
    global inflight, peak
    body = await request.json()
    ask = json.loads(body["messages"][-1]["content"])
    if inflight >= QUOTA:
        codes[429] += 1
        return JSONResponse({"error": "quota"}, status_code=429)
    inflight += 1
    peak = max(peak, inflight)
    try:
        await asyncio.sleep(ask["seconds"] / SCALE)
    finally:
        inflight -= 1
    codes[200] += 1
    state = random.choice(["closed", "closed", "open", "unsure"])  # noqa: S311
    return JSONResponse(
        {
            "choices": [{"message": {"content": json.dumps({"state": state})}}],
            "usage": {
                "prompt_tokens": ask["tokens_in"],
                "completion_tokens": ask["tokens_out"],
            },
        }
    )


@app.get("/stats")
async def stats() -> dict:
    return {"quota": QUOTA, "peak": peak, "codes": dict(codes)}


@app.post("/reset")
async def reset() -> dict:
    global peak
    peak = 0
    codes.clear()
    return {"ok": True}
