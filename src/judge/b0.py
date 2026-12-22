"""Бейзлайн B0: один вызов модели на критерий, без агента и песочницы.

Устройство из раздела 2.2 дизайн-документа:

1. работа режется на куски по 40 строк с адресом «файл:строки»;
2. поиск по словам критерия (текст, ``find`` и ``good``) выбирает восемь
   кусков, BM25;
3. один вызов модели с температурой 0 возвращает вердикт и цитаты;
4. цитаты сверяются с кусками: «закрыт» без найденной цитаты становится
   «не уверен».

B0 показывает, что даёт судье сбор доказательств агентом. Код он не
запускает, поэтому ``command`` и ``http`` в эталон не входят.

    uv run python -m judge.b0 data/raw/hw3/packets data/raw/hw3/b0.jsonl \\
        --env ../course-platform/runner/judge/.env
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Iterator

TEXT = {
    ".md", ".txt", ".py", ".ipynb", ".json", ".yaml", ".yml", ".toml", ".csv",
    ".ts", ".tsx", ".js", ".jsx", ".html", ".css", ".sql", ".sh", ".rst",
    ".java", ".kt", ".go", ".rs", ".dockerfile", ".cfg", ".ini", ".puml",
    ".mmd", ".tex", ".xml", ".env.example", ".bib", ".docx",
}  # fmt: skip
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
CHUNK = 40
TOP = 8
MAX_FILE = 400_000
WORD = re.compile(r"[\wа-яё]{3,}", re.I)

SYSTEM = """Ты проверяешь студенческую работу по одному критерию.
Тебе дают критерий и до восьми кусков работы с адресами. Других частей
работы ты не видишь. Ответь JSON без пояснений вокруг:
{"state": "closed" | "open" | "unsure", "reason": "...",
 "quotes": [{"chunk": номер куска, "text": "дословная цитата"}]}

closed: в кусках есть то, что требует критерий, и нет признаков из bad.
open: требуемого нет, оно пустое или совпадает с bad.
unsure: по этим кускам решить нельзя.
Цитата дословно копирует строку куска. Для closed нужна хотя бы одна."""


@dataclass
class Chunk:
    path: str
    start: int
    text: str


def texts(work: Path) -> Iterator[Path]:
    """Файлы работы, которые судья читает как текст."""
    for p in sorted(work.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in TEXT and p.name.lower() not in {
            "dockerfile",
            "makefile",
            "readme",
        }:
            continue
        if p.stat().st_size <= MAX_FILE:
            yield p


def chunks_of(work: Path) -> list[Chunk]:
    out: list[Chunk] = []
    for p in texts(work):
        if p.suffix.lower() == ".docx":
            text = docx_text(p)
        else:
            text = p.read_text("utf-8", errors="replace")
        if p.suffix == ".ipynb":
            text = notebook_text(text)
        lines = text.splitlines()
        rel = str(p.relative_to(work))
        for i in range(0, len(lines), CHUNK):
            body = "\n".join(lines[i : i + CHUNK]).strip()
            if body:
                out.append(Chunk(rel, i + 1, body))
    return out


def notebook_text(raw: str) -> str:
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    cells = nb.get("cells") or []
    return "\n\n".join("".join(c.get("source") or []) for c in cells)


def docx_text(path: Path) -> str:
    """Абзацы документа Word по строке: работы практики сдаются в .docx."""
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    except (zipfile.BadZipFile, KeyError):
        return ""
    paras = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        text = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para))
        if text.strip():
            paras.append(text)
    return "\n".join(paras)


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


def bm25(query: list[str], docs: list[list[str]], k1=1.5, b=0.75) -> list[float]:
    n = len(docs)
    if not n:
        return []
    avg = sum(len(d) for d in docs) / n
    df = Counter(w for d in docs for w in set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for w in set(query):
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return scores


def query_of(criterion: dict[str, Any]) -> str:
    check = criterion.get("check") or {}
    return " ".join(
        str(x) for x in (criterion.get("text"), check.get("find"), check.get("good"))
    )


def pick(chunks: list[Chunk], criterion: dict[str, Any]) -> list[Chunk]:
    scores = bm25(words(query_of(criterion)), [words(c.text) for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [chunks[i] for i in order[:TOP] if scores[i] > 0]


def prompt(criterion: dict[str, Any], picked: list[Chunk]) -> str:
    check = criterion.get("check") or {}
    head = [
        f"Критерий: {criterion.get('text')}",
        f"Что искать: {check.get('find') or '—'}",
        f"Хорошо: {check.get('good') or '—'}",
        f"Плохо (bad): {check.get('bad') or '—'}",
        "",
    ]
    body = [
        f"[{i}] {c.path}:{c.start}-{c.start + c.text.count(chr(10))}\n{c.text}"
        for i, c in enumerate(picked, 1)
    ]
    return "\n".join(head) + ("\n\n".join(body) or "Подходящих кусков не нашлось.")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def chunk_of(quote: dict[str, Any], picked: list[Chunk]) -> Chunk | None:
    """Кусок, на который ссылается цитата, или None.

    Номера с единицы. Ноль и отрицательные отбрасываем: в Python
    ``picked[-1]`` это последний кусок, и цитата из него прошла бы под
    чужим номером.
    """
    try:
        n = int(quote.get("chunk") or 0)
    except (TypeError, ValueError):
        return None
    return picked[n - 1] if 1 <= n <= len(picked) else None


def verify(answer: dict[str, Any], picked: list[Chunk]) -> str:
    """Итоговый ответ после сверки цитат."""
    state = answer.get("state")
    if state not in ("closed", "open", "unsure"):
        return "unsure"
    if state != "closed":
        return state
    for q in answer.get("quotes") or []:
        chunk = chunk_of(q, picked)
        if chunk is None:
            continue
        text = _norm(str(q.get("text") or ""))
        if len(text) >= 8 and text in _norm(chunk.text):
            return "closed"
    return "unsure"


def parse(content: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


async def ask(client: httpx.AsyncClient, model: str, text: str) -> tuple[dict, dict]:
    r = await client.post(
        "/chat/completions",
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
            ],
        },
    )
    r.raise_for_status()
    data = r.json()
    return parse(data["choices"][0]["message"]["content"] or ""), data.get("usage", {})


def load_env(path: Path) -> None:
    for line in path.read_text("utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def pending(packets: Path, out: Path) -> list[Path]:
    """Пакеты без ответа: повторный запуск продолжает, а не начинает заново."""
    done = set()
    if out.exists():
        done = {json.loads(x)["case"] for x in out.read_text("utf-8").splitlines()}
    todo = sorted(p for p in packets.iterdir() if (p / "task.json").exists())
    return [p for p in todo if p.name not in done]


async def run(todo: list[Path], out: Path, model: str, concurrency: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        base_url=os.environ["LLM_BASE_URL"],
        headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
        timeout=180,
    ) as client:

        async def one(p: Path) -> dict[str, Any]:
            task = json.loads((p / "task.json").read_text("utf-8"))
            criterion = task["criterion"]
            picked = pick(chunks_of(p / "work"), criterion)
            async with sem:
                answer, usage = {}, {}
                for _ in range(3):
                    try:
                        answer, usage = await ask(
                            client, model, prompt(criterion, picked)
                        )
                        if answer:
                            break
                    except httpx.HTTPError:
                        await asyncio.sleep(5)
            return {
                "case": p.name,
                "state": verify(answer, picked),
                "raw_state": answer.get("state"),
                "chunks": len(picked),
                "tokens_in": usage.get("prompt_tokens", 0),
                "tokens_out": usage.get("completion_tokens", 0),
            }

        with out.open("a", encoding="utf-8") as f:
            for coro in asyncio.as_completed([one(p) for p in todo]):
                row = await coro
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--model", default="mimo-v2.6-flash")
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()
    if args.env:
        load_env(args.env)
    todo = pending(args.packets, args.out)
    asyncio.run(run(todo, args.out, args.model, args.concurrency))


if __name__ == "__main__":
    main()
