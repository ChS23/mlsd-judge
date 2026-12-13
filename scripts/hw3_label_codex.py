"""Слепая разметка пакетов моделью другого семейства через Codex CLI.

    uv run python scripts/hw3_label_codex.py data/raw/hw3/packets \\
        data/raw/hw3/labels-codex [--concurrency 4] [--limit 5]

Судья работает на MiMo, разметчик на модели GPT: так ошибки разметчика
меньше похожи на ошибки судьи (риски в разделе 2.3). Codex запускается в
каждом пакете только на чтение, без сети. Ответ судьи в пакет не попадает
(``scripts/build_packet.py``). Правила разметки: docs/labeling_protocol.md.
"""

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROTOCOL = Path(__file__).parent.parent / "docs" / "labeling_protocol.md"

PROMPT = """Ты разметчик эталона. Реши, выполнен ли критерий в этой работе.

В текущей папке пакет одного случая:
- task.json: критерий (text, check с find, good, bad) и задание;
- work/: работа на коммите сдачи;
- history/: git-история до сдачи;
- team/: другие ветки команды, открытые на момент проверки;
- github.json: PR, изменённые файлы, проверки CI, обсуждение до проверки.

Правила разметки ниже, следуй им буквально. Ничего не меняй и не ходи в
сеть. Ответ дай одним JSON-объектом в последнем сообщении, без текста
вокруг:

{"label": "закрыт" | "не закрыт" | "не уверен",
 "confidence": число от 0 до 1,
 "evidence": [{"path": "путь от корня пакета", "quote": "дословная строка"}],
 "used_team": true | false,
 "criterion_defect": true | false,
 "note": "коротко, почему"}

used_team: метка держится на файлах из team/, а не из work/.

ПРАВИЛА РАЗМЕТКИ

"""


def label(packet: Path, out: Path, model: str | None) -> str:
    target = out / f"{packet.name}.json"
    if target.exists():
        return f"{packet.name} уже есть"
    raw = out / f"{packet.name}.txt"
    cmd = [
        "codex",
        "exec",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "-C",
        str(packet),
        "-o",
        str(raw),
    ]
    if model:
        cmd += ["-m", model]
    prompt = PROMPT + PROTOCOL.read_text("utf-8")
    p = subprocess.run(  # noqa: S603
        cmd, input=prompt, capture_output=True, text=True, timeout=1800, check=False
    )
    text = raw.read_text("utf-8") if raw.exists() else ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        answer = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        answer = None
    if not answer or answer.get("label") not in ("закрыт", "не закрыт", "не уверен"):
        return f"{packet.name} без ответа (код {p.returncode}): {p.stderr[-300:]}"
    answer["case"] = packet.name
    target.write_text(json.dumps(answer, ensure_ascii=False, indent=1), "utf-8")
    return f"{packet.name} {answer['label']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    packets = sorted(p for p in args.packets.iterdir() if (p / "task.json").exists())
    if args.limit:
        packets = packets[: args.limit]
    with ThreadPoolExecutor(args.concurrency) as pool:
        for line in pool.map(lambda p: label(p, args.out, args.model), packets):
            print(line, flush=True)


if __name__ == "__main__":
    main()
