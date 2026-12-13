"""Случаи для пакетов слепой разметки из эталона ДЗ 3.

    uv run python scripts/hw3_packet_cases.py data/raw/hw3

Читает ``etalon.jsonl`` и ``cases.jsonl`` из папки и пишет рядом
``packet-cases.json`` во входном формате ``scripts/build_packet.py``. Номер
случая короткий (``e001``): ни id вердикта, ни ответ судьи в пакет не
попадают, связь с эталоном лежит в ``packet-key.json``.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    etalon = [
        json.loads(line)
        for line in (args.folder / "etalon.jsonl").read_text("utf-8").splitlines()
    ]
    cases = {
        c["case"]: c
        for c in (
            json.loads(line)
            for line in (args.folder / "cases.jsonl").read_text("utf-8").splitlines()
        )
    }
    out, key = [], {}
    for i, e in enumerate(etalon, 1):
        c = cases[e["case"]]
        task = c["task"]
        crit = next(k for k in task["criteria"] if k["key"] == e["criterion"])
        repo = task["repo"]
        work = task.get("work") or {}
        cid = f"e{i:03d}"
        out.append(
            {
                "case": cid,
                "repo": f"{repo['owner']}/{repo['name']}",
                "sha": c["headSha"],
                "pr": task["submission"]["pr"]["number"],
                "evaluated_at": c["evaluatedAt"],
                "role": crit.get("role"),
                "criterion": {
                    "text": crit["text"],
                    "check": crit["check"],
                    "expect": crit.get("expect"),
                },
                "assignment": {
                    "number": work.get("number"),
                    "title": work.get("title"),
                    "mission": work.get("mission"),
                    "brief": work.get("brief"),
                },
            }
        )
        key[cid] = e["key"]
    (args.folder / "packet-cases.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), "utf-8"
    )
    (args.folder / "packet-key.json").write_text(json.dumps(key, indent=1), "utf-8")
    print(f"случаев: {len(out)}, репозиториев: {len({o['repo'] for o in out})}")


if __name__ == "__main__":
    main()
