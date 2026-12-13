"""Выборка эталона ДЗ 3 из выгрузки случаев.

    uv run python scripts/hw3_sample.py data/raw/hw3/cases.jsonl.gz data/raw/hw3

Вход: случаи двух потоков (последняя проверка каждой сдачи новым судьёй),
выгруженные из платформы только на чтение; лежат вне git. Выход в той же
закрытой папке:

- ``etalon.jsonl``: отобранные вердикты, по строке на вердикт;
- ``cases.jsonl``: только сдачи с отобранными вердиктами, вход для
  ``python -m judge.eval``.

Правила отбора из этапа 1 дизайн-документа и протокола разметки:

- типы проверки ``llm``, ``files`` и ``structure``: ``command`` и ``http``
  на старом коммите не повторить;
- вердикт группы, скопированный каждому участнику, берём один раз;
- доли по ответу судьи заданы заранее, нехватку редких ответов добираем
  закрытыми, внутри доли идём по кругу по командам и работам;
- команды 4 курса называются и делятся на рабочие и отложенные так же,
  как в EDA, той же солью; практика отложена целиком.
"""

import argparse
import csv
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from anonymize_eda import load_salt, tag, team_names

JUDGED = {"llm", "files", "structure"}
QUOTAS = {
    "stream-5": {"closed": 100, "open": 35, "unsure": 15},
    "practice-2026-3-1": {"closed": 60, "open": 30, "unsure": 10},
}
COURSE = {"stream-5": "c4", "practice-2026-3-1": "c3"}
SEED = 20261130


def read_cases(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pool_of(cases: list[dict[str, Any]], names: dict[str, str], salt: bytes):
    """Вердикты, годные в эталон, с обезличенной командой."""
    with Path("data/eda/split.csv").open(encoding="utf-8") as f:
        split = {r["team"]: r["part"] for r in csv.DictReader(f)}
    rows = []
    for c in cases:
        task = c["task"]
        crit = {k["key"]: k for k in task.get("criteria") or []}
        team_id = (task.get("team") or {}).get("id") or ""
        # новые после среза EDA команды получают метку по соли, без номера
        team = names.get(team_id) or "X" + tag(salt, team_id)[:6]
        course = COURSE[c["run"]]
        part = "holdout" if course == "c3" else split.get(team, "work")
        seen: set[str] = set()
        for v in c["verdicts"]:
            k = crit.get(v["criterionKey"]) or {}
            check = (k.get("check") or {}).get("type")
            # групповой вердикт платформа копирует каждому участнику: одна копия
            if (
                check not in JUDGED
                or v["criterionKey"] in seen
                or v["state"] not in QUOTAS[c["run"]]
            ):
                continue
            seen.add(v["criterionKey"])
            rows.append(
                {
                    "key": v["id"],
                    "case": c["case"],
                    "run": c["run"],
                    "course": course,
                    "team": team,
                    "part": part,
                    "work": (task.get("work") or {}).get("number"),
                    "criterion": v["criterionKey"],
                    "check_type": check,
                    "judge_prod": v["state"],
                }
            )
    return rows


def round_robin(rows: list[dict[str, Any]], k: int, rnd: random.Random):
    """k вердиктов по кругу: команда, затем работа, внутри случайно."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r["team"], r["work"])].append(r)
    for g in groups.values():
        rnd.shuffle(g)
    order = sorted(groups)
    rnd.shuffle(order)
    picked = []
    while len(picked) < k and any(groups.values()):
        for g in order:
            if groups[g] and len(picked) < k:
                picked.append(groups[g].pop())
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    cases = read_cases(args.cases)
    salt = load_salt(Path("data/raw/eda/salt.txt"))
    export = json.loads(Path("data/raw/eda/export.json").read_text(encoding="utf-8"))
    names = team_names(salt, {e["team"] for e in export["evaluations"] if e["team"]})
    pool = pool_of(cases, names, salt)
    # порядок отбора, не криптография
    rnd = random.Random(SEED)  # noqa: S311

    etalon = []
    for run, quota in QUOTAS.items():
        rows = [r for r in pool if r["run"] == run]
        short = 0
        for state in ("open", "unsure"):
            got = round_robin(
                [r for r in rows if r["judge_prod"] == state], quota[state], rnd
            )
            short += quota[state] - len(got)
            etalon += got
        closed = [r for r in rows if r["judge_prod"] == "closed"]
        etalon += round_robin(closed, quota["closed"] + short, rnd)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "etalon.jsonl").open("w", encoding="utf-8") as f:
        for r in etalon:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keep = {r["case"] for r in etalon}
    with (args.out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            if c["case"] in keep:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    for run in QUOTAS:
        rs = [r for r in etalon if r["run"] == run]
        states = {s: sum(r["judge_prod"] == s for r in rs) for s in QUOTAS[run]}
        print(
            run,
            f"вердиктов {len(rs)}, сдач {len({r['case'] for r in rs})},",
            f"команд {len({r['team'] for r in rs})},",
            f"отложенных {sum(r['part'] == 'holdout' for r in rs)}, {states}",
        )


if __name__ == "__main__":
    main()
