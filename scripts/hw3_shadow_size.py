"""Сколько вердиктов нужно тени, чтобы правило допуска что-то решило.

Берём вердикты эталона с разметкой человека, набираем из них тень
нужного размера целыми командами (бутстреп по командам, как в отчёте) и
смотрим разброс парной разности MVP минус прод. Правило проходит, если
разность плюс 1,96 разброса не выше допуска 2 п.п.

Оценка снизу: на эталоне у команды в среднем четыре вердикта, на живой
волне больше, и сдачи одной команды похожи между собой сильнее.

    uv run python scripts/hw3_shadow_size.py data/hw3/verdicts.csv
"""

import csv
import random
import statistics
import sys
from collections import defaultdict

LABEL = {"закрыт": "closed", "не закрыт": "open"}
STATES = {"closed", "open", "unsure"}
SIZES = (170, 340, 700, 1400)
DRAWS = 2000


def share(
    rows: list[tuple[str, str, str]], i: int, given: str, hit: str, by: int
) -> float:
    # доля `hit` в столбце `by` среди строк, где столбец `i` равен `given`
    base = [r for r in rows if r[i] == given]
    return sum(r[by] == hit for r in base) / len(base) if base else 0.0


def main(path: str) -> None:
    teams: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            truth = LABEL.get(r["human"])
            if truth and r["prod"] in STATES and r["mvp"] in STATES:
                teams[r["team"]].append((truth, r["prod"], r["mvp"]))
    names = list(teams)
    print(f"команд {len(names)}, вердиктов {sum(map(len, teams.values()))}")
    rng = random.Random(1)  # noqa: S311 бутстреп, не криптография
    print("| Вердиктов в тени | Ошибки среди закрытых | Ложные «не закрыт» |")
    print("|---|---|---|")
    for n in SIZES:
        closed_bad, open_good = [], []
        for _ in range(DRAWS):
            rows: list[tuple[str, str, str]] = []
            while len(rows) < n:
                rows += teams[rng.choice(names)]
            # ошибки среди закрытых: истина «не закрыт» среди ответов «закрыт»
            closed_bad.append(
                share(rows, 2, "closed", "open", 0)
                - share(rows, 1, "closed", "open", 0)
            )
            # ложные «не закрыт»: ответ «не закрыт» среди выполненных
            open_good.append(
                share(rows, 0, "closed", "open", 2)
                - share(rows, 0, "closed", "open", 1)
            )
        print(
            f"| {n} | {100 * statistics.stdev(closed_bad):.1f} п.п. "
            f"| {100 * statistics.stdev(open_good):.1f} п.п. |"
        )


if __name__ == "__main__":
    main(sys.argv[1])
