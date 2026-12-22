"""Метрики ДЗ 3: B0, MVP и судья на проде на эталоне.

    uv run python scripts/hw3_analyze.py data/raw/hw3

Из закрытой папки читает эталон, метки Codex и человека, ответы B0 и
прогоны MVP. Пишет в репозиторий только обезличенное:

- ``data/hw3/verdicts.csv``: вердикт эталона по строке, команда меткой EDA,
  ответы версий и метки, без текста работ и имён;
- ``reports/hw3_tables.md``: таблицы для отчёта.

Как считаем (раздел 2.3 дизайн-документа):

- слой расхождений: Codex разошёлся хоть с одной версией, человек
  размечает всё; слой совпадений: человек размечает каждый пятый;
- метрики стратифицированным PPI, с весами выборки: эталон отбирали с
  квотами по ответу судьи на проде, вес возвращает доли выгрузки;
- интервалы бутстрепом по командам, разницу версий на общих вердиктах.

Метка «не уверен» у человека истины не даёт, такие вердикты не входят.
"""

import argparse
import csv
import gzip
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from anonymize_eda import load_salt, team_names
from hw3_review_cards import mvp_results, mvp_states, pick_agreement
from hw3_sample import pool_of

from judge.metrics import CLOSED, OPEN, UNSURE, Item, estimate, paired_diff, scores

RU = {"закрыт": True, "не закрыт": False}
STATE = {"closed": CLOSED, "open": OPEN, "unsure": UNSURE}
SYSTEMS = ["prod", "b0", "mvp_base", "mvp", "mvp_all"]
NAMES = {
    "prod": "судья на проде",
    "b0": "B0",
    "mvp_base": "MVP без передачи",
    "mvp": "MVP",
    "mvp_all": "MVP, без ответа → человеку",
}
# судьи без модели: с чем сравнивать, чтобы понять, есть ли от судьи толк
CONSTANTS = {"всегда «закрыт»": CLOSED, "всегда «не уверен»": UNSURE}
PARTS = {
    "4 курс, рабочая": lambda e: e["course"] == "c4" and e["part"] == "work",
    "4 курс, отложенная": lambda e: e["course"] == "c4" and e["part"] == "holdout",
    "практика 3 курса": lambda e: e["course"] == "c3",
    "отложенное вместе": lambda e: e["part"] == "holdout",
}
# допуск правила из раздела 2.1, в долях
TOLERANCE = 0.02
# меньше стольких вердиктов с истиной у версии в части метрику не пишем
MIN_N = 20


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def weights(folder: Path, etalon: list[dict]) -> dict[tuple, float]:
    """Вес вердикта: сколько вердиктов выгрузки с тем же потоком и ответом
    прода приходится на один отобранный."""
    with gzip.open(folder / "cases.jsonl.gz", "rt", encoding="utf-8") as f:
        cases = [json.loads(x) for x in f if x.strip()]
    salt = load_salt(Path("data/raw/eda/salt.txt"))
    export = json.loads(Path("data/raw/eda/export.json").read_text("utf-8"))
    names = team_names(salt, {e["team"] for e in export["evaluations"] if e["team"]})
    pool = Counter((r["run"], r["judge_prod"]) for r in pool_of(cases, names, salt))
    got = Counter((e["run"], e["judge_prod"]) for e in etalon)
    return {k: pool[k] / n for k, n in got.items()}


def mvp_runs(folder: Path) -> dict[str, dict]:
    out = {}
    for run in mvp_results(folder):
        for r in lines(run):
            if not r.get("error") and r.get("variant") == "scout":
                out[r["case"]] = r
    return out


def collect(folder: Path) -> list[dict]:
    etalon = lines(folder / "etalon.jsonl")
    key = json.loads((folder / "packet-key.json").read_text())
    by_key = {v: k for k, v in key.items()}
    b0 = {r["case"]: r["state"] for r in lines(folder / "b0.jsonl")}
    mvp = mvp_states(folder)
    runs = mvp_runs(folder)
    human = json.loads((folder / "labels-human.json").read_text("utf-8"))
    w = weights(folder, etalon)
    rows = []
    for e in etalon:
        cid = by_key[e["key"]]
        codex_path = folder / "labels-codex" / f"{cid}.json"
        codex = json.loads(codex_path.read_text("utf-8")) if codex_path.exists() else {}
        run = runs.get(e["case"]) or {}
        state = mvp.get((e["case"], e["criterion"]))
        # модель не ответила из-за лимита тарифа (429): это не ответ судьи,
        # вердикт выпадает из сравнения MVP, как упавшая проверка
        why = str((run.get("reasons") or {}).get(e["criterion"], ""))
        if "Error code: 429" in why:
            state = None
        base = UNSURE if e["criterion"] in (run.get("escalated") or []) else state
        h = human.get(cid) or {}
        rows.append(
            {
                "id": cid,
                "team": e["team"],
                "course": e["course"],
                "part": e["part"],
                "work": e["work"],
                "criterion": e["criterion"],
                "check_type": e["check_type"],
                "weight": round(w[(e["run"], e["judge_prod"])], 3),
                "prod": e["judge_prod"],
                "b0": b0.get(cid),
                "mvp_base": base,
                "mvp": state,
                # как в сервисе: не ответил, значит вердикт уходит человеку;
                # так знаменатель тот же, что у прода и B0 (замечание к ДЗ 3)
                "mvp_all": state or UNSURE,
                "codex": codex.get("label"),
                "human": h.get("label"),
                "human_source": h.get("source"),
                "criterion_defect": h.get("criterion_defect"),
            }
        )
    return rows


def items_of(rows: list[dict]) -> list[Item]:
    """Вердикты с истиной: есть метка Codex, а у расхождения ещё и человека."""
    out = []
    for r in rows:
        if r["human"] == "не уверен":
            continue
        human = RU.get(r["human"]) if r["human"] else None
        if r["codex"] not in RU:
            # Codex не решил: метки модели нет, истина только у человека,
            # такой вердикт целиком в слое расхождений
            if human is None:
                continue
            out.append(
                Item(
                    r["id"],
                    r["team"],
                    human,
                    human,
                    "disagree",
                    r["check_type"],
                    r["course"],
                    r["weight"],
                )
            )
            continue
        proxy = RU[r["codex"]]
        answers = [r[s] for s in SYSTEMS if r[s] and s != "mvp_all"]
        disagree = any((a == CLOSED) != proxy or a == UNSURE for a in answers)
        if not disagree and not pick_agreement(r["id"]):
            human = None  # не из случайной части: поправку не смещаем
        if disagree and human is None:
            continue
        out.append(
            Item(
                r["id"],
                r["team"],
                proxy,
                human,
                "disagree" if disagree else "agree",
                r["check_type"],
                r["course"],
                r["weight"],
            )
        )
    return out


def pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f}"


def table(rows: list[dict], its: list[Item], out: list[str]) -> None:
    for part, keep in PARTS.items():
        ids = {r["id"] for r in rows if keep(r)}
        sub = [it for it in its if it.key in ids]
        if not sub:
            continue
        out += [
            f"### {part}",
            "",
            f"Вердиктов с истиной: {len(sub)}, команд: {len({i.team for i in sub})}.",
            "",
            "| Версия | Ошибки среди закрытых | Ложные «не закрыт» "
            "| Закрытые среди невыполненных | Покрытие | Потери L | κ | n |",
            "|---|---|---|---|---|---|---|---|",
        ]
        answers = {
            NAMES[s]: {r["id"]: r[s] for r in rows if r[s] and r["id"] in ids}
            for s in SYSTEMS
        }
        for name, state in CONSTANTS.items():
            answers[name] = dict.fromkeys(ids, state)
        for name, pred in answers.items():
            common = [it for it in sub if it.key in pred]
            if not common:
                continue
            if len(common) < MIN_N:
                # на пяти вердиктах доля прыгает от 0 до 100%, это не оценка
                out.append(
                    f"| {name} | мало вердиктов, не считаем | | | | | | {len(common)} |"
                )
                continue

            def stat(xs, metric, pred=pred):
                return getattr(scores(xs, pred), metric)

            cells = []
            for metric in (
                "false_closed",
                "false_open",
                "closed_of_failed",
                "coverage",
            ):
                est = estimate(common, lambda xs, m=metric: stat(xs, m), n=1000)
                cells.append(f"{pct(est.value)} [{pct(est.low)}; {pct(est.high)}]")
            est = estimate(common, lambda xs: stat(xs, "loss"), n=1000)
            cells.append(f"{est.value:.3f} [{est.low:.3f}; {est.high:.3f}]")
            est = estimate(common, lambda xs: stat(xs, "kappa"), n=1000)
            # у константы без уверенных ответов каппы нет
            cells.append("—" if est.value != est.value else str(est))
            out.append(f"| {name} | " + " | ".join(cells) + f" | {len(common)} |")
        out.append("")


def admission(rows: list[dict], its: list[Item], out: list[str]) -> None:
    ids = {r["id"] for r in rows if r["part"] == "holdout"}
    sub = [it for it in its if it.key in ids]
    out += [
        "### Правило допуска на отложенной части",
        "",
        "Разница MVP минус версия, в процентных пунктах, 95% интервал по "
        "командам. Ошибки и ложные «не закрыт» проходят, если верхняя граница "
        f"не выше {100 * TOLERANCE:.0f} п.п., покрытие если нижняя не ниже нуля.",
        "",
        "| Против | Ошибки среди закрытых | Ложные «не закрыт» | Покрытие | Потери L |",
        "|---|---|---|---|---|",
    ]
    mvp = {r["id"]: r["mvp"] for r in rows if r["mvp"] and r["id"] in ids}
    for s in ("prod", "b0"):
        other = {r["id"]: r[s] for r in rows if r[s] and r["id"] in ids}
        cells = []
        for metric, worse_is_up in (
            ("false_closed", True),
            ("false_open", True),
            ("coverage", False),
        ):
            d = paired_diff(sub, other, mvp, metric, n=1000)
            ok = d.high <= TOLERANCE if worse_is_up else d.low >= 0
            cells.append(
                f"{pct(d.value)} [{pct(d.low)}; {pct(d.high)}] "
                + ("проходит" if ok else "не проходит")
            )
        # потери в правило допуска не входят, разница для выбора версии
        d = paired_diff(sub, other, mvp, "loss", n=1000)
        cells.append(f"{d.value:+.3f} [{d.low:+.3f}; {d.high:+.3f}]")
        out.append(f"| {NAMES[s]} | " + " | ".join(cells) + " |")
    out.append("")


def labels(rows: list[dict], out: list[str]) -> None:
    checked = [r for r in rows if r["human"] in RU and r["codex"] in RU]
    fixed = Counter(
        (r["codex"], r["human"]) for r in checked if r["codex"] != r["human"]
    )
    src = Counter(r["human_source"] for r in rows if r["human"])
    out += [
        "### Разметка",
        "",
        f"- меток Codex: {sum(r['codex'] is not None for r in rows)} из {len(rows)};",
        f"- меток человека: {sum(src.values())}; из них "
        + ", ".join(f"{n}: {s}" for s, n in src.most_common())
        + ";",
        f"- человек исправил Codex в {sum(fixed.values())} из {len(checked)}: "
        + ", ".join(f"«{a}» → «{b}» {n}" for (a, b), n in fixed.most_common())
        + ";",
        f"- изъян критерия отмечен у {sum(bool(r['criterion_defect']) for r in rows)}.",
        "",
    ]


ACCEPTED = "метка Codex, автор принял после разбора доводов"


def sensitivity(rows: list[dict], out: list[str], reps: int = 300) -> None:
    """Насколько выводы держатся на метках Codex, которые автор принял.

    Частоту ошибок Codex на принятых метках из независимо проверенных не
    взять: те агент отбирал как сомнительные, ошибок там больше. Поэтому
    перебираем её: с частотой p переворачиваем принятые метки в одну
    сторону и смотрим, остаётся ли MVP лучше прода.
    """
    accepted = [r for r in rows if r["human_source"] == ACCEPTED]
    out += [
        "### Устойчивость к принятым меткам Codex",
        "",
        f"Принятых без открытия работы меток Codex {len(accepted)}. С частотой p "
        "считаем их неверными в одну сторону и переворачиваем, "
        f"{reps} повторов, точечные оценки без бутстрепа. В ячейках медиана "
        "ошибок среди закрытых у MVP и у прода и доля повторов, где у MVP "
        "потери L меньше.",
        "",
        "| Сценарий | p | 4 курс, рабочая | Отложенное вместе |",
        "|---|---|---|---|",
    ]
    parts = {k: PARTS[k] for k in ("4 курс, рабочая", "отложенное вместе")}
    rng = random.Random(7)  # noqa: S311 не криптография, повторяемый перебор
    for name, wrong in (
        ("Codex строже: «не закрыт» на деле закрыт", "не закрыт"),
        ("Codex мягче: «закрыт» на деле не закрыт", "закрыт"),
    ):
        for p in (0.05, 0.1, 0.2):
            fc: dict[tuple, list] = {}
            wins: Counter = Counter()
            for _ in range(reps):
                alt = []
                for r in rows:
                    r2 = dict(r)
                    if (
                        r["human_source"] == ACCEPTED
                        and r["human"] == wrong
                        and rng.random() < p
                    ):
                        r2["human"] = "закрыт" if wrong == "не закрыт" else "не закрыт"
                    alt.append(r2)
                its = items_of(alt)
                for part, keep in parts.items():
                    ids = {r["id"] for r in alt if keep(r)}
                    sub = [it for it in its if it.key in ids]
                    loss = {}
                    for sys_ in ("prod", "mvp_all"):
                        pred = {
                            r["id"]: r[sys_] for r in alt if r[sys_] and r["id"] in ids
                        }
                        sc = scores([it for it in sub if it.key in pred], pred)
                        fc.setdefault((part, sys_), []).append(sc.false_closed)
                        loss[sys_] = sc.loss
                    wins[part] += loss["mvp_all"] < loss["prod"]
            cells = [
                f"{pct(statistics.median(fc[(part, 'mvp_all')]))} против "
                f"{pct(statistics.median(fc[(part, 'prod')]))}, "
                f"L лучше в {100 * wins[part] / reps:.0f}%"
                for part in parts
            ]
            out.append(f"| {name} | {p:.2f} | " + " | ".join(cells) + " |")
    out.append("")


def costs(folder: Path, out: list[str]) -> None:
    # пересуд на готовой разведке времени и токенов разведки не несёт
    runs = []
    for run in mvp_results(folder):
        runs += [
            r
            for r in lines(run)
            if not r.get("error")
            and r.get("variant") == "scout"
            and not r.get("reused_scout")
        ]
    b0 = lines(folder / "b0.jsonl")

    def q(xs, p):
        xs = sorted(xs)
        return xs[int(p * (len(xs) - 1))]

    secs = [r["seconds"] / 60 for r in runs]
    tin = [r["tokens_in"] / 1e6 for r in runs]
    # передача считается по итоговым вердиктам: у пересуженной сдачи
    # итог из пересуда, а время и токены из прогона с разведкой
    final = mvp_runs(folder).values()
    esc = sum(len(r.get("escalated") or []) for r in final)
    crit = sum(len(r.get("states") or {}) for r in final)
    out += [
        "### Время и цена",
        "",
        "| Версия | Единица | Время, медиана и p95 | Токены на вход, медиана |",
        "|---|---|---|---|",
        f"| MVP | сдача, {len(runs)} | {statistics.median(secs):.1f} и "
        f"{q(secs, 0.95):.1f} мин | {statistics.median(tin):.2f} млн |",
        f"| B0 | критерий, {len(b0)} | один вызов | "
        f"{statistics.median(r['tokens_in'] for r in b0) / 1e3:.1f} тыс. |",
        "",
        f"Передача сильной модели: {esc} из {crit} критериев.",
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows = collect(args.folder)
    its = items_of(rows)

    Path("data/hw3").mkdir(parents=True, exist_ok=True)
    with Path("data/hw3/verdicts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    note = "Собрано `scripts/hw3_analyze.py`, руками не править."
    out = ["# Таблицы ДЗ 3", "", note, ""]
    labels(rows, out)
    table(rows, its, out)
    admission(rows, its, out)
    sensitivity(rows, out)
    costs(args.folder, out)
    Path("reports/hw3_tables.md").write_text("\n".join(out), "utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
