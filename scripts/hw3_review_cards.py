"""Карточки для проверки человеком: расхождения и случайные совпадения.

    uv run python scripts/hw3_review_cards.py data/raw/hw3

Берёт случаи эталона, у которых уже есть метка Codex, и отбирает:

- все, где Codex разошёлся хоть с одной версией судьи (прод, B0, MVP);
- каждый пятый из остальных, случайно: по ним PPI поправляет метки модели
  в слое совпадений (раздел 2.3 дизайн-документа).

Пишет ``review/index.html``: страница открывается локально, ответы
хранятся в браузере и выгружаются кнопкой в ``labels-human.json``. Метки,
уже лежащие в этом файле, страница показывает как поставленные.
Чей вердикт какой, на карточке не видно; мнение Codex скрыто до нажатия,
чтобы не подталкивать к его метке. Повторный запуск добавляет новые
карточки, ответы на старые остаются.
"""

import argparse
import hashlib
import json
from pathlib import Path

RU = {"закрыт": "closed", "не закрыт": "open", "не уверен": "unsure"}
SEED = "20261202"


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


# прогоны MVP этого ДЗ по порядку: поздний перекрывает ранний. В runs/
# кладут и другие эвалы судьи, их брать нельзя
# пересуд берётся уже с передачей сомнения (hw3_merge_escalation.py)
MVP_RUNS = ("mvp", "stage2", "stage2-rejudge-merged")


def mvp_results(folder: Path) -> list[Path]:
    return [
        folder / "runs" / name / "results.jsonl"
        for name in MVP_RUNS
        if (folder / "runs" / name / "results.jsonl").exists()
    ]


def mvp_states(folder: Path) -> dict[tuple[str, str], str]:
    out = {}
    for run in mvp_results(folder):
        for r in lines(run):
            if r.get("error") or r.get("variant") != "scout":
                continue
            for crit, state in (r.get("states") or {}).items():
                out[(r["case"], crit)] = state
    return out


def _js(value: object) -> str:
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def pick_agreement(cid: str) -> bool:
    return int(hashlib.sha256(f"{SEED}{cid}".encode()).hexdigest(), 16) % 5 == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    f = args.folder

    etalon = {e["key"]: e for e in lines(f / "etalon.jsonl")}
    key = json.loads((f / "packet-key.json").read_text())
    packets = {c["case"]: c for c in json.loads((f / "packet-cases.json").read_text())}
    b0 = {r["case"]: r["state"] for r in lines(f / "b0.jsonl")}
    mvp = mvp_states(f)

    cards, why = [], {"расхождение": 0, "совпадение": 0}
    for path in sorted((f / "labels-codex").glob("e*.json")):
        codex = json.loads(path.read_text("utf-8"))
        cid = codex["case"]
        e = etalon[key[cid]]
        proxy = RU[codex["label"]]
        others = [e["judge_prod"], b0.get(cid), mvp.get((e["case"], e["criterion"]))]
        if any(s and s != proxy for s in others):
            reason = "расхождение"
        elif pick_agreement(cid):
            reason = "совпадение"
        else:
            continue
        why[reason] += 1
        p = packets[cid]
        cards.append(
            {
                "id": cid,
                "repo": p["repo"],
                "sha": p["sha"],
                "pr": p["pr"],
                "work": p["assignment"]["title"],
                "role": (p.get("role") or {}).get("title"),
                "criterion": p["criterion"]["text"],
                "check": p["criterion"]["check"],
                "packet": str((f / "packets" / cid).resolve()),
                "codex": {
                    "label": codex["label"],
                    "confidence": codex.get("confidence"),
                    "evidence": codex.get("evidence") or [],
                    "note": codex.get("note"),
                },
            }
        )

    out = f / "review"
    out.mkdir(exist_ok=True)
    template = (Path(__file__).parent / "hw3_review_page.html").read_text("utf-8")
    human = f / "labels-human.json"
    saved = json.loads(human.read_text("utf-8")) if human.exists() else {}
    page = template.replace("/*CARDS*/[]", _js(cards))
    page = page.replace("/*SAVED*/{}", _js(saved))
    (out / "index.html").write_text(page, "utf-8")
    print(f"карточек: {len(cards)}, {why}")


if __name__ == "__main__":
    main()
