"""Досудить передачей сомнения в пересуде этапа 2.

Пересуд на сохранённой разведке прошёл без передачи сильной модели, а MVP
это судья с передачей. Чтобы не судить заново всё, сильная модель
отдельным прогоном судит только критерии с «не уверен», одной пробой, как
`judge_or_escalate`. Здесь её ответ подставляется по тому же правилу:
решила, значит её вердикт и отметка `escalated`; не уверена и она, значит
остаётся ответ первой модели.

    uv run python scripts/hw3_merge_escalation.py data/raw/hw3
"""

import json
import sys
from pathlib import Path

DECIDED = {"closed", "open"}


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def merge(rejudge: list[dict], strong: list[dict]) -> tuple[list[dict], int]:
    by_case = {r["case"]: r for r in strong if not r.get("error")}
    moved = 0
    out = []
    for r in rejudge:
        r = {**r, "states": dict(r.get("states") or {})}
        r["reasons"] = dict(r.get("reasons") or {})
        r["escalated"] = list(r.get("escalated") or [])
        s = by_case.get(r["case"]) or {}
        for crit, state in list(r["states"].items()):
            new = (s.get("states") or {}).get(crit)
            if state != "unsure" or new not in DECIDED:
                continue
            r["states"][crit] = new
            r["reasons"][crit] = (s.get("reasons") or {}).get(crit, "")
            r["escalated"].append(crit)
            moved += 1
        if s:
            for k in ("tokens_in", "tokens_out", "judge_in", "judge_out"):
                r[k] = (r.get(k) or 0) + (s.get(k) or 0)
        out.append(r)
    return out, moved


def main(folder: Path) -> None:
    runs = folder / "runs"
    rows, moved = merge(
        lines(runs / "stage2-rejudge" / "results.jsonl"),
        lines(runs / "stage2-rejudge-esc" / "results.jsonl"),
    )
    target = runs / "stage2-rejudge-merged"
    target.mkdir(exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (target / "results.jsonl").write_text(body, "utf-8")
    left = sum(v == "unsure" for r in rows for v in r["states"].values())
    print(f"сдач {len(rows)}, сомнение решила сильная модель {moved}, осталось {left}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
