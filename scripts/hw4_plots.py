"""Графики нагрузочного теста из reports/hw4/*.json.

uv run --group load python scripts/hw4_plots.py reports/hw4
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
    }
)


def by_clients(steps: list[dict], key: str) -> tuple[list, list, list, list]:
    """Медиана и размах по сериям для каждой ступени."""
    xs = sorted({s["clients"] for s in steps})
    mid, lo, hi = [], [], []
    for x in xs:
        vals = [s[key] for s in steps if s["clients"] == x]
        mid.append(statistics.median(vals))
        lo.append(mid[-1] - min(vals))
        hi.append(max(vals) - mid[-1])
    return xs, mid, lo, hi


def http(out: Path) -> None:
    data = json.loads((out / "http.json").read_text())
    steps = data["steps"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    x, m, lo, hi = by_clients(steps, "checks_per_s")
    a.errorbar(x, m, yerr=[lo, hi], fmt="o-", color=BLUE, capsize=3)
    a.set(title="Проверок в секунду")
    for key, color, name in (
        ("submit_p95_ms", BLUE, "p95"),
        ("submit_p99_ms", ORANGE, "p99"),
    ):
        x, m, lo, hi = by_clients(steps, key)
        b.errorbar(x, m, yerr=[lo, hi], fmt="o-", color=color, capsize=3)
        b.annotate(name, (x[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                   va="center", color=INK)  # fmt: skip
    b.set(title="POST /v1/checks, мс")
    for ax in (a, b):
        ax.set(xscale="log", xlabel="клиентов одновременно")
        ax.set_xticks(x, [str(v) for v in x])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(right=x[-1] * 1.8)
        ax.set_ylim(bottom=0)
    n = len({s["series"] for s in steps})
    fig.suptitle(
        f"Сервис в Docker, 2 CPU и 1 ГБ, заглушка модели; медиана и размах {n} серий",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "http.svg", metadata={"Date": None})


def wave(out: Path) -> None:
    runs = json.loads((out / "wave.json").read_text())["runs"]
    scale = [r for r in runs if r["exp"] == "scale"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    for n, color in ((40, BLUE), (120, ORANGE)):
        rs = [r for r in scale if r["n"] == n]
        q = [r["quota"] for r in rs]
        a.plot(q, [r["check_p95_min"] for r in rs], "o-", color=color)
        a.annotate(
            f"{n} сдач",
            (q[-1], rs[-1]["check_p95_min"]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
        b.plot(q, [r["wave_minutes"] for r in rs], "o-", color=color)
        b.annotate(
            f"{n} сдач",
            (q[-1], rs[-1]["wave_minutes"]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    a.axhline(10, color=MUTED, linestyle="--", linewidth=1)
    a.annotate("цель 10 мин", (6, 10), xytext=(0, 4), textcoords="offset points",
               color=MUTED)  # fmt: skip
    a.set(title="Сдача до вердикта, p95, мин")
    b.set(title="Вся волна, мин")
    for ax in (a, b):
        ax.set(xscale="log", xlabel="квота модели = обработчиков")
        qs = sorted({r["quota"] for r in scale})
        ax.set_xticks(qs, [str(v) for v in qs])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(right=qs[-1] * 1.9)
        ax.set_ylim(bottom=0)
    fig.suptitle("Волна сдач по следу проверок прода", color=INK)
    fig.tight_layout()
    fig.savefig(out / "wave.svg", metadata={"Date": None})

    rows = [r for r in runs if r["exp"] == "limit"]
    names = [
        "потолок\nравен квоте" if r["limit"] == r["quota"]
        else f"без потолка,\n{r['retries']} повторов"
        for r in rows
    ]  # fmt: skip
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, vals, title in (
        (a, [r["done"] for r in rows], "Сдач с вердиктом из 40"),
        (b, [r["llm"]["codes"].get("429", 0) for r in rows], "Ответов модели 429"),
    ):
        bars = ax.bar(names, vals, color=BLUE, width=0.5)
        ax.bar_label(bars, color=INK, padding=2)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    fig.suptitle("Волна 40 сдач, квота 6, обработчиков 12", color=INK)
    fig.tight_layout()
    fig.savefig(out / "limit.svg", metadata={"Date": None})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    http(out)
    wave(out)
