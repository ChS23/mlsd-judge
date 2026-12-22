"""Метрики качества судьи по эталону и сравнение версий.

Единица оценки: вердикт, то есть сдача, критерий и, у личных работ, человек.
Ответ судьи: ``closed``, ``open`` или ``unsure``. Истина по эталону:
``True``, если критерий выполнен.

Истину знаем не везде одинаково хорошо. Эталон собирается так
(раздел 2.3 дизайн-документа, этап 1):

- модель другого семейства размечает все вердикты вслепую;
- человек размечает все случаи, где модель разошлась с судьёй, и
  случайную долю совпавших.

Поэтому суммы по эталону оцениваются стратифицированным
prediction-powered inference: в слое расхождений берём метки человека,
в слое совпадений метки модели с поправкой на их ошибку, измеренную по
случайной части с метками человека. Интервалы строим бутстрепом по
командам: вердикты одной команды зависимы.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

CLOSED, OPEN, UNSURE = "closed", "open", "unsure"
# веса функции потерь из этапа 2 раздела 2.3
LOSS_CLOSED, LOSS_OPEN, LOSS_UNSURE = 5.0, 1.0, 0.5


@dataclass(frozen=True)
class Item:
    """Вердикт эталона с метками.

    ``proxy`` это метка модели-разметчика, ``human`` метка человека или
    ``None``. ``stratum`` это ``"disagree"`` (модель разошлась с судьёй
    текущей версии, человек размечает всё) или ``"agree"`` (человек
    размечает случайную долю).
    """

    key: str
    team: str
    proxy: bool
    human: bool | None = None
    stratum: str = "agree"
    check_type: str = ""
    course: str = ""
    # сколько вердиктов выгрузки представляет этот: эталон отбирали с
    # квотами по ответу судьи, редкие ответы в нём чаще, чем в жизни
    weight: float = 1.0


# ---------------------------------------------------------------- суммы и PPI


def ppi_total(items: Sequence[Item], h: Callable[[Item, bool], float]) -> float:
    """Оценка суммы h(вердикт, истина) по всем вердиктам.

    В слое ``disagree`` человек разметил всё, берём его метку. В слое
    ``agree`` сумма по меткам модели плюс средняя поправка «человек минус
    модель» на размеченной случайной части, умноженная на размер слоя.
    Если в слое совпадений нет ни одной метки человека, поправка нулевая и
    оценка опирается на модель: это видно в отчёте по числу меток.
    """
    total = 0.0
    agree: list[Item] = []
    for it in items:
        if it.stratum == "disagree":
            if it.human is None:
                raise ValueError(f"у расхождения {it.key} нет метки человека")
            total += it.weight * h(it, it.human)
        else:
            agree.append(it)
    total += sum(it.weight * h(it, it.proxy) for it in agree)
    labeled = [(it, it.human) for it in agree if it.human is not None]
    if labeled:
        fix = sum(it.weight * (h(it, hum) - h(it, it.proxy)) for it, hum in labeled)
        fix /= sum(it.weight for it, _ in labeled)
        total += fix * sum(it.weight for it in agree)
    return total


def truth_of(it: Item) -> bool:
    """Лучшая точечная метка вердикта: человек, иначе модель."""
    human = it.human
    return it.proxy if human is None else human


# ---------------------------------------------------------------- метрики


@dataclass(frozen=True)
class Scores:
    false_closed: float  # (З и −) / все З, главная метрика
    closed_of_failed: float  # (З и −) / все −
    false_open: float  # (Н и +) / все +
    coverage: float  # (З + Н) / все
    n: int
    # средние потери на вердикт по функции из этапа 2 раздела 2.3:
    # 5 за ложное «закрыт», 1 за ложное «не закрыт», 0,5 за «не уверен»
    loss: float = math.nan
    # каппа Коэна между судьёй и истиной на уверенных ответах
    kappa: float = math.nan


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.nan


def scores(items: Sequence[Item], pred: dict[str, str]) -> Scores:
    """Метрики раздела 2.1 для ответов версии ``pred`` (ключ вердикта → ответ)."""
    its = [it for it in items if it.key in pred]

    def count(state: str, ok: bool | None) -> Callable[[Item, bool], float]:
        def h(it: Item, truth: bool) -> float:
            return float(pred[it.key] == state and (ok is None or truth == ok))

        return h

    closed_bad = ppi_total(its, count(CLOSED, False))
    open_good = ppi_total(its, count(OPEN, True))
    sure_good = ppi_total(its, count(CLOSED, True)) + open_good
    failed = ppi_total(its, lambda _it, t: float(not t))
    total = sum(it.weight for it in its)
    passed = total - failed
    n_closed = sum(it.weight for it in its if pred[it.key] == CLOSED)
    n_open = sum(it.weight for it in its if pred[it.key] == OPEN)
    n_unsure = total - n_closed - n_open
    return Scores(
        false_closed=_ratio(closed_bad, n_closed),
        closed_of_failed=_ratio(closed_bad, failed),
        false_open=_ratio(open_good, passed),
        coverage=_ratio(n_closed + n_open, total),
        n=len(its),
        loss=_ratio(
            LOSS_CLOSED * closed_bad + LOSS_OPEN * open_good + LOSS_UNSURE * n_unsure,
            total,
        ),
        kappa=_kappa(n_closed, n_open, closed_bad, open_good, sure_good),
    )


def _kappa(
    closed: float, opened: float, closed_bad: float, open_good: float, good: float
) -> float:
    """Каппа по суммам с весами: ответ судьи против истины."""
    n = closed + opened
    if n <= 0:
        return math.nan
    agree = 1 - (closed_bad + open_good) / n
    chance = (closed * good + opened * (n - good)) / n**2
    return _ratio(agree - chance, 1 - chance)


def kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Каппа Коэна для двух бинарных разметок."""
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


# ---------------------------------------------------------------- бутстреп


def _by_team(items: Iterable[Item]) -> dict[str, list[Item]]:
    teams: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        teams[it.team].append(it)
    return teams


def team_bootstrap(
    items: Sequence[Item],
    stat: Callable[[Sequence[Item]], float],
    n: int = 2000,
    seed: int = 0,
) -> list[float]:
    """Значения статистики на выборках команд с возвращением."""
    teams = _by_team(items)
    names = sorted(teams)
    # бутстреп, не криптография
    rnd = random.Random(seed)  # noqa: S311
    out = []
    for _ in range(n):
        sample = [it for t in rnd.choices(names, k=len(names)) for it in teams[t]]
        v = stat(sample)
        if not math.isnan(v):
            out.append(v)
    return out


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return math.nan
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}; {self.high:.3f}]"


def estimate(
    items: Sequence[Item],
    stat: Callable[[Sequence[Item]], float],
    n: int = 2000,
    seed: int = 0,
) -> Estimate:
    """Точечная оценка и 95-процентный перцентильный интервал по командам."""
    boot = team_bootstrap(items, stat, n=n, seed=seed)
    return Estimate(stat(items), quantile(boot, 0.025), quantile(boot, 0.975))


@dataclass(frozen=True)
class Diff:
    value: float
    low: float
    high: float
    p: float  # двусторонний бутстреп-p: разница не отличается от нуля


def paired_diff(
    items: Sequence[Item],
    a: dict[str, str],
    b: dict[str, str],
    metric: str = "false_closed",
    n: int = 2000,
    seed: int = 0,
) -> Diff:
    """Разница метрики ``b − a`` на общих вердиктах, бутстреп по командам.

    Обе версии судятся на одних и тех же выборках команд, поэтому разброс
    сложности критериев в разницу не попадает.
    """
    common = [it for it in items if it.key in a and it.key in b]

    def stat(xs: Sequence[Item]) -> float:
        return getattr(scores(xs, b), metric) - getattr(scores(xs, a), metric)

    boot = team_bootstrap(common, stat, n=n, seed=seed)
    below = sum(x <= 0 for x in boot) / len(boot) if boot else math.nan
    above = sum(x >= 0 for x in boot) / len(boot) if boot else math.nan
    return Diff(
        stat(common),
        quantile(boot, 0.025),
        quantile(boot, 0.975),
        min(1.0, 2 * min(below, above)),
    )


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Поправка Холма: какие гипотезы отвергаются на уровне ``alpha``."""
    order = sorted(pvalues, key=pvalues.__getitem__)
    m = len(order)
    out = dict.fromkeys(order, False)
    for i, k in enumerate(order):
        if pvalues[k] > alpha / (m - i):
            break
        out[k] = True
    return out


# ---------------------------------------------------------------- McNemar


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar(
    items: Sequence[Item], a: dict[str, str], b: dict[str, str]
) -> tuple[int, int, float]:
    """Точный тест McNemar по уверенным ответам обеих версий.

    Верно ли ответила версия на вердикте, решаем по лучшей точечной метке.
    Возвращает число случаев «верна только a», «верна только b» и p.
    """

    def right(pred: str, it: Item) -> bool:
        return (pred == CLOSED) == truth_of(it)

    only_a = only_b = 0
    for it in items:
        pa, pb = a.get(it.key), b.get(it.key)
        if pa not in (CLOSED, OPEN) or pb not in (CLOSED, OPEN):
            continue
        ra, rb = right(pa, it), right(pb, it)
        only_a += ra and not rb
        only_b += rb and not ra
    n = only_a + only_b
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2 * _binom_cdf(min(only_a, only_b), n, 0.5))
    return only_a, only_b, p


# ---------------------------------------------------------------- риск


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Верхняя граница доли ошибок k из n (односторонняя, Клоппер — Пирсон)."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    alpha = 1 - conf
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class RiskThreshold:
    threshold: float  # закрываем, если оценка вероятности невыполнения ниже
    accepted: int
    errors: int
    upper: float


def risk_threshold(
    calib: Sequence[tuple[float, bool]],
    alpha: float,
    conf: float = 0.95,
    grid: int = 10,
) -> RiskThreshold | None:
    """Порог «закрыт» с контролем риска, в духе SCOPE.

    ``calib``: пары (оценка вероятности, что критерий не выполнен; истина)
    для вердиктов, которые версия закрыла бы. Кандидаты в пороги это
    квантили оценок, ``grid`` штук. Для каждого считаем верхнюю границу
    доли ошибок среди принятых (Клоппер — Пирсон) с поправкой Бонферрони
    на число кандидатов и берём самый широкий порог, где граница не выше
    ``alpha``. Поправка нужна, потому что порог выбираем по тем же данным.
    """
    pts = sorted(calib, key=lambda x: x[0])
    if not pts:
        return None
    cuts = sorted(
        {
            pts[min(len(pts) - 1, round(q * len(pts) / grid))][0]
            for q in range(1, grid + 1)
        }
    )
    level = 1 - (1 - conf) / len(cuts)
    best: RiskThreshold | None = None
    for cut in cuts:
        accepted = [ok for score, ok in pts if score <= cut]
        errors = sum(not ok for ok in accepted)
        up = clopper_pearson_upper(errors, len(accepted), level)
        if up <= alpha:
            best = RiskThreshold(cut, len(accepted), errors, up)
    return best
