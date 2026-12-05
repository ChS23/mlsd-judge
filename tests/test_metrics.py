import math
import random

import pytest

from judge.metrics import (
    CLOSED,
    OPEN,
    UNSURE,
    Item,
    clopper_pearson_upper,
    estimate,
    holm,
    kappa,
    mcnemar,
    paired_diff,
    ppi_total,
    risk_threshold,
    scores,
)


def test_ppi_uses_human_in_disagreements_and_corrects_agreements():
    items = [
        Item("d1", "T1", proxy=True, human=False, stratum="disagree"),
        Item("a1", "T1", proxy=True, human=False),  # модель ошиблась
        Item("a2", "T2", proxy=True, human=True),
        Item("a3", "T2", proxy=True),
        Item("a4", "T3", proxy=True),
    ]
    failed = ppi_total(items, lambda _it, t: float(not t))
    # расхождение: 1; совпадения: модель даёт 0, поправка (1 + 0) / 2 на 4
    assert failed == pytest.approx(1 + 0 + 0.5 * 4)


def test_ppi_requires_human_label_for_disagreements():
    with pytest.raises(ValueError, match="нет метки человека"):
        ppi_total([Item("d", "T", True, stratum="disagree")], lambda _i, _t: 1.0)


def test_scores_on_fully_labeled_set():
    items = [
        Item("1", "T1", proxy=True, human=True),
        Item("2", "T1", proxy=False, human=False),
        Item("3", "T2", proxy=False, human=False),
        Item("4", "T2", proxy=True, human=True),
    ]
    pred = {"1": CLOSED, "2": CLOSED, "3": OPEN, "4": UNSURE}
    s = scores(items, pred)
    assert s.false_closed == pytest.approx(1 / 2)
    assert s.closed_of_failed == pytest.approx(1 / 2)
    assert s.false_open == pytest.approx(0)
    assert s.coverage == pytest.approx(3 / 4)


def test_kappa():
    assert kappa([True, False, True, False], [True, False, True, False]) == 1
    assert math.isnan(kappa([], []))
    assert kappa([True, True, False, False], [True, False, True, False]) == 0


def test_bootstrap_interval_contains_value():
    rnd = random.Random(1)
    items = [
        Item(f"{t}-{i}", f"T{t}", proxy=rnd.random() > 0.2, human=None)
        for t in range(8)
        for i in range(10)
    ]
    pred = {it.key: CLOSED for it in items}
    e = estimate(items, lambda xs: scores(xs, pred).false_closed, n=300)
    assert e.low <= e.value <= e.high


def test_paired_diff_sees_better_version():
    items = [
        Item(f"{t}-{i}", f"T{t}", proxy=i % 3 != 0, human=None)
        for t in range(8)
        for i in range(9)
    ]
    sloppy = {it.key: CLOSED for it in items}
    careful = {it.key: CLOSED if it.proxy else OPEN for it in items}
    d = paired_diff(items, sloppy, careful, n=300)
    assert d.value < 0
    assert d.high < 0
    assert d.p < 0.05


def test_holm():
    assert holm({"a": 0.001, "b": 0.04, "c": 0.5}) == {
        "a": True,
        "b": False,
        "c": False,
    }


def test_mcnemar_counts_discordant_pairs():
    items = [Item(str(i), "T", proxy=True) for i in range(10)]
    a = {str(i): OPEN for i in range(10)}
    b = {str(i): CLOSED for i in range(10)}
    only_a, only_b, p = mcnemar(items, a, b)
    assert (only_a, only_b) == (0, 10)
    assert p < 0.01


def test_clopper_pearson_upper():
    assert clopper_pearson_upper(0, 0) == 1.0
    # ноль ошибок из 50: верхняя граница около 3/50 («правило трёх»)
    assert clopper_pearson_upper(0, 50) == pytest.approx(0.058, abs=0.003)


def test_risk_threshold_takes_widest_safe_cut():
    # 300 уверенных и верных, дальше половина ошибок
    calib = [(i / 1000, True) for i in range(300)] + [
        (0.3 + i / 1000, i % 2 == 0) for i in range(200)
    ]
    r = risk_threshold(calib, alpha=0.05)
    assert r is not None
    assert r.upper <= 0.05
    assert r.accepted >= 250
    assert r.threshold < 0.35


def test_risk_threshold_none_when_too_few():
    assert risk_threshold([(0.1, True)], alpha=0.05) is None


def test_weights_restore_population_shares():
    # в эталоне поровну закрытых и открытых, в жизни закрытых втрое больше
    items = [
        Item("c1", "T1", proxy=False, human=False, stratum="disagree", weight=3),
        Item("c2", "T2", proxy=True, human=True, stratum="disagree", weight=3),
        Item("o1", "T1", proxy=False, human=False, stratum="disagree", weight=1),
        Item("o2", "T2", proxy=False, human=False, stratum="disagree", weight=1),
    ]
    pred = {"c1": CLOSED, "c2": CLOSED, "o1": OPEN, "o2": OPEN}
    s = scores(items, pred)
    assert s.false_closed == pytest.approx(0.5)
    # невыполненных 3 + 1 + 1 из 8, ложно закрыт один весом 3
    assert s.closed_of_failed == pytest.approx(3 / 5)


def test_loss_weights_errors_by_cost():
    # одно ложное «закрыт», одно ложное «не закрыт», одно «не уверен», один верный
    items = [
        Item(k, "T1", proxy=t, human=t, stratum="disagree")
        for k, t in (("a", False), ("b", True), ("c", True), ("d", True))
    ]
    pred = {"a": CLOSED, "b": OPEN, "c": UNSURE, "d": CLOSED}
    assert scores(items, pred).loss == pytest.approx((5 + 1 + 0.5) / 4)
