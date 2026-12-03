"""Калибровка уверенности агента: ECE, Brier, AUROC и порог «проверьте»."""

import pytest

from evaluation.calibration import LOW, by_level, calibrate
from scripts.agent_slices import calibration_row, confidences


def test_perfect_calibration_has_zero_ece():
    # в корзине 0,8 верны 4 из 5 — ровно 80 %
    c = calibrate([(0.8, True)] * 4 + [(0.8, False)])
    assert c.ece == pytest.approx(0.0)
    assert c.accuracy == pytest.approx(0.8)
    assert c.brier == pytest.approx((4 * 0.2**2 + 0.8**2) / 5)


def test_overconfident_agent():
    # пишет 0,99, а прав в половине случаев
    c = calibrate([(0.99, True), (0.99, False)])
    assert c.ece == pytest.approx(0.49)
    assert c.auroc == pytest.approx(0.5)  # уверенность не отличает верные от неверных
    assert (c.wrong, c.wrong_confident, c.low) == (1, 1, 0)


def test_auroc_and_low_threshold():
    c = calibrate([(0.99, True), (0.95, True), (0.6, False), (0.75, True), (0.8, False)])
    assert c.auroc == pytest.approx(5 / 6)  # из 6 пар «верный–неверный» одна наоборот: 0,75 < 0,8
    assert (c.low, c.low_wrong) == (3, 2)
    assert c.wrong_confident == 0


def test_edges():
    assert calibrate([]).n == 0
    assert calibrate([(1.0, True)]).auroc is None  # нет неверных — AUROC не определен
    assert calibrate([(1.0, True)]).ece == pytest.approx(0.0)


def test_by_level():
    levels = {label: (n, k) for label, n, k in by_level([(0.5, False), (LOW, True), (1.0, True)])}
    assert levels["ниже 0,7"] == (1, 0)
    assert levels["0,9–0,97"] == (1, 1)  # ровно порог — уже не «низкая»
    assert levels["0,97 и выше"] == (1, 1)
    assert levels["0,7–0,9"] == (0, 0)


def test_by_level_clamps_out_of_range():
    levels = {label: n for label, n, _ in by_level([(95, True), (-1, False)])}
    assert levels["0,97 и выше"] == 1 and levels["ниже 0,7"] == 1


def test_report_skips_answers_without_confidence():
    rows = [
        {"expected": "true_pii", "got": "true_pii", "answer": {"confidence": 0.9}},
        {"expected": "no_issue", "got": "no_issue", "answer": None},  # закрыто кодом без LLM
        {"expected": "true_pii", "got": "false_positive", "answer": {"confidence": 0.95}},
    ]
    assert confidences(rows) == [(0.9, True), (0.95, False)]
    assert "| набор | 2 | 50.0 % |" in calibration_row("набор", confidences(rows))
    assert calibration_row("пусто", []).startswith("| пусто | 0 |")
