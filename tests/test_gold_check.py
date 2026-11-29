"""Ручная сверка автоэталона test-v1: отбор, чтение листа, вердикт по категории, отчет."""

import pytest

from scripts import gold_check as g


def row(i, kind, expected_):
    return {"case_id": f"s{i}-t0-e1", "kind": kind, "expected": expected_}


def test_pick_all_when_small_and_deterministic():
    rows = [row(i, "entity", "true_pii") for i in range(5)]
    items = g.pick(rows, limit=10, seed=0)
    assert sorted(r["case_id"] for r in items) == sorted(r["case_id"] for r in rows)
    assert g.pick(rows, limit=10, seed=0) == items


def test_pick_stratified():
    rows = [row(i, "entity", "true_pii") for i in range(60)]
    rows += [row(100 + i, "entity", "false_positive") for i in range(30)]
    rows += [row(200 + i, "rejected", "no_issue") for i in range(9)]
    rows += [row(300, "scan", "missed_pii")]
    items = g.pick(rows, limit=20, seed=0)
    assert len(items) == 20 and len({r["case_id"] for r in items}) == 20
    kinds = [(r["kind"], r["expected"]) for r in items]
    # по пропорции 12, но квоты в сумме 21 > 20: лишнее снято с самого крупного слоя
    assert kinds.count(("entity", "true_pii")) == 11
    assert kinds.count(("entity", "false_positive")) == 6
    assert ("scan", "missed_pii") in kinds  # редкий слой не теряется
    assert g.pick(rows, limit=20, seed=0) == items


def test_read_sheet(tmp_path):
    path = tmp_path / "sheet-x.csv"
    path.write_text("item,категория\ng001,PII\ng002,?\ng003,\ng004,none\n", "utf-8-sig")
    assert g.read_sheet(path) == {"g001": "pii", "g002": "unsure", "g004": "none"}
    path.write_text("item,категория\ng001,да\n", "utf-8-sig")
    with pytest.raises(ValueError):
        g.read_sheet(path)


def test_verdict_matches_expected_rule():
    assert g.verdict("entity", "sensitive") == "true_pii"
    assert g.verdict("entity", "none") == "false_positive"
    assert g.verdict("rejected", "pii") == "missed_pii"
    assert g.verdict("scan", "none") == "no_issue"
    assert g.verdict("entity", "unsure") == "uncertain"
    assert g.decision("ambiguous") == "не уверен"


def test_report_agreement_and_agent_accuracy():
    key = {
        "g001": {"case_id": "a", "kind": "entity", "expected": "true_pii", "category": "pii"},
        "g002": {"case_id": "b", "kind": "entity", "expected": "true_pii", "category": "pii"},
        "g003": {"case_id": "c", "kind": "rejected", "expected": "no_issue", "category": "none"},
    }
    sheet = {"g001": "pii", "g002": "none", "g003": "none"}
    got = {"a": "true_pii", "b": "false_positive", "c": "no_issue"}
    text = "\n".join(g.report(key, sheet, got, "m"))
    assert "| Решение человека совпало с автоэталоном | 2/3 = 66.7 %" in text
    assert "| по автоэталону | 2/3 = 66.7 %" in text
    assert "| по эталону человека | 3/3 = 100.0 %" in text
