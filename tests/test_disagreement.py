"""Лист ручной проверки ошибок агента: окно вокруг фрагмента, отбор, чтение разметки, чья сторона."""

import pytest

from scripts import disagreement as d


def row(i, type_, expected, got):
    return {"case_id": f"s{i}-t0-e1", "type": type_, "text": "x", "expected": expected, "got": got}


def test_marked_short_and_long():
    assert d.marked("живу в Москве", 7, 13) == "живу в ⟦Москве⟧"
    text = "а" * 2000 + "Иван" + "б" * 2000
    out = d.marked(text, 2000, 2004)
    assert out.startswith("…") and out.endswith("…")
    assert "⟦Иван⟧" in out
    assert len(out) == 2 * d.CONTEXT + 4 + 2 + 2


def test_pick_all_errors_and_controls():
    rows = [row(i, "ADDRESS", "true_pii", "false_positive") for i in range(6)]
    rows += [row(10 + i, "ADDRESS", "true_pii", "true_pii") for i in range(10)]
    rows += [row(30 + i, "EMAIL", "no_issue", "no_issue") for i in range(10)]
    items = d.pick(rows, seed=0, controls=4)
    roles = [role for _, role in items]
    assert roles.count("error") == 6 and roles.count("control") == 4
    controls = [r for r, role in items if role == "control"]
    assert all(r["expected"] == r["got"] for r in controls)
    assert all(r["type"] == "ADDRESS" for r in controls)  # в пропорции к типам ошибок
    assert d.pick(rows, seed=0, controls=4) == items  # детерминированно


def test_read_sheet(tmp_path):
    path = tmp_path / "sheet-x.csv"
    path.write_text("item,категория\nd001,PII\nd002,?\nd003,\nd004,none\n", "utf-8-sig")
    assert d.read_sheet(path) == {"d001": "pii", "d004": "none"}
    path.write_text("item,категория\nd001,да\n", "utf-8-sig")
    with pytest.raises(ValueError):
        d.read_sheet(path)


def test_side():
    error = {"expected": "true_pii", "got": "false_positive"}
    assert d.side(False, error) == "агент"
    assert d.side(True, error) == "эталон"
    assert d.side(True, {"expected": "false_positive", "got": "uncertain"}) == "оба"


def test_corrected_takes_agent_side_only_where_human_agrees():
    from scripts.disagreement import corrected, filter_table

    key = {
        "d1": {"case_id": "a", "role": "error", "expected": "true_pii", "got": "false_positive"},
        "d2": {"case_id": "b", "role": "error", "expected": "true_pii", "got": "false_positive"},
        "d3": {"case_id": "c", "role": "control", "expected": "true_pii", "got": "true_pii"},
    }
    sheet = {"d1": "none", "d2": "pii", "d3": "pii"}  # d1 — человек за агента, d2 — за эталон
    rows = [
        {"case_id": "a", "kind": "entity", "expected": "true_pii", "got": "false_positive"},
        {"case_id": "b", "kind": "entity", "expected": "true_pii", "got": "false_positive"},
        {"case_id": "c", "kind": "entity", "expected": "true_pii", "got": "true_pii"},
    ]
    fixed = corrected(key, sheet, rows)
    assert [r["expected"] for r in fixed] == ["false_positive", "true_pii", "true_pii"]
    table = filter_table(key, sheet, rows)
    assert table[4].startswith("| набора | 2/3 ")
    assert table[5].startswith("| с поправкой человека | 1/2 ")
