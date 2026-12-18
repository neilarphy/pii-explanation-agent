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


def wc(i, session, text, type_="PERSON", domain="wildchat-a"):
    return {
        "case_id": f"c{i}",
        "session": session,
        "text": text,
        "kind": "entity",
        "type": type_,
        "domain": domain,
        "expected": "false_positive",
    }


def test_thin_caps_session_and_dedupes_value():
    rows = [wc(1, "s1", "Иван"), wc(2, "s1", "Петр"), wc(3, "s1", "Анна"), wc(4, "s2", "иван ")]
    kept = g.pick(rows, limit=10, seed=0, by="type", per_session=2)
    assert sum(r["session"] == "s1" for r in kept) <= 2
    assert len({" ".join(r["text"].lower().split()) for r in kept}) == len(kept)


def test_pick_by_type_keeps_rare_type():
    rows = [wc(i, f"s{i}", f"v{i}") for i in range(40)]
    rows += [wc(100, "s100", "1234", "INN", "wildchat-b")]
    items = g.pick(rows, limit=10, seed=0, by="type")
    assert any(r["type"] == "INN" for r in items)


def test_agree_kappa_disputed_and_resolved(tmp_path):
    items = {
        "g001": {
            "case_id": "a",
            "domain": "wildchat-a",
            "kind": "entity",
            "type": "PERSON",
            "expected": "false_positive",
            "category": "none",
        },
        "g002": {
            "case_id": "b",
            "domain": "wildchat-b",
            "kind": "entity",
            "type": "PERSON",
            "expected": "false_positive",
            "category": "none",
        },
        "g003": {
            "case_id": "c",
            "domain": "wildchat-b",
            "kind": "entity",
            "type": "PHONE",
            "expected": "false_positive",
            "category": "none",
        },
    }
    (tmp_path / "key.json").write_text(
        '{"logs": "x", "total": 3, "items": ' + __import__("json").dumps(items) + "}", "utf-8"
    )
    head = ",".join(g.COLUMNS) + "\n"
    (tmp_path / "sheet.csv").write_text(
        head + "".join(f"{i},ctx,v,PERSON,,\n" for i in items), "utf-8-sig"
    )
    (tmp_path / "sheet-x.csv").write_text(
        head + "g001,,,,pii,\ng002,,,,none,\ng003,,,,pii,\n", "utf-8-sig"
    )
    (tmp_path / "sheet-y.csv").write_text(
        head + "g001,,,,pii,\ng002,,,,none,\ng003,,,,none,\n", "utf-8-sig"
    )
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        '{"case_id": "a", "got": "false_positive"}\n'
        '{"case_id": "b", "got": "false_positive"}\n'
        '{"case_id": "c", "got": "true_pii"}\n',
        "utf-8",
    )
    out = tmp_path / "r.md"
    args = type("A", (), {"dir": tmp_path, "answers": answers, "out": out, "title": "t"})
    assert g.agree(args) == 0
    disputed = (tmp_path / "disputed.csv").read_text("utf-8-sig").splitlines()
    assert len(disputed) == 2 and disputed[1].startswith("g003,ctx")
    text = out.read_text("utf-8")
    assert "расхождений 1, решено третьим 0" in text
    assert "| Потеря ПДн: эталон «маскировать», агент «нет» | 1/1 = 100.0 %" in text  # g001
    (tmp_path / "resolved.csv").write_text(head + "g003,,,,pii,\n", "utf-8-sig")
    g.agree(args)
    text = out.read_text("utf-8")
    assert "решено третьим 1" in text
    assert "| Точность агента | 2/3 = 66.7 %" in text


def test_page_embeds_rows_safely(tmp_path):
    head = ",".join(g.COLUMNS) + "\n"
    (tmp_path / "sheet.csv").write_text(
        head + 'g001,"а ⟦Иван⟧ </script> б",Иван,PERSON,,\n', "utf-8-sig"
    )
    args = type("A", (), {"dir": tmp_path})
    assert g.page(args) == 0
    html = (tmp_path / "label.html").read_text("utf-8")
    assert "<\\/script> б" in html and "/*ROWS*/" not in html
    assert html.count("</script>") == 1
