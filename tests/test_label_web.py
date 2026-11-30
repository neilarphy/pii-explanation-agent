import csv

import pytest

from scripts.label_web import Sheet, read_csv

HEADER = [
    "item",
    "диалог",
    "faithful",
    "citations_ok",
    "recommendation_ok",
    "verdict_ok",
    "comment",
]


def _write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)


def _row(item, text):
    return dict.fromkeys(HEADER, "") | {"item": item, "диалог": text}


def test_creates_sheet_and_saves_only_scores(tmp_path):
    source, out = tmp_path / "sheet.csv", tmp_path / "sheet-x.csv"
    _write(source, [_row("r01", "привет"), _row("r02", "пока")])
    sheet = Sheet(source, out)
    sheet.save("r02", {"verdict_ok": "0", "comment": "не та категория", "диалог": "подмена"})
    _, rows = read_csv(out)
    assert rows[1]["verdict_ok"] == "0" and rows[1]["comment"] == "не та категория"
    assert rows[1]["диалог"] == "пока"
    assert Sheet(source, out).rows[1]["verdict_ok"] == "0"  # продолжение с того же места


def test_refuses_sheet_with_changed_source_column(tmp_path):
    source, out = tmp_path / "sheet.csv", tmp_path / "sheet-x.csv"
    _write(source, [_row("r01", "привет")])
    _write(out, [_row("r01", "исправлено")])
    with pytest.raises(SystemExit):
        Sheet(source, out)
