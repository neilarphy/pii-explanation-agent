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


def test_rubric_v2_questions_reach_the_page(tmp_path):
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from scripts.label_web import QUESTIONS, SCORES, handler

    assert QUESTIONS["v1"] == {}  # у v1 подсказки остаются в label_web.html
    assert set(QUESTIONS["v2"]) == {"citations_ok", "recommendation_ok"} <= set(SCORES)
    source, out = tmp_path / "sheet.csv", tmp_path / "sheet-x.csv"
    _write(source, [_row("r01", "привет")])
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), handler(Sheet(source, out), b"", QUESTIONS["v2"])
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/rows"
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read())
    finally:
        server.shutdown()
    assert data["questions"] == QUESTIONS["v2"] and data["rows"][0]["item"] == "r01"
