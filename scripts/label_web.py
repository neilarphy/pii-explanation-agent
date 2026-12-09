"""Разметка листа для каппы судьи в браузере: одна строка — одна карточка, оценки клавишами.

    uv run python -m scripts.label_web --name mikhail
    # → http://127.0.0.1:8765, ответы пишутся в data/labeling/judge-kappa-v1/sheet-<name>.csv
    uv run python -m scripts.label_web --name mikhail --check   # проверить лист перед сдачей
    uv run python -m scripts.label_web --name mikhail --dir data/labeling/judge-kappa-v2 --rubric v2

Только стандартная библиотека. Страница видит лишь `sheet.csv` (и твой лист, если он уже начат):
ни ключа, ни судьи, ни чужих листов, поэтому разметка остается слепой. Каждое нажатие сохраняется
сразу, закрыть и продолжить можно в любой момент. Как размечать — docs/tasks/judge-kappa-labeling.md,
для рубрики v2 — docs/tasks/judge-kappa-v2.md.
"""

import argparse
import contextlib
import csv
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.validate_judge_kappa_sheet import validate

DIR = Path("data/labeling/judge-kappa-v1")
SCORES = ["faithful", "citations_ok", "recommendation_ok", "verdict_ok"]
EDITABLE = [*SCORES, "comment"]
# Подсказки на экране для рубрики v2 — сжатые пункты из evaluation/judge.py; у v1 они в label_web.html.
HINTS_V2 = {
    "citations_ok": (
        "Рубрика v2, первое «нет» — 0: а) цитаты есть; б) первая — из реплики находки и "
        "содержит фрагмент целиком, соседние слова можно; в) все, что объяснение говорит о "
        "переписке за пределами фрагмента, процитировано; г) остальные цитаты относятся к "
        "объяснению. Верность вердикта здесь не оцениваешь."
    ),
    "recommendation_ok": (
        "Рубрика v2, первое «нет» — 0: а) вердикт false_positive или missed_pii и он верен "
        "(категория не важна); б) адресат участвовал в находке (для пропуска можно и новое "
        "правило в профиле); в) названо, какие фрагменты и что с ними сделать; г) порог — только "
        "с типом, значением и объяснением, почему другие находки не пострадают; целый тип или "
        "тема не исключаются. n/a, если рекомендации нет."
    ),
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


class Sheet:
    def __init__(self, source: Path, out: Path):
        self.header, src = read_csv(source)
        self.out = out
        self.lock = threading.Lock()
        if out.exists():
            header, rows = read_csv(out)
            if header != self.header or [r["item"] for r in rows] != [r["item"] for r in src]:
                raise SystemExit(f"{out}: строки или колонки не совпадают с {source}")
            for a, b in zip(src, rows, strict=True):
                if any(a[k] != b[k] for k in self.header if k not in EDITABLE):
                    raise SystemExit(f"{out}: строка {a['item']} изменена вне колонок оценок")
            self.rows = rows
        else:
            self.rows = src
            write_csv(out, self.header, self.rows)

    def save(self, item: str, values: dict[str, str]) -> None:
        with self.lock:
            row = next(r for r in self.rows if r["item"] == item)
            for k in EDITABLE:
                if k in values:
                    row[k] = str(values[k])
            write_csv(self.out, self.header, self.rows)


def handler(sheet: Sheet, page: bytes, questions: dict[str, str] | None = None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/rows":
                data = {"rows": sheet.rows, "file": str(sheet.out), "questions": questions or {}}
                self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/save":
                return self._send(404, b"not found", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sheet.save(body["item"], body["values"])
            self._send(200, b"{}", "application/json")

    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True, help="твое имя латиницей: sheet-<name>.csv")
    ap.add_argument("--dir", type=Path, default=DIR)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--rubric", choices=["v1", "v2"], default="v1", help="подсказки к вопросам")
    ap.add_argument("--check", action="store_true", help="проверить готовый лист и выйти")
    args = ap.parse_args()
    if args.check:
        try:
            validate(args.dir / "sheet.csv", args.dir / f"sheet-{args.name}.csv")
        except (OSError, ValueError, csv.Error) as error:
            print(f"Лист не готов: {error}")
            return 1
        print("Лист готов: 60 строк, все оценки на месте.")
        return 0
    sheet = Sheet(args.dir / "sheet.csv", args.dir / f"sheet-{args.name}.csv")
    page = (Path(__file__).with_name("label_web.html")).read_bytes()
    questions = HINTS_V2 if args.rubric == "v2" else {}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(sheet, page, questions))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Разметка: {url}\nЛист: {sheet.out}\nРубрика: {args.rubric}")
    print("Ctrl+C — выход, все уже сохранено.")
    webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
