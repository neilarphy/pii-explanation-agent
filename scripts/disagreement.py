"""Ручная проверка ошибок агента: прав агент по политике проекта или эталон набора.

    uv run python -m scripts.disagreement export     # → data/labeling/disagreement-v1/{sheet.csv,key.json}
    uv run python -m scripts.disagreement score      # sheet-*.csv → docs/reports/metrics/disagreement.md

Ошибка агента — ответ, не совпавший с эталоном набора. Часть таких ошибок — расхождение разметки набора
с политикой проекта (отдельный город, ящик организации, дата без пометки в эталоне). Эвристика
`scripts.agent_slices.disagreement` находит кандидатов, но решать должен человек: в лист идут все ошибки,
а не только кандидаты, плюс контрольные находки, где агент и эталон совпали. Порядок перемешан,
лист не выдает ни ответ агента, ни эталон: человек ставит категорию по политике сам.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from backend.agent.cases import build_cases
from evaluation.agent_metrics import as_filter
from evaluation.stats import interval, wilson
from scripts.agent_slices import disagreement, load, ok
from scripts.evaluate import load_records

ANSWERS = Path("runs/iter10-fill/redmadrobot.jsonl")
LOGS = Path("runs/detector/redmadrobot.jsonl")
DIR = Path("data/labeling/disagreement-v1")
OUT = Path("docs/reports/metrics/disagreement.md")
CONTROLS = 20
SEED = 0
CONTEXT = 600  # символов вокруг фрагмента, если реплика длиннее LONG
LONG = 1500
MASK = ("true_pii", "missed_pii")  # вердикты «маскировать»
CATEGORIES = ("pii", "sensitive", "none")
COLUMNS = ("item", "сообщение", "фрагмент", "тип детектора", "категория", "comment")


def marked(text: str, start: int, end: int) -> str:
    """Реплика с фрагментом в ⟦ ⟧; длинная — окном вокруг фрагмента."""
    lo, hi = 0, len(text)
    if len(text) > LONG:
        lo, hi = max(0, start - CONTEXT), min(len(text), end + CONTEXT)
    head = "…" if lo > 0 else ""
    tail = "…" if hi < len(text) else ""
    return f"{head}{text[lo:start]}⟦{text[start:end]}⟧{text[end:hi]}{tail}"


def spans(logs: Path) -> dict[str, str]:
    """case_id → реплика с отмеченным фрагментом."""
    out = {}
    for _, session, log, _ in load_records(logs):
        turns = {m.turn: m.text for m in session.messages}
        for case in build_cases(log, session):
            text = turns[case.turn]
            if text[case.start : case.end] != case.text:
                raise ValueError(f"{case.id}: границы не совпадают с текстом")
            out[case.id] = marked(text, case.start, case.end)
    return out


def pick(rows: list[dict], seed: int, controls: int) -> list[tuple[dict, str]]:
    """Все ошибки и контрольные верные ответы тех же типов, в той же пропорции."""
    wrong = [r for r in rows if not ok(r)]
    right = [r for r in rows if ok(r)]
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for r in right:
        by_type[r.get("type")].append(r)
    need = Counter(r.get("type") for r in wrong)
    chosen: list[dict] = []
    for typ, n in need.most_common():
        k = round(controls * n / len(wrong))
        pool = by_type.get(typ, [])
        chosen += rng.sample(pool, min(k, len(pool)))
    rest = [r for r in right if r not in chosen]
    chosen += rng.sample(rest, max(0, controls - len(chosen)))
    items = [(r, "error") for r in wrong] + [(r, "control") for r in chosen[:controls]]
    rng.shuffle(items)
    return items


def export(args) -> int:
    rows = [r for r in load(str(args.answers)) if r["got"] != "ошибка"]
    context = spans(args.logs)
    items = pick(rows, args.seed, args.controls)
    args.dir.mkdir(parents=True, exist_ok=True)
    key = {}
    with (args.dir / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i, (r, role) in enumerate(items, 1):
            item = f"d{i:03d}"
            w.writerow((item, context[r["case_id"]], r["text"], r.get("type") or "", "", ""))
            key[item] = {
                "case_id": r["case_id"],
                "role": role,
                "type": r.get("type"),
                "expected": r["expected"],
                "got": r["got"],
                "heuristic": disagreement(r) if role == "error" else None,
            }
    (args.dir / "key.json").write_text(
        json.dumps(
            {"answers": str(args.answers).replace("\\", "/"), "seed": args.seed, "items": key},
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        "utf-8",
        newline="\n",
    )
    roles = Counter(v["role"] for v in key.values())
    print(
        f"{args.dir}/sheet.csv: {len(key)} строк — ошибок {roles['error']}, контрольных {roles['control']}"
    )
    return 0


def read_sheet(path: Path) -> dict[str, str]:
    """item → категория человека ('pii' / 'sensitive' / 'none'); пустые и «?» пропускаем."""
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cat = (row.get("категория") or "").strip().lower()
            if cat in CATEGORIES:
                out[row["item"]] = cat
            elif cat not in ("", "?"):
                raise ValueError(
                    f"{path.name}, {row['item']}: категория «{cat}» не из {CATEGORIES}"
                )
    return out


def share(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({interval(lo, hi)})"


def side(human_mask: bool, v: dict) -> str:
    gold = v["expected"] in MASK
    agent = v["got"] in MASK
    if gold == agent:
        return "оба"  # бывает у контрольных: агент и эталон совпали
    return "агент" if human_mask == agent else "эталон"


def report(key: dict, sheet: dict[str, str], total: int, correct: int, name: str) -> list[str]:
    errors = [(i, v) for i, v in key.items() if v["role"] == "error"]
    controls = [(i, v) for i, v in key.items() if v["role"] == "control"]
    rated = [(i, v) for i, v in errors if i in sheet]
    sides = Counter(side(sheet[i] != "none", v) for i, v in rated)
    agree = sum((sheet[i] != "none") == (v["expected"] in MASK) for i, v in controls if i in sheet)
    n_ctrl = sum(i in sheet for i, _ in controls)
    fixed = correct + sides["агент"]
    lines = [
        f"## {name}",
        "",
        f"Оценено ошибок: {len(rated)} из {len(errors)}, контрольных: {n_ctrl} из {len(controls)}.",
        "",
        "| | Доля |",
        "|---|---|",
        f"| Человек на стороне агента | {share(sides['агент'], len(rated))} |",
        f"| Человек на стороне эталона | {share(sides['эталон'], len(rated))} |",
        f"| Агент и эталон оба «маскировать» или оба «нет» (разошлись в виде вердикта) "
        f"| {share(sides['оба'], len(rated))} |",
        f"| Контрольные: человек согласен с эталоном | {share(agree, n_ctrl)} |",
        f"| Точность агента по эталону набора | {share(correct, total)} |",
        f"| Точность, если считать правым того, кого выбрал человек | {share(fixed, total)} |",
        "",
        "По эвристике кандидатов (`scripts.agent_slices.disagreement`):",
        "",
        "| Эвристика | Ошибок | Человек за агента |",
        "|---|---|---|",
    ]
    groups: dict[str, list[str]] = defaultdict(list)
    for i, v in rated:
        groups[v["heuristic"] or "не кандидат"].append(i)
    for h, ids in sorted(groups.items()):
        k = sum(side(sheet[i] != "none", key[i]) == "агент" for i in ids)
        lines.append(f"| {h} | {len(ids)} | {share(k, len(ids))} |")
    return [*lines, ""]


def corrected(key: dict, sheet: dict[str, str], rows: list[dict]) -> list[dict]:
    """Ответы, где у ошибок, в которых человек на стороне агента, эталон заменен вердиктом агента."""
    fixed = {
        v["case_id"]
        for i, v in key.items()
        if v["role"] == "error" and i in sheet and side(sheet[i] != "none", v) == "агент"
    }
    return [{**r, "expected": r["got"]} if r["case_id"] in fixed else r for r in rows]


def filter_table(key: dict, sheet: dict[str, str], rows: list[dict]) -> list[str]:
    """Агент как фильтр после детектора: по эталону набора и с поправкой человека."""
    lines = [
        "Агент как фильтр (все ответы набора; поправка — тоже верхняя оценка):",
        "",
        "| Эталон | Потерял настоящих ПДн | Снял ложных срабатываний |",
        "|---|---|---|",
    ]
    for name, rs in (("набора", rows), ("с поправкой человека", corrected(key, sheet, rows))):
        f = as_filter(rs)
        lines.append(
            f"| {name} | {share(f.true_lost, f.true_found)} | {share(f.false_removed, f.false_found)} |"
        )
    return [*lines, ""]


def score(args) -> int:
    data = json.loads((args.dir / "key.json").read_text("utf-8"))
    key = data["items"]
    rows = [r for r in load(data["answers"]) if r["got"] != "ошибка"]
    total, correct = len(rows), sum(ok(r) for r in rows)
    sheets = sorted(args.dir.glob("sheet-*.csv"))
    if not sheets:
        print(f"в {args.dir} нет sheet-*.csv")
        return 1
    lines = [
        "# Ошибки агента на redmadrobot: проверка человеком",
        "",
        f"Ответы: `{data['answers']}`. Лист: `{args.dir}/sheet.csv`, собран "
        "`python -m scripts.disagreement export`. Методика — docstring скрипта.",
        "",
        "«Точность, если считать правым того, кого выбрал человек» — верхняя оценка: человек проверял "
        "только ошибки, верные ответы не перепроверял (их качество видно по контрольным).",
        "",
    ]
    for path in sheets:
        sheet = read_sheet(path)
        lines += report(key, sheet, total, correct, path.stem.removeprefix("sheet-"))
        lines += filter_table(key, sheet, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines).rstrip("\n") + "\n", "utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--answers", type=Path, default=ANSWERS)
    e.add_argument("--logs", type=Path, default=LOGS)
    e.add_argument("--dir", type=Path, default=DIR)
    e.add_argument("--controls", type=int, default=CONTROLS)
    e.add_argument("--seed", type=int, default=SEED)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, default=DIR)
    s.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
