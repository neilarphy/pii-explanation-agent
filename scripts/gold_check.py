"""Ручная сверка автоэталона test-v1: человек вслепую ставит категорию находкам набора.

    uv run python -m scripts.gold_check export      # → data/labeling/gold-check-v1/{sheet.csv,key.json}
    uv run python -m scripts.gold_check score       # sheet-*.csv → docs/reports/final/gold-check.md

Эталон агента автоматический: вердикт выводится из разметки фрагментов (`evaluation.metrics.expected`).
Здесь человек, не видевший ни разметки, ни ответов агента, ставит категорию каждой находке сам
(pii / sensitive / none / unsure). Отчет: согласие человека с автоэталоном (каппа по «маскировать /
нет» с бутстрап-интервалом) и точность агента по обоим эталонам на одних и тех же находках.

Лист собирается из логов детектора, до прогона агента. Находок больше LIMIT — стратифицированная
выборка по (вид находки, вердикт эталона), seed 0; порядок перемешан.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from backend.agent.cases import build_cases
from evaluation.judge import cohen_kappa
from evaluation.metrics import expected
from evaluation.stats import interval, wilson
from scripts.agent_slices import load
from scripts.disagreement import marked
from scripts.evaluate import load_records
from scripts.review import kappa_ci

LOGS = Path("runs/detector-v5/test-v1.jsonl")
ANSWERS = Path("runs/final/test-v1.jsonl")
DIR = Path("data/labeling/gold-check-v1")
OUT = Path("docs/reports/final/gold-check.md")
LIMIT = 120
SEED = 0
CATEGORIES = ("pii", "sensitive", "none", "unsure")
COLUMNS = ("item", "сообщение", "фрагмент", "тип детектора", "категория", "comment")


def cases(logs: Path) -> list[dict]:
    """Все находки набора: реплика с фрагментом и автоэталон."""
    out = []
    for _, session, log, gold in load_records(logs):
        turns = {m.turn: m.text for m in session.messages}
        for case in build_cases(log, session):
            text = turns[case.turn]
            if text[case.start : case.end] != case.text:
                raise ValueError(f"{case.id}: границы не совпадают с текстом")
            verdict, category = expected(case, gold)
            out.append(
                {
                    "case_id": case.id,
                    "kind": case.kind,
                    "type": case.type,
                    "text": case.text,
                    "context": marked(text, case.start, case.end),
                    "expected": verdict,
                    "category": category,
                }
            )
    return out


def pick(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Все находки, а если их больше limit — пропорционально по (вид, вердикт эталона)."""
    rng = random.Random(seed)
    if len(rows) <= limit:
        chosen = list(rows)
    else:
        strata = defaultdict(list)
        for r in rows:
            strata[(r["kind"], r["expected"])].append(r)
        # квота слоя пропорциональна его размеру, но не меньше 1: редкий вид находки не теряется;
        # перебор снимаем с самого крупного слоя, недобор добираем случайно из остатка
        quota = {s: max(1, round(limit * len(p) / len(rows))) for s, p in strata.items()}
        while sum(quota.values()) > limit:
            quota[max(quota, key=lambda s: (quota[s], s))] -= 1
        chosen = []
        for s, pool in sorted(strata.items()):
            chosen += rng.sample(pool, quota[s])
        rest = [r for r in rows if r not in chosen]
        chosen += rng.sample(rest, limit - len(chosen))
    rng.shuffle(chosen)
    return chosen


def export(args) -> int:
    rows = cases(args.logs)
    items = pick(rows, args.limit, args.seed)
    args.dir.mkdir(parents=True, exist_ok=True)
    key = {}
    with (args.dir / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i, r in enumerate(items, 1):
            item = f"g{i:03d}"
            w.writerow((item, r["context"], r["text"], r["type"] or "", "", ""))
            key[item] = {k: r[k] for k in ("case_id", "kind", "type", "expected", "category")}
    (args.dir / "key.json").write_text(
        json.dumps(
            {
                "logs": str(args.logs).replace("\\", "/"),
                "seed": args.seed,
                "total": len(rows),
                "items": key,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        "utf-8",
        newline="\n",
    )
    print(f"{args.dir}/sheet.csv: {len(key)} строк из {len(rows)} находок")
    return 0


def read_sheet(path: Path) -> dict[str, str]:
    """item → категория человека; пустые пропускаем, «?» — то же, что unsure."""
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cat = (row.get("категория") or "").strip().lower()
            if cat == "?":
                cat = "unsure"
            if cat in CATEGORIES:
                out[row["item"]] = cat
            elif cat:
                raise ValueError(
                    f"{path.name}, {row['item']}: категория «{cat}» не из {CATEGORIES}"
                )
    return out


def decision(category: str) -> str:
    """Категория → решение: маскировать, нет или «не уверен»."""
    if category in ("unsure", "ambiguous"):
        return "не уверен"
    return "нет" if category == "none" else "маскировать"


def verdict(kind: str, category: str) -> str:
    """Вердикт по категории человека — по тому же правилу, что `evaluation.metrics.expected`."""
    d = decision(category)
    if d == "не уверен":
        return "uncertain"
    if kind == "entity":
        return "true_pii" if d == "маскировать" else "false_positive"
    return "missed_pii" if d == "маскировать" else "no_issue"


def share(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({interval(lo, hi)})"


def report(key: dict, sheet: dict[str, str], got: dict[str, str], name: str) -> list[str]:
    rated = [(i, v) for i, v in key.items() if i in sheet]
    same = sum(decision(sheet[i]) == decision(v["category"]) for i, v in rated)
    pairs = [
        (int(decision(sheet[i]) == "маскировать"), int(decision(v["category"]) == "маскировать"))
        for i, v in rated
        if "не уверен" not in (decision(sheet[i]), decision(v["category"]))
    ]
    kappa = ""
    if pairs:
        lo, hi = kappa_ci(pairs)
        kappa = f"{cohen_kappa(pairs):.2f} [{lo:.2f}; {hi:.2f}]"
    table = Counter((decision(v["category"]), decision(sheet[i])) for i, v in rated)
    order = ("маскировать", "нет", "не уверен")
    lines = [
        f"## {name}",
        "",
        f"Оценено находок: {len(rated)} из {len(key)}.",
        "",
        "| | Значение |",
        "|---|---|",
        f"| Решение человека совпало с автоэталоном | {share(same, len(rated))} |",
        f"| Каппа «маскировать / нет» (без «не уверен», n = {len(pairs)}) | {kappa or '—'} |",
        "",
        "| Автоэталон ↓ / человек → | " + " | ".join(order) + " |",
        "|---|---|---|---|",
        *(f"| {a} | " + " | ".join(str(table[(a, b)]) for b in order) + " |" for a in order),
        "",
    ]
    answered = [(i, v) for i, v in rated if got.get(v["case_id"]) not in (None, "ошибка")]
    if answered:
        auto = sum(got[v["case_id"]] == v["expected"] for _, v in answered)
        human = sum(got[v["case_id"]] == verdict(v["kind"], sheet[i]) for i, v in answered)
        lines += [
            "| Точность агента на этих находках | |",
            "|---|---|",
            f"| по автоэталону | {share(auto, len(answered))} |",
            f"| по эталону человека | {share(human, len(answered))} |",
            "",
        ]
    return lines


def score(args) -> int:
    data = json.loads((args.dir / "key.json").read_text("utf-8"))
    key = data["items"]
    sheets = sorted(args.dir.glob("sheet-*.csv"))
    if not sheets:
        print(f"в {args.dir} нет sheet-*.csv")
        return 1
    got = {r["case_id"]: r["got"] for r in load(str(args.answers))} if args.answers.exists() else {}
    lines = [
        "# test-v1: ручная сверка автоэталона",
        "",
        f"Логи: `{data['logs']}`; в листе {len(key)} находок из {data['total']}. Ответы агента: "
        f"`{args.answers.as_posix()}`{'' if got else ' (нет — точность агента не считается)'}. "
        "Методика — docstring `scripts/gold_check.py`, протокол — `docs/final-protocol.md`.",
        "",
    ]
    for path in sheets:
        lines += report(key, read_sheet(path), got, path.stem.removeprefix("sheet-"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines).rstrip("\n") + "\n", "utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--logs", type=Path, default=LOGS)
    e.add_argument("--dir", type=Path, default=DIR)
    e.add_argument("--limit", type=int, default=LIMIT)
    e.add_argument("--seed", type=int, default=SEED)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, default=DIR)
    s.add_argument("--answers", type=Path, default=ANSWERS)
    s.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
