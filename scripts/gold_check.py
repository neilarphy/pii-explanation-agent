"""Ручная сверка автоэталона test-v1: человек вслепую ставит категорию находкам набора.

    uv run python -m scripts.gold_check export      # → data/labeling/gold-check-v1/{sheet.csv,key.json}
    uv run python -m scripts.gold_check score       # sheet-*.csv → docs/reports/final/gold-check.md

Набор без автоэталона (wildchat-ru: реальный трафик, эталон ставят люди):

    uv run python -m scripts.gold_check export --logs N:/pii-runtime/wildchat-ru/logs-v5.jsonl \\
        --dir N:/pii-runtime/wildchat-ru/labeling --limit 200 --by type --per-session 2
    uv run python -m scripts.gold_check agree --dir N:/pii-runtime/wildchat-ru/labeling \\
        --answers N:/pii-runtime/wildchat-ru/final.jsonl --out docs/reports/final/wildchat-ru.md

Эталон агента автоматический: вердикт выводится из разметки фрагментов (`evaluation.metrics.expected`).
Здесь человек, не видевший ни разметки, ни ответов агента, ставит категорию каждой находке сам
(pii / sensitive / none / unsure). Отчет: согласие человека с автоэталоном (каппа по «маскировать /
нет» с бутстрап-интервалом) и точность агента по обоим эталонам на одних и тех же находках.

Лист собирается из логов детектора, до прогона агента. Находок больше LIMIT — стратифицированная
выборка по (вид находки, вердикт эталона), seed 0; порядок перемешан. `--by type` — слои (домен, вид,
тип детектора) для наборов без эталона; `--per-session N` — не больше N находок на сессию, одно значение
фрагмента — один раз (иначе длинный диалог со списком займет весь лист).

`page` — тот же лист страницей для разметчика (`label.html` рядом с `sheet.csv`): один файл без сети,
кнопки 1–4, ответы сохраняются в браузере, в конце скачивается `sheet-<имя>.csv` в формате листа.

`agree` — эталон из двух листов: согласие людей (каппа «маскировать / нет» с интервалом), расхождения
и «не уверен» у одного из двух — в `disputed.csv` третьему; его ответы в `resolved.csv` (те же колонки).
Эталон: совпавшая категория, иначе решение третьего. По нему — точность агента, потеря ПДн (человек:
маскировать, агент: нет) и снятые ложные срабатывания (человек: нет, агент: нет), по доменам.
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
    for domain, session, log, gold in load_records(logs):
        turns = {m.turn: m.text for m in session.messages}
        for case in build_cases(log, session):
            text = turns[case.turn]
            if text[case.start : case.end] != case.text:
                raise ValueError(f"{case.id}: границы не совпадают с текстом")
            verdict, category = expected(case, gold)
            out.append(
                {
                    "case_id": case.id,
                    "domain": domain,
                    "session": session.id,
                    "kind": case.kind,
                    "type": case.type,
                    "text": case.text,
                    "context": marked(text, case.start, case.end),
                    "expected": verdict,
                    "category": category,
                }
            )
    return out


def layer(r: dict, by: str) -> tuple:
    return (
        (r["kind"], r["expected"])
        if by == "expected"
        else (r["domain"], r["kind"], r["type"] or "")
    )


def thin(rows: list[dict], per_session: int, rng: random.Random) -> list[dict]:
    """Не больше per_session находок на сессию, одно значение фрагмента — один раз."""
    rows = list(rows)
    rng.shuffle(rows)
    seen, used, out = set(), Counter(), []
    for r in rows:
        value = " ".join(r["text"].lower().split())
        if value in seen or used[r["session"]] >= per_session:
            continue
        seen.add(value)
        used[r["session"]] += 1
        out.append(r)
    return sorted(out, key=lambda r: r["case_id"])


def pick(
    rows: list[dict], limit: int, seed: int, by: str = "expected", per_session: int = 0
) -> list[dict]:
    """Все находки, а если их больше limit — пропорционально по слоям (`layer`)."""
    rng = random.Random(seed)
    if per_session:
        rows = thin(rows, per_session, rng)
    if len(rows) <= limit:
        chosen = list(rows)
    else:
        strata = defaultdict(list)
        for r in rows:
            strata[layer(r, by)].append(r)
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
    items = pick(rows, args.limit, args.seed, args.by, args.per_session)
    args.dir.mkdir(parents=True, exist_ok=True)
    key = {}
    with (args.dir / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i, r in enumerate(items, 1):
            item = f"g{i:03d}"
            w.writerow((item, r["context"], r["text"], r["type"] or "", "", ""))
            key[item] = {
                k: r[k] for k in ("case_id", "domain", "kind", "type", "expected", "category")
            }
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


def page(args) -> int:
    """sheet.csv → label.html: данные встроены в страницу, сеть не нужна."""
    with (args.dir / "sheet.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [
            {
                "item": r["item"],
                "text": r["сообщение"],
                "fragment": r["фрагмент"],
                "type": r["тип детектора"],
            }
            for r in csv.DictReader(f)
        ]
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")  # текст не закроет <script>
    template = Path(__file__).with_name("label_page.html").read_text("utf-8")
    html = template.replace("/*ROWS*/[]", data).replace("/*SHEET*/", args.dir.name)
    (args.dir / "label.html").write_text(html, "utf-8", newline="\n")
    print(f"{args.dir / 'label.html'}: {len(rows)} строк")
    return 0


MASKED = ("false_positive", "no_issue")  # ответ агента «не маскировать»


def outcome(rows: list[tuple[dict, str, str | None]]) -> list[str]:
    """rows: (строка ключа, категория эталона, ответ агента) → строки таблицы метрик."""
    entity = [(v, c) for v, c, _ in rows if v["kind"] == "entity"]
    precise = sum(decision(c) == "маскировать" for _, c in entity)
    lines = [
        f"| Находок с эталоном | {len(rows)} |",
        f"| ПДн по эталону среди находок детектора | {share(precise, len(entity))} |",
    ]
    answered = [(v, c, g) for v, c, g in rows if g not in (None, "ошибка")]
    if not answered:
        return lines
    right = sum(g == verdict(v["kind"], c) for v, c, g in answered)
    pii = [g for _, c, g in answered if decision(c) == "маскировать"]
    clean = [g for _, c, g in answered if decision(c) == "нет"]
    unsure = sum(g == "uncertain" for *_, g in answered)
    lost = sum(g in MASKED for g in pii)
    removed = sum(g in MASKED for g in clean)
    return [
        *lines,
        f"| Точность агента | {share(right, len(answered))} |",
        f"| Потеря ПДн: эталон «маскировать», агент «нет» | {share(lost, len(pii))} |",
        f"| Снятые ложные: эталон «нет», агент «нет» | {share(removed, len(clean))} |",
        f"| Агент «не уверен» | {share(unsure, len(answered))} |",
    ]


def agree(args) -> int:
    data = json.loads((args.dir / "key.json").read_text("utf-8"))
    key = data["items"]
    sheets = sorted(args.dir.glob("sheet-*.csv"))
    if len(sheets) != 2:
        print(f"в {args.dir} нужно ровно два sheet-*.csv, найдено {len(sheets)}")
        return 1
    (na, a), (nb, b) = ((p.stem.removeprefix("sheet-"), read_sheet(p)) for p in sheets)
    both = sorted(set(a) & set(b))
    pairs = [
        (int(decision(a[i]) == "маскировать"), int(decision(b[i]) == "маскировать"))
        for i in both
        if "не уверен" not in (decision(a[i]), decision(b[i]))
    ]
    kappa = "—"
    if pairs:
        lo, hi = kappa_ci(pairs)
        kappa = f"{cohen_kappa(pairs):.2f} [{lo:.2f}; {hi:.2f}]"
    disputed = [i for i in both if decision(a[i]) != decision(b[i])]
    with (args.dir / "sheet.csv").open(encoding="utf-8-sig", newline="") as f:
        blank = {row["item"]: row for row in csv.DictReader(f)}
    with (args.dir / "disputed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i in disputed:
            w.writerow([blank[i][c] for c in COLUMNS])
    resolved = read_sheet(args.dir / "resolved.csv") if (args.dir / "resolved.csv").exists() else {}
    gold = {i: a[i] for i in both if i not in disputed}
    gold |= {i: resolved[i] for i in disputed if i in resolved}
    got = {r["case_id"]: r["got"] for r in load(str(args.answers))} if args.answers.exists() else {}
    table = Counter((decision(a[i]), decision(b[i])) for i in both)
    order = ("маскировать", "нет", "не уверен")
    lines = [
        f"# {args.title}: эталон людей и точность агента",
        "",
        f"Логи: `{data['logs']}`; в листе {len(key)} находок из {data['total']}. Разметчики: {na}, {nb} "
        f"(вслепую); расхождений {len(disputed)}, решено третьим {len(set(disputed) & set(resolved))}. "
        f"Ответы агента: `{args.answers.as_posix()}`{'' if got else ' (нет)'}. "
        "Методика — docstring `scripts/gold_check.py`.",
        "",
        "## Согласие людей",
        "",
        f"Оценили оба: {len(both)}; совпало решение: {share(len(both) - len(disputed), len(both))}; "
        f"каппа «маскировать / нет» (без «не уверен», n = {len(pairs)}): {kappa}.",
        "",
        f"| {na} ↓ / {nb} → | " + " | ".join(order) + " |",
        "|---|---|---|---|",
        *(f"| {x} | " + " | ".join(str(table[(x, y)]) for y in order) + " |" for x in order),
        "",
    ]
    for name, keep in [
        ("Все", lambda d: True),
        *((d, lambda x, d=d: x == d) for d in sorted({v["domain"] for v in key.values()})),
    ]:
        rows = [
            (key[i], c, got.get(key[i]["case_id"]))
            for i, c in sorted(gold.items())
            if keep(key[i]["domain"])
        ]
        lines += [f"## {name}", "", "| | Значение |", "|---|---|", *outcome(rows), ""]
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
    e.add_argument("--by", choices=("expected", "type"), default="expected")
    e.add_argument("--per-session", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, default=DIR)
    s.add_argument("--answers", type=Path, default=ANSWERS)
    s.add_argument("--out", type=Path, default=OUT)
    g = sub.add_parser("agree")
    g.add_argument("--dir", type=Path, required=True)
    g.add_argument("--answers", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--title", default="wildchat-ru")
    pg = sub.add_parser("page")
    pg.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    return {"export": export, "score": score, "agree": agree, "page": page}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
