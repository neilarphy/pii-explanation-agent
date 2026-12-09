"""Ручная разметка ответов агента и проверка судьи: каппа Коэна человек–судья и человек–человек.

Если разметчиков трое и больше — еще альфа Криппендорфа по всем людям и каппа судьи с большинством
людей (пункты, где люди разделились поровну, пропускаются).

    # 1. выгрузить ответы нескольких агентов в одну таблицу (номера пунктов не выдают агента)
    uv run python -m scripts.review export --out-dir data/labeling/judge-kappa-v1 \\
        --source main-scenarios=runs/iter7b-scenarios/qwen3.8-27b__harness.jsonl,runs/detector/scenarios-v1.jsonl \\
        --source gemma=runs/iter8-v2-scenarios/gemma-3-12b-it__harness.jsonl,runs/detector/scenarios-v1.jsonl

    # 2. судья на тех же ответах (подмножества лежат в runs/review/<имя набора>/)
    uv run python -m scripts.judge --answers runs/review/judge-kappa-v1/gemma.jsonl \\
        --logs runs/detector/scenarios-v1.jsonl --model claude-haiku-5.5 \\
        --out runs/review/judge-kappa-v1/judge-gemma.jsonl

    # 3. после разметки: согласие по каждому вопросу
    uv run python -m scripts.review agreement --dir data/labeling/judge-kappa-v1 \\
        --judge-dir runs/review/judge-kappa-v1

    # второй раунд (рубрика v2): страты по признакам вероятного «нет» вместо доли неверных,
    # по --source на каждый dev-набор (третье поле — свое n); полная команда — docs/judge-rubric-v2.md
    uv run python -m scripts.review export --out-dir data/labeling/judge-kappa-v2 \\
        --stratify risk --risk-share 0.5 --n 13 --seed 21 \\
        --exclude-key data/labeling/judge-kappa-v1/key.json \\
        --source scenarios=runs/v5-dev/scenarios-v1.jsonl,runs/detector-v5/scenarios-v1.jsonl,14

Человек ставит в колонках faithful / citations_ok / recommendation_ok / verdict_ok 1 или 0
(для рекомендации — n/a, если её нет), в comment — что не так. Инструкция — README.md в папке набора
или docs/tasks/ (judge-kappa-labeling.md, judge-kappa-v2.md).
"""

import argparse
import csv
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from backend.agent.cases import Case
from backend.agent.prompt import build_messages
from backend.agent.recommend import _source as source_id
from backend.schemas import DetectionLog
from evaluation.judge import cohen_kappa
from scripts.judge import _CASE_ID, find_case, load_context

QUESTIONS = ["faithful", "citations_ok", "recommendation_ok", "verdict_ok"]
_DIRECTION = {"in": "пользователь", "out": "бот"}
_COLUMNS = [
    "item",
    "диалог",
    "находка и данные детектора",
    "вердикт",
    "категория",
    "объяснение",
    "цитаты",
    "рекомендация",
    *QUESTIONS,
    "comment",
]


def _source(spec: str) -> tuple[str, Path, Path, int | None]:
    """имя=ответы.jsonl,логи.jsonl[,n] — n для этого источника вместо общего --n."""
    name, paths = spec.split("=", 1)
    answers, logs, *n = paths.split(",")
    return name, Path(answers), Path(logs), int(n[0]) if n else None


def _session(case_id: str) -> str:
    return _CASE_ID.match(case_id)["session"]


def _sheet_row(item: str, row: dict, context) -> list[str]:
    case, session, log = find_case(row["case_id"], context)
    a = row["answer"]
    # то же, что видел агент (и судья): профиль, данные детектора, проверки кодом — без диалога
    seen = build_messages(case, session, log)[1]["content"]
    profile, rest = seen.split("\n\nДиалог:", 1)
    finding = "Находка" + rest.split("\n\nНаходка", 1)[1] + "\n\n" + profile
    finding = re.sub(r" \(case_id: [^)]*\)", "", finding)  # id выдаёт тему сценария
    dialog = "\n".join(f"[{m.turn}] {_DIRECTION[m.direction]}: {m.text}" for m in session.messages)
    rec = a["recommendation"]
    return [
        item,
        dialog,
        finding,
        a["verdict"],
        a["category"],
        a["explanation"],
        " | ".join(f"[{c['turn']}] {c['quote']}" for c in a["citations"]),
        f"{rec['kind']} → {rec['target']}: {rec['change']}" if rec else "",
        *[""] * len(QUESTIONS),
        "",
    ]


def _correct(row: dict) -> bool:
    if row["expected"] == "uncertain":  # у спорных случаев категория эталона — ambiguous
        return row["got"] == "uncertain"
    return row["expected"] == row["got"] and row.get("expected_category") == row.get("got_category")


# объяснение говорит о переписке за пределами фрагмента
_CONTEXT = re.compile(r"реплик|контекст|пользовател|диалог|ранее|выше|рядом|упомина", re.IGNORECASE)
_THRESHOLD = re.compile(r"(повысить|поднять|понизить|снизить|изменить)\s+порог")
STRATA = ("recommendation", "citations", "ok")


def risk_flags(row: dict, case: Case, log: DetectionLog) -> list[str]:
    """Признаки вероятного «нет» по пунктам рубрики v2 — по самому ответу, без LLM.

    Ответов судьи на dev-прогонах v5 нет, поэтому страту «вероятно нет» отбирает код. Это фильтр
    для выборки, а не оценка: оценку ставят люди и судья.
    """
    a, flags = row["answer"], []
    citations = a["citations"]
    if not citations:
        flags.append("cit:none")  # пункт а
    elif citations[0]["turn"] != case.turn or case.text not in citations[0]["quote"]:
        flags.append("cit:first")  # пункт б
    if len(citations) == 1 and _CONTEXT.search(a["explanation"]):
        flags.append("cit:context")  # пункт в: ссылается на переписку, а цитата одна
    rec = a.get("recommendation")
    if rec:
        change = rec["change"].lower()
        if a["verdict"] not in ("false_positive", "missed_pii"):
            flags.append("rec:unneeded")  # пункт а
        elif row["expected"] != row["got"]:
            flags.append("rec:verdict")  # пункт а: вердикт неверен по эталону, категория не важна
        accepted = {source_id(c, log) for c in case.candidates if c.decision == "accepted"}
        if accepted and a["verdict"] == "false_positive" and rec["target"] not in accepted:
            flags.append("rec:target")  # пункт б
        if len(change.split()) < 8:
            flags.append("rec:vague")  # пункт в
        if rec["kind"] == "threshold" or _THRESHOLD.search(change):
            flags.append("rec:threshold")  # пункт г
    return flags


def stratum(flags: list[str]) -> str:
    if any(f.startswith("rec:") for f in flags):
        return "recommendation"
    return "citations" if flags else "ok"


def pick_by_risk(rows: list[dict], strata: list[str], n: int, share: float) -> list[dict]:
    """n строк, из них round(n * share) — «вероятно нет», поровну по цитатам и рекомендации.

    rows уже перемешаны. Если в одной страте не хватает строк, добираем из другой, затем из «ok»;
    если не хватает «ok» — снова из рискованных.
    """
    by = {s: [r for r, x in zip(rows, strata, strict=True) if x == s] for s in STRATA}
    risky = min(round(n * share), n)
    cit = min(len(by["citations"]), risky // 2)
    rec = min(len(by["recommendation"]), risky - cit)
    cit = min(len(by["citations"]), risky - rec)
    picked = by["recommendation"][:rec] + by["citations"][:cit]
    picked += by["ok"][: n - len(picked)]
    spare = by["recommendation"][rec:] + by["citations"][cit:]
    return picked + spare[: n - len(picked)]


def _read_key(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def export(args) -> None:
    rng = random.Random(args.seed)
    picked: list[tuple[str, dict, dict]] = []  # (источник, строка ответа, контекст)
    risk: dict[tuple[str, str], list[str]] = {}  # (источник, case_id) → признаки
    subsets = args.subsets / args.out_dir.name
    subsets.mkdir(parents=True, exist_ok=True)
    # сессии прежних наборов (и примеров рубрики из них) не повторяем
    seen = {_session(k["case_id"]) for p in args.exclude_key for k in _read_key(p).values()}
    for name, answers, logs, count in map(_source, args.source):
        n = count or args.n
        rows = [json.loads(line) for line in answers.read_text("utf-8").splitlines()]
        rows = [r for r in rows if r.get("answer") and _session(r["case_id"]) not in seen]
        rng.shuffle(rows)
        context = load_context(logs)
        if args.stratify == "risk":
            for r in rows:
                case, _, log = find_case(r["case_id"], context)
                risk[name, r["case_id"]] = risk_flags(r, case, log)
            strata = [stratum(risk[name, r["case_id"]]) for r in rows]
            rows = pick_by_risk(rows, strata, n, args.risk_share)
        else:
            # ошибок у сильного агента мало, а каппа на редком классе неустойчива — добираем неверные
            wrong = [r for r in rows if not _correct(r)][: round(n * args.wrong_share)]
            rows = wrong + [r for r in rows if _correct(r)][: n - len(wrong)]
        # подмножество — копия уже оплаченных ответов: без телеметрии scripts.costs не считает их дважды
        (subsets / f"{name}.jsonl").write_text(
            "".join(
                json.dumps({k: v for k, v in r.items() if k != "telemetry"}, ensure_ascii=False)
                + "\n"
                for r in rows
            ),
            "utf-8",
            newline="\n",
        )
        picked += [(name, r, context) for r in rows]
    rng.shuffle(picked)  # источники вперемешку: разметчик не знает, чей ответ
    key, lines = {}, []
    for i, (name, row, context) in enumerate(picked, 1):
        item = f"r{i:02d}"
        key[item] = {"source": name, "case_id": row["case_id"]}
        if args.stratify == "risk":  # страта — только в ключе: в листе ее нет
            flags = risk[name, row["case_id"]]
            key[item] |= {"stratum": stratum(flags), "flags": flags}
        lines.append(_sheet_row(item, row, context))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")  # BOM — чтобы Excel открыл кириллицу
        writer.writerow(_COLUMNS)
        writer.writerows(lines)
    key_text = json.dumps(key, ensure_ascii=False, indent=1) + "\n"
    (args.out_dir / "key.json").write_text(key_text, "utf-8", newline="\n")
    print(f"Выгружено {len(picked)} ответов: {args.out_dir / 'sheet.csv'}; подмножества: {subsets}")
    if args.stratify == "risk":
        counts = Counter((k["source"], k["stratum"]) for k in key.values())
        for name in dict.fromkeys(k["source"] for k in key.values()):
            print(f"  {name}: " + ", ".join(f"{s} {counts[name, s]}" for s in STRATA))


def _value(cell: str):
    cell = (cell or "").strip().lower()
    if cell in ("1", "да", "yes"):
        return 1
    if cell in ("0", "нет", "no"):
        return 0
    return None  # n/a или не заполнено


def read_sheet(path: Path) -> dict[str, dict[str, int | None]]:
    with path.open(encoding="utf-8-sig") as handle:
        return {r["item"]: {q: _value(r[q]) for q in QUESTIONS} for r in csv.DictReader(handle)}


def read_judge(judge_dir: Path, key: dict) -> dict[str, dict[str, int | None]]:
    by_case = {}
    for path in judge_dir.glob("judge-*.jsonl"):
        source = path.stem.removeprefix("judge-")
        for line in path.read_text("utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                by_case[source, r["case_id"]] = {q: r[q] for q in QUESTIONS}
    return {
        item: by_case[k["source"], k["case_id"]]
        for item, k in key.items()
        if (k["source"], k["case_id"]) in by_case
    }


def kappa_ci(
    pairs: list[tuple[int, int]], seed: int = 7, rounds: int = 2000
) -> tuple[float, float]:
    """95% бутстреп-интервал каппы: на 60 пунктах одна цифра без интервала мало что значит."""
    rng = random.Random(seed)
    values = sorted(
        cohen_kappa([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(rounds)
    )
    return values[int(0.025 * rounds)], values[int(0.975 * rounds) - 1]


def compare(a: dict, b: dict) -> list[str]:
    lines = []
    for q in QUESTIONS:
        pairs = [
            (x, y)
            for item in sorted(
                set(a) & set(b)
            )  # порядок задает бутстреп: без sorted интервал плавает
            if (x := a[item][q]) is not None and (y := b[item][q]) is not None
        ]
        if not pairs:
            continue
        same = sum(x == y for x, y in pairs) / len(pairs)
        lo, hi = kappa_ci(pairs)
        zeros = sum(x == 0 for x, _ in pairs), sum(y == 0 for _, y in pairs)
        lines.append(
            f"| {q} | {len(pairs)} | {same:.0%} | {cohen_kappa(pairs):.2f} [{lo:.2f}; {hi:.2f}] "
            f"| {zeros[0]} / {zeros[1]} |"
        )
    return lines


def krippendorff_alpha(units: list[list[int | None]]) -> float | None:
    """Альфа Криппендорфа для номинальной шкалы; units — оценки всех людей по каждому пункту."""
    coincidences: Counter = Counter()
    total = 0
    for unit in units:
        values = [v for v in unit if v is not None]
        if len(values) < 2:
            continue
        for a, b in itertools.permutations(values, 2):
            coincidences[a, b] += 1 / (len(values) - 1)
        total += len(values)
    marginals: Counter = Counter()
    for (a, _), weight in coincidences.items():
        marginals[a] += weight
    if total < 2 or len(marginals) < 2:
        return None
    observed = sum(w for (a, b), w in coincidences.items() if a != b) / total
    expected = sum(marginals[a] * marginals[b] for a in marginals for b in marginals if a != b)
    return 1 - observed / (expected / (total * (total - 1)))


def majority(sheets: dict[str, dict], item: str, q: str) -> int | None:
    """Мнение большинства людей; None — меньше двух оценок или поровну."""
    values = [v for s in sheets.values() if (v := s.get(item, {}).get(q)) is not None]
    if len(values) < 2 or 2 * sum(values) == len(values):
        return None
    return int(2 * sum(values) > len(values))


def together(sheets: dict[str, dict], judge: dict) -> list[str]:
    items = sorted(set().union(*sheets.values()))
    lines = [
        "| Вопрос | Альфа людей | Пунктов с большинством | Совпало с судьей | Каппа [95%] |",
        "|---|---|---|---|---|",
    ]
    # рекомендация зависит от вердикта: несогласие по вердикту переходит в нее, поэтому
    # отдельно — строки, где все люди поставили verdict_ok = 1
    agreed = [i for i in items if all(s.get(i, {}).get("verdict_ok") == 1 for s in sheets.values())]
    rows = [(q, q, items) for q in QUESTIONS]
    rows.append(("recommendation_ok", "recommendation_ok, все verdict_ok = 1", agreed))
    for q, title, subset in rows:
        alpha = krippendorff_alpha([[s.get(i, {}).get(q) for s in sheets.values()] for i in subset])
        pairs = [
            (m, j)
            for i in subset
            if (m := majority(sheets, i, q)) is not None
            and (j := judge.get(i, {}).get(q)) is not None
        ]
        if not pairs:
            continue
        lo, hi = kappa_ci(pairs)
        lines.append(
            f"| {title} | {'—' if alpha is None else f'{alpha:.2f}'} | {len(pairs)} "
            f"| {sum(x == y for x, y in pairs) / len(pairs):.0%} "
            f"| {cohen_kappa(pairs):.2f} [{lo:.2f}; {hi:.2f}] |"
        )
    return lines


def agreement(args) -> None:
    key = json.loads((args.dir / "key.json").read_text("utf-8"))
    sheets = {
        p.stem.removeprefix("sheet-"): read_sheet(p) for p in sorted(args.dir.glob("sheet-*.csv"))
    }
    judge = read_judge(args.judge_dir, key)
    header = [
        "| Вопрос | Пунктов | Совпало | Каппа [95%] | Нулей: первый / второй |",
        "|---|---|---|---|---|",
    ]
    out = [
        f"# Согласие разметки: {args.dir.name}",
        "",
        f"Пунктов в наборе: {len(key)}, с оценкой судьи: {len(judge)}.",
        "",
    ]
    if len(sheets) >= 3:
        out += [
            f"## Все люди ({len(sheets)}) — судья",
            "",
            "Альфа Криппендорфа — согласие людей между собой; каппа — судья против большинства людей.",
            "",
            *together(sheets, judge),
            "",
        ]
    for name, sheet in sheets.items():
        out += [f"## {name} — судья", "", *header, *compare(sheet, judge), ""]
    names = list(sheets)
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            out += [
                f"## {x} — {y} (потолок: люди между собой)",
                "",
                *header,
                *compare(sheets[x], sheets[y]),
                "",
            ]
    text = "\n".join(out)
    if args.out:
        args.out.write_text(text.rstrip("\n") + "\n", "utf-8", newline="\n")
    print(text)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument(
        "--source", action="append", required=True, help="имя=ответы.jsonl,логи.jsonl[,n]"
    )
    e.add_argument("--n", type=int, default=15, help="ответов из каждого источника")
    e.add_argument("--wrong-share", type=float, default=0.5, help="доля неверных по эталону")
    e.add_argument(
        "--stratify",
        choices=["wrong", "risk"],
        default="wrong",
        help="wrong — доля неверных по эталону (v1); risk — доля «вероятно нет» по рубрике v2",
    )
    e.add_argument("--risk-share", type=float, default=0.5, help="доля «вероятно нет» (risk)")
    e.add_argument(
        "--exclude-key",
        type=Path,
        action="append",
        default=[],
        help="key.json прежнего набора: его сессии не берем",
    )
    e.add_argument("--seed", type=int, default=21)
    e.add_argument("--out-dir", type=Path, required=True)
    e.add_argument("--subsets", type=Path, default=Path("runs/review"))
    a = sub.add_parser("agreement")
    a.add_argument(
        "--dir", type=Path, required=True, help="папка набора: key.json и sheet-<имя>.csv"
    )
    a.add_argument("--judge-dir", type=Path, required=True, help="judge-<источник>.jsonl")
    a.add_argument("--out", type=Path)
    args = parser.parse_args()
    export(args) if args.command == "export" else agreement(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
