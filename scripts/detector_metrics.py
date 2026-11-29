"""Метрики детектора во всех схемах и видах разметки — по сохраненным логам, без LLM и без GPU.

    uv run python -m scripts.detector_metrics            # → docs/reports/metrics/detector.md
    uv run python -m scripts.detector_metrics --logs runs/detector-v5         --out docs/reports/metrics/detector-v5.md        # детектор v5

Логи — <logs>/*.jsonl (scripts/run_detector.py, в git их нет: там тексты датасетов). Свои наборы
(сценарии, hidden, test-v1) входят в отчет, если их лог есть в папке. Как
читать цифры — docs/metrics.md, как они считаются — evaluation/span_eval.py.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from backend.schemas import type_family
from evaluation.metrics import score_detector
from evaluation.span_eval import NOT_PII, SCHEMES, VIEWS, Report, annotated_types, evaluate
from evaluation.stats import cluster_bootstrap, interval
from scripts.evaluate import load_records

LOGS = Path("runs/detector")
DATASETS = {  # название → файл лога в папке; эти три обязательны
    "pii-bench, domain": "pii-bench.jsonl",
    "pii-bench, entity": "pii-bench-entity.jsonl",
    "redmadrobot": "redmadrobot.jsonl",
}
OPTIONAL = {
    "свои сценарии": "scenarios-v1.jsonl",
    "hidden-v1": "hidden-v1.jsonl",
    "test-v1": "test-v1.jsonl",
}
OUT = Path("docs/reports/metrics/detector.md")


def f(x: float) -> str:
    return f"{x:.2f}"


def vectors(report: Report) -> list[tuple[int, ...]]:
    """По сессии: COR, эталон, предсказания (схема type), COR strict, символы tp, fp, fn."""
    return [
        (
            s["type"].cor,
            s["type"].possible,
            s["type"].actual,
            s["strict"].cor,
            c.tp,
            c.fp,
            c.fn,
        )
        for s, c in report.per_session
    ]


def _sum(rows):
    return [sum(col) for col in zip(*rows, strict=True)] if rows else [0] * 7


def type_f1(rows) -> float:
    cor, possible, actual, *_ = _sum(rows)
    return 2 * cor / (possible + actual) if possible + actual else 0.0


def char_recall(rows) -> float:
    *_, tp, _, fn = _sum(rows)
    return tp / (tp + fn) if tp + fn else 0.0


def overview(name: str, records, annotated: set[str]) -> tuple[list[str], dict]:
    lines, reports = [], {}
    for view in VIEWS:
        r = evaluate(records, view, annotated)
        reports[view.name] = r
        rows = vectors(r)
        ci_f1 = cluster_bootstrap(rows, type_f1)
        ci_chars = cluster_bootstrap(rows, char_recall)
        s = r.schemes
        lines.append(
            f"| {name} | {view.name} | {s['type'].possible} | {f(s['strict'].f())} "
            f"| {f(s['exact'].f())} | {f(s['partial'].f(partial=True))} "
            f"| **{f(s['type'].f())}** ({interval(*ci_f1)}) | {f(s['type'].f(beta=2))} "
            f"| {f(r.chars.recall)} ({interval(*ci_chars)}) | {f(r.chars.precision)} |"
        )
    return lines, reports


def by_type(name: str, report: Report) -> list[str]:
    lines = []
    for label, t in sorted(report.by_label.items(), key=lambda kv: -kv[1].possible):
        lines.append(
            f"| {name} | {label} | {t.possible} | {t.actual} | {f(t.precision())} "
            f"| {f(t.recall())} | {f(t.f())} |"
        )
    return lines


def legacy(name: str, records) -> str:
    rep = score_detector([(log, gold) for _, log, gold in records])
    tp = sum(s.tp for s in rep.by_type.values())
    fp = sum(s.fp for s in rep.by_type.values())
    fn = sum(s.fn for s in rep.by_type.values())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return f"| {name} | {tp} | {fp} | {fn} | {f(p)} | {f(r)} | {f(2 * p * r / (p + r) if p + r else 0)} |"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", type=Path, default=LOGS, help="папка с логами детектора")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    loaded = {}
    for name, file in {**DATASETS, **OPTIONAL}.items():
        path = args.logs / file
        if not path.exists():
            if name in OPTIONAL:
                continue
            print(f"нет {path}: логи детектора делает scripts/run_detector.py")
            return 1
        loaded[name] = [(s, log, gold) for _, s, log, gold in load_records(path)]
    first_log = next(iter(loaded.values()))[0][1]

    head, types, domains, outside, unchecked, old = [], [], [], [], [], []
    summary = {}
    for name, records in loaded.items():
        annotated = annotated_types(gold for _, _, gold in records)
        lines, reports = overview(name, records, annotated)
        head += lines
        types += by_type(name, reports["профиль"])
        old.append(legacy(name, records))
        summary[name] = {
            view: {
                **{s: round(r.schemes[s].f(partial=s == "partial"), 4) for s in SCHEMES},
                "type_f2": round(r.schemes["type"].f(beta=2), 4),
                "char_recall": round(r.chars.recall, 4),
                "char_precision": round(r.chars.precision, 4),
                "gold": r.schemes["type"].possible,
            }
            for view, r in reports.items()
        }
        gold_out = Counter(
            g.type
            for _, _, gold in records
            for g in gold
            if g.detector_type is None and g.category not in NOT_PII
        )
        outside.append(
            f"| {name} | "
            + (", ".join(f"{t} {n}" for t, n in gold_out.most_common()) or "—")
            + " |"
        )
        preds_out = Counter(
            type_family(e.type)
            for _, log, _ in records
            for e in log.entities
            if type_family(e.type) not in annotated
        )
        unchecked.append(
            f"| {name} | "
            + (", ".join(f"{t} {n}" for t, n in preds_out.most_common()) or "—")
            + " |"
        )
        if name == "pii-bench, domain":
            by_domain = defaultdict(list)
            for rec in records:
                by_domain[rec[0].meta.get("domain", "?")].append(rec)
            view = VIEWS[0]
            for dom, recs in sorted(by_domain.items()):
                r = evaluate(recs, view, annotated)
                ci = cluster_bootstrap(vectors(r), type_f1)
                domains.append(
                    f"| {dom} | {len(recs)} | {r.schemes['type'].possible} "
                    f"| {f(r.schemes['strict'].f())} | {f(r.schemes['type'].f())} ({interval(*ci)}) "
                    f"| {f(r.chars.recall)} |"
                )

    model = first_log.model
    text = [
        "# Метрики детектора: все схемы на одних логах",
        "",
        f"Детектор: профиль `{first_log.profile}`, политика {first_log.policy_version}, модель "
        f"`{model.id}`, порог принятия {model.accept_threshold}. Считается без LLM: "
        "`uv run python -m scripts.detector_metrics`. Как читать — [docs/metrics.md](../../metrics.md).",
        "",
        "## Одна работа детектора, разные цифры",
        "",
        "F1 по четырем схемам SemEval-2013, F2 (полнота весит вчетверо больше точности: пропуск ПДн "
        "дороже лишней маски) и символьное покрытие маски. В скобках — 95 % интервал, кластерный "
        "бутстрап по сессиям (1000 повторов).",
        "",
        "| Набор | Разметка | Спанов ПДн | strict | exact | partial | type | F2 type | Покрытие маски | Точность маски |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *head,
        "",
        "- **профиль** — только типы профиля детектора, которые набор размечает (права, свидетельство, "
        "военный билет и ОМС — с итерации 9: у детектора v1 это пропуски);",
        "- **части склеены** — соседние спаны одного типа сливаются («Иван» + «Петров»);",
        "- **все ПДн** — типы вне профиля детектора считаются пропусками, неразмеченные типы детектора — лишними.",
        "- **грубые классы** — типы обеих сторон сведены к имени, контакту, адресу, номеру и дате: "
        "номер прав, названный паспортом, — не ошибка. Ближе всего к вопросу «замаскировал ли».",
        "",
        "## Прежняя схема (итерации 1–9)",
        "",
        "`evaluation.metrics.score_detector`: пересечение с совпадающим типом, несколько сущностей "
        "детектора на один эталонный спан — одна находка; лишними считаются только сущности без "
        "пересечения с эталоном. Ближе всего к type, но мягче: дробление спана не штрафуется.",
        "",
        "| Набор | TP | FP | FN | Точность | Полнота | F1 |",
        "|---|---|---|---|---|---|---|",
        *old,
        "",
        "## По типам (схема type, разметка «профиль»)",
        "",
        "| Набор | Тип | Эталон | Детектор | Точность | Полнота | F1 |",
        "|---|---|---|---|---|---|---|",
        *types,
        "",
        "## pii-bench по доменам (разметка «профиль»)",
        "",
        "| Домен | Сессий | Спанов | strict F1 | type F1 | Покрытие маски |",
        "|---|---|---|---|---|---|",
        *domains,
        "",
        "## Что не входит в «профиль»",
        "",
        "ПДн эталона, которых детектор не ищет (в «все ПДн» — пропуски):",
        "",
        "| Набор | Типы |",
        "|---|---|",
        *outside,
        "",
        "Срабатывания детектора, которые набор не размечает (в «профиле» не проверяются, в «все ПДн» — лишние):",
        "",
        "| Набор | Типы |",
        "|---|---|",
        *unchecked,
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(text).rstrip("\n") + "\n", "utf-8", newline="\n")
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n"
    )
    print("\n".join(head))
    print(f"\n→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
