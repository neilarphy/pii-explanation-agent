"""Две версии детектора на одних наборах: F1 и ошибки по адресатам «до / после» — без LLM.

    uv run python -m scripts.detector_compare --old runs/detector-v5 --new runs/detector-v6 \\
        --out docs/reports/metrics/detector-v5-v6-compare.md

Логи — <папка>/<набор>.jsonl (scripts/run_detector.py, в git их нет). Набор без лога в одной из папок
пропускается. Как считаются F1 и ошибки по адресатам — в шапке отчета. Эталон обеих версий — из нового
лога: так обе считаются по одной разметке.
"""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from backend.agent.cases import build_cases
from backend.agent.recommend import _source
from backend.schemas import DetectionLog, Session
from evaluation.metrics import _overlap, expected
from evaluation.pii_bench import GoldSpan
from evaluation.span_eval import NOT_PII, VIEWS, Report, annotated_types, evaluate
from evaluation.stats import cluster_bootstrap
from scripts.evaluate import load_records

DATASETS = {  # название → файл лога в папке
    "свои сценарии": "scenarios-v1.jsonl",
    "hidden-v1": "hidden-v1.jsonl",
    "ambiguous-v1": "ambiguous-v1.jsonl",
    "test-v1": "test-v1.jsonl",
    "pii-bench, domain": "pii-bench.jsonl",
    "pii-bench, entity": "pii-bench-entity.jsonl",
    "redmadrobot": "redmadrobot.jsonl",
}
SHOWN_VIEWS = ("профиль", "все ПДн")

CODE_ONLY = "никто (нашел только код)"  # находка scan: детектор фрагмент не видел
NOBODY = "никто (нет находки)"  # эталонная ПДн, которую не нашли ни детектор, ни код
UNKNOWN = "неизвестно"  # принятая сущность без кандидатов в логе

Record = tuple[Session, DetectionLog, tuple[GoldSpan, ...]]


@dataclass
class Errors:
    """Ошибки детектора по адресатам на одном наборе."""

    accepted: int = 0  # находок entity
    correct: int = 0  # из них ПДн по эталону
    uncertain: int = 0  # из них спорные (эталон ambiguous)
    false_positive: int = 0  # находок с ложным срабатыванием
    missed: int = 0  # пропусков (находки и эталонные спаны без находки)
    by_accepted: Counter = field(default_factory=Counter)  # адресат → принятых им находок
    by_fp: Counter = field(default_factory=Counter)
    by_missed: Counter = field(default_factory=Counter)


def addressee_errors(records: list[Record]) -> Errors:
    """Находку, которую приняли и модель, и правило, получают оба адресата; итог — по находкам."""
    out = Errors()
    for session, log, gold in records:
        cases = build_cases(log, session)
        for case in cases:
            verdict, _ = expected(case, gold)
            if case.kind == "entity":
                who = {_source(c, log) for c in case.candidates if c.decision == "accepted"}
                who = who or {UNKNOWN}
                out.accepted += 1
                out.correct += verdict == "true_pii"
                out.uncertain += verdict == "uncertain"
                out.by_accepted.update(who)
                if verdict == "false_positive":
                    out.false_positive += 1
                    out.by_fp.update(who)
            elif verdict == "missed_pii":
                out.missed += 1
                out.by_missed.update({_source(c, log) for c in case.candidates} or {CODE_ONLY})
        for g in gold:
            if g.category in NOT_PII:
                continue
            if not any(_overlap(c.turn, c.start, c.end, g) for c in cases):
                out.missed += 1
                out.by_missed[NOBODY] += 1
    return out


@dataclass
class Row:
    """Адресат: было и стало."""

    who: str
    accepted: tuple[int, int]
    fp: tuple[int, int]
    missed: tuple[int, int]


def addressee_rows(old: Errors, new: Errors) -> list[Row]:
    """Все адресаты обеих версий; сначала с большим числом ошибок у старой версии."""
    names = set(old.by_accepted) | set(new.by_accepted) | set(old.by_missed) | set(new.by_missed)
    rows = [
        Row(
            who,
            (old.by_accepted[who], new.by_accepted[who]),
            (old.by_fp[who], new.by_fp[who]),
            (old.by_missed[who], new.by_missed[who]),
        )
        for who in names
    ]
    return sorted(rows, key=lambda r: (-(r.fp[0] + r.missed[0]), -(r.fp[1] + r.missed[1]), r.who))


def addressees(records: list[Record]) -> set[str]:
    """Модель и правила профиля, которые есть в логах версии."""
    return {name for _, log, _ in records for name in (log.model.id, *(r.id for r in log.rules))}


def worse(rows: list[Row], known: set[str], old: Errors, new: Errors) -> list[str]:
    """Адресаты, у которых выросло число ложных срабатываний или пропусков, и итог набора рядом.

    known — адресаты старой версии: адресат не из них помечается как новый."""
    totals = {
        "ложных": (old.false_positive, new.false_positive),
        "пропусков": (old.missed, new.missed),
    }
    out = []
    for r in rows:
        grew = [label for label, (a, b) in (("ложных", r.fp), ("пропусков", r.missed)) if b > a]
        if not grew:
            continue
        own = {"ложных": r.fp, "пропусков": r.missed}
        fresh = r.who not in known | {CODE_ONLY, NOBODY, UNKNOWN}
        out.append(
            f"`{r.who}`{' (новое)' if fresh else ''}: "
            + ", ".join(f"{label} {own[label][0]} → {own[label][1]}" for label in grew)
            + " (всего по набору "
            + ", ".join(f"{label} {totals[label][0]} → {totals[label][1]}" for label in grew)
            + ")"
        )
    return out


def _texts(session: Session) -> list[tuple[int, str]]:
    return [(m.turn, m.text) for m in session.messages]


def pair(old_path: Path, new_path: Path) -> tuple[list[Record], list[Record], list[str]]:
    """Общие сессии обоих логов в порядке нового; эталон — из нового. Плюс замечания о расхождениях."""
    old = {s.id: (s, log, gold) for _, s, log, gold in load_records(old_path)}
    new = [(s, log, gold) for _, s, log, gold in load_records(new_path)]
    common = [r for r in new if r[0].id in old]
    notes = []
    if len(common) < len(new) or len(common) < len(old):
        notes.append(
            f"сессий в старом логе {len(old)}, в новом {len(new)}; сравниваются {len(common)} общих"
        )
    texts = sum(_texts(old[s.id][0]) != _texts(s) for s, _, _ in common)
    if texts:
        notes.append(
            f"текст реплик в логах различается (сессий: {texts}) — сравнение по ним неточно"
        )
    relabeled = sum(set(old[s.id][2]) != set(gold) for s, _, gold in common)
    if relabeled:
        notes.append(f"эталон в старом логе другой (сессий: {relabeled}) — взят из нового")
    return [(old[s.id][0], old[s.id][1], gold) for s, _, gold in common], common, notes


def _f1(cor: int, possible: int, actual: int) -> float:
    return 2 * cor / (possible + actual) if possible + actual else 0.0


def delta_interval(old: Report, new: Report) -> tuple[float, float]:
    """95 % интервал разницы type F1 (стало − было): сессии пересэмплируются парами."""
    rows = [
        (o["type"].cor, o["type"].possible, o["type"].actual, n["type"].cor, n["type"].actual)
        for (o, _), (n, _) in zip(old.per_session, new.per_session, strict=True)
    ]

    def delta(sample):
        cor_o, possible, actual_o, cor_n, actual_n = (sum(col) for col in zip(*sample, strict=True))
        return _f1(cor_n, possible, actual_n) - _f1(cor_o, possible, actual_o)

    return cluster_bootstrap(rows, delta)


def f(x: float) -> str:
    return f"{x:.2f}"


def signed(x: float) -> str:
    return f"{x:+.2f}" if round(x, 2) else "0.00"


def change(a: int, b: int) -> str:
    return f"{b - a:+d}" if b != a else "0"


def f1_rows(name: str, old: list[Record], new: list[Record]) -> tuple[list[str], list[str]]:
    """Строки таблицы F1 и снижения type F1 (с интервалом)."""
    annotated = annotated_types(gold for _, _, gold in new)
    lines, drops = [], []
    for view in (v for v in VIEWS if v.name in SHOWN_VIEWS):
        a, b = evaluate(old, view, annotated), evaluate(new, view, annotated)
        if not b.schemes["type"].possible:
            continue  # в эталоне только спорные спаны (ambiguous-v1): F1 не определен
        lo, hi = delta_interval(a, b)
        d = b.schemes["type"].f() - a.schemes["type"].f()
        if round(d, 2) < 0:
            drops.append(f"{name}, «{view.name}»: type F1 {signed(d)} ({signed(lo)}…{signed(hi)})")
        lines.append(
            f"| {name} | {view.name} | {b.schemes['type'].possible} "
            f"| {f(a.schemes['type'].f())} | {f(b.schemes['type'].f())} "
            f"| **{signed(d)}** ({signed(lo)}…{signed(hi)}) "
            f"| {f(a.schemes['strict'].f())} → {f(b.schemes['strict'].f())} "
            f"| {f(a.chars.recall)} → {f(b.chars.recall)} |"
        )
    return lines, drops


def errors_section(name: str, old: Errors, new: Errors, rows: list[Row]) -> list[str]:
    def share(e: Errors) -> str:
        return f"{e.correct}/{e.accepted}" + (
            f" ({100 * e.correct / e.accepted:.0f} %)" if e.accepted else ""
        )

    lines = [
        f"### {name}",
        "",
        f"Принято находок: {old.accepted} → {new.accepted}, из них ПДн по эталону: "
        f"{share(old)} → {share(new)}; спорных: {old.uncertain} → {new.uncertain}. "
        f"Ложных срабатываний: {old.false_positive} → {new.false_positive} "
        f"({change(old.false_positive, new.false_positive)}), пропусков: {old.missed} → {new.missed} "
        f"({change(old.missed, new.missed)}).",
        "",
        "| Адресат | Принял | Ложные: было | стало | Δ | Пропуски: было | стало | Δ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.who}` | {r.accepted[0]} → {r.accepted[1]} "
            f"| {r.fp[0]} | {r.fp[1]} | {change(*r.fp)} "
            f"| {r.missed[0]} | {r.missed[1]} | {change(*r.missed)} |"
        )
    return [*lines, ""]


def profile(log: DetectionLog) -> str:
    return f"`{log.profile}` (модель `{log.model.id}`, порог {log.model.accept_threshold})"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", type=Path, required=True, help="папка с логами старой версии")
    parser.add_argument("--new", type=Path, required=True, help="папка с логами новой версии")
    parser.add_argument("--out", type=Path, required=True, help="файл отчета (.md)")
    args = parser.parse_args()

    f1_lines, sections, worse_lines, drops, skipped, notes = [], [], [], [], [], []
    first: tuple[DetectionLog, DetectionLog] | None = None
    for name, file in DATASETS.items():
        old_path, new_path = args.old / file, args.new / file
        missing = [p.as_posix() for p in (old_path, new_path) if not p.exists()]
        if missing:
            skipped.append(f"- {name}: нет {', '.join(missing)} — набор пропущен")
            continue
        old, new, pair_notes = pair(old_path, new_path)
        if not new:
            skipped.append(f"- {name}: общих сессий нет — набор пропущен")
            continue
        first = first or (old[0][1], new[0][1])
        notes += [f"- {name}: {n}" for n in pair_notes]

        lines, dropped = f1_rows(name, old, new)
        f1_lines += lines
        drops += dropped
        if not lines:
            notes.append(
                f"- {name}: в эталоне нет ПДн, F1 не считается — только ошибки по адресатам"
            )

        e_old, e_new = addressee_errors(old), addressee_errors(new)
        rows = addressee_rows(e_old, e_new)
        sections += errors_section(name, e_old, e_new, rows)
        worse_lines += [f"- {name}: {w}" for w in worse(rows, addressees(old), e_old, e_new)]
        print(f"{name}: {len(new)} сессий")

    if first is None:
        print(f"нет ни одного набора с логами в обеих папках: {args.old}, {args.new}")
        return 1

    text = [
        "# Детектор до и после: F1 и ошибки по адресатам",
        "",
        f"- было: {profile(first[0])}, логи `{args.old.as_posix()}`;",
        f"- стало: {profile(first[1])}, логи `{args.new.as_posix()}`.",
        "",
        "Считается без LLM: `uv run python -m scripts.detector_compare --old "
        f"{args.old.as_posix()} --new {args.new.as_posix()} --out {args.out.as_posix()}`. "
        "Эталон обеих версий — из нового лога.",
        "",
        "## Что стало хуже",
        "",
        "Адресаты, у которых выросло число ложных срабатываний или пропусков; в скобках — итог "
        "набора. «Новое» — такого rule_id нет в старой версии (в т. ч. новая версия правила). "
        "Находка двух адресатов считается у обоих: рост у правила может не менять итог набора.",
        "",
        *(worse_lines or ["- нет"]),
        "",
        "Снижение type F1 (в скобках — 95 % интервал разницы; если он захватывает ноль, снижение "
        "может быть случайным):",
        "",
        *([f"- {d}" for d in drops] or ["- нет"]),
        "",
        "## F1 детектора",
        "",
        "Схема type — спаны пересеклись и тип совпал, strict — границы и тип совпали точно; покрытие "
        "маски — доля символов ПДн под маской. Разметка «профиль» — только типы профиля, которые набор "
        "размечает; «все ПДн» — типы вне профиля считаются пропусками. В скобках — 95 % интервал "
        "разницы, парный кластерный бутстрап по сессиям (1000 повторов). Δ и интервал — до "
        "округления, в единицах F1. Подробно — "
        "[docs/metrics.md](../../metrics.md).",
        "",
        "| Набор | Разметка | Спанов ПДн | type F1 было | стало | Δ | strict F1 | Покрытие маски |",
        "|---|---|---|---|---|---|---|---|",
        *f1_lines,
        "",
        "## Ошибки по адресатам",
        "",
        "Каждая находка агента (`build_cases`) сверяется с автоэталоном (`evaluation.metrics.expected`). "
        "Ложное срабатывание записывается тому, кто фрагмент принял, пропуск — тому, кто кандидата "
        "отклонил: модели (ее id) или правилу (`rule_id`). Это те же адресаты, которым агент пишет "
        "правки (`backend/agent/recommend.py`). Находка, которую приняли и модель, и правило, "
        "считается у обоих; итоги над таблицами — по находкам (пропуски «нет находки» — по эталонным "
        "спанам). «Никто» — пропуски, которых детектор "
        "не видел: их нашел только код агента (контрольные суммы и форматы) или не нашел никто — "
        "эталонные ПДн без находки. Спорные находки (эталон ambiguous) не считаются ни ошибкой, ни "
        "верной находкой.",
        "",
        *sections,
    ]
    if skipped or notes:
        text += ["## Замечания", "", *skipped, *notes, ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(text).rstrip("\n") + "\n", "utf-8", newline="\n")
    print("\n".join(f1_lines))
    print(f"\n→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
