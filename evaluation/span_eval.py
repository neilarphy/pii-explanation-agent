"""Метрики детектора по спанам в нескольких схемах — без вызовов LLM.

Одна цифра «F1 детектора» ничего не значит, пока не сказано, что считается совпадением и какая
разметка считается эталоном. Здесь все варианты считаются на одних и тех же логах.

Схемы совпадения — как в SemEval-2013 Task 9.1 и библиотеке nervaluate:

- strict: границы и тип совпали точно;
- exact: границы совпали точно, тип любой;
- partial: спаны пересеклись, тип любой; пересечение засчитывается за половину;
- type: спаны пересеклись и тип совпал (границы не важны).

Каждая пара эталон — предсказание получает один исход: COR (верно), INC (неверно), PAR (частично,
только в partial); эталон без пары — MIS, предсказание без пары — SPU. Пары один к одному: сначала
точные совпадения с типом, потом точные границы, потом пересечения с типом, потом любые
пересечения, внутри яруса — по длине пересечения. Детектор, разбивший «Анна Иванова» на два спана,
получает одну частичную пару и одно лишнее предсказание.

Отдельно — символьное покрытие маски: какая доля символов ПДн эталона закрыта хоть какой-то
сущностью детектора (тип не важен) и какая доля закрытых символов — не ПДн. Для маскирования важно
именно это: неверный тип не мешает замаскировать телефон.

Сведение разметок (`View`). Наборы размечены по-разному, и без сведения одна и та же работа детектора
выглядит то хорошей, то плохой:

- типы эталона переводятся в типы детектора (`evaluation.pii_bench.TYPE_MAP`; CVC и токены — SECRET,
  ОГРНИП — NATIONAL_ID, с профиля v6); типы без перевода (КПП, ОГРН — реквизиты организаций) в виде
  «профиль» не считаются, а в виде «все ПДн» считаются пропуском с меткой `<тип>*`;
- в виде «профиль» не считаются и предсказания типов, которых набор не размечает (дата рождения,
  банковский счет): их нечем проверить;
- категория — по политике проекта (`docs/pii-policy.md`): реквизиты организаций, страна, регион, URL —
  не ПДн и в эталон не входят;
- `merge` склеивает соседние спаны одного типа через пробел или запятую: redmadrobot размечает
  «Иван», «Петров», «Москва», «Тверская» отдельно, pii-bench — одним спаном, детектор — как придется;
- `coarse` сводит типы обеих сторон к грубым классам (`COARSE`: имя, контакт, адрес, номер, дата):
  номер прав, который детектор назвал паспортом, для маскирования не ошибка;
- из предсказаний убираются вложенные спаны того же типа («Анна» внутри «Анна Иванова»), как у
  детектора в `backend/detectors/scripts/pii_bench.py`.
"""

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from backend.schemas import DetectionLog, Session, type_family
from evaluation.pii_bench import GoldSpan

SCHEMES = ("strict", "exact", "partial", "type")
NOT_PII = ("none", "ambiguous")
_GAP = re.compile(r"[\s,.\-–/]{0,3}")


# Грубые классы: типы эталона (pii-bench и redmadrobot после перевода) и типы детектора
COARSE = {
    **dict.fromkeys(("NAME", "PERSON"), "ИМЯ"),
    **dict.fromkeys(("PHONE_NUMBER", "PHONE", "EMAIL", "IP_ADDRESS"), "КОНТАКТ"),
    "ADDRESS": "АДРЕС",
    **dict.fromkeys(
        (
            "PASSPORT_NUMBER",
            "PASSPORT",
            "INN",
            "SNILS",
            "NATIONAL_ID",
            "OGRNIP",
            "OMS",
            "DRIVER_LICENSE",
            "MILITARY_ID",
            "BIRTH_CERTIFICATE",
            "BANK_CARD_NUMBER",
            "PAYMENT_CARD",
            "BANK_ACCOUNT",
            "CVC",
            "TOKEN",
            "SECRET",
        ),
        "НОМЕР",
    ),
    "DATE_OF_BIRTH": "ДАТА",
}


class Span(NamedTuple):
    turn: int
    start: int
    end: int
    label: str


@dataclass
class Tally:
    cor: int = 0
    inc: int = 0
    par: int = 0
    mis: int = 0
    spu: int = 0

    def add(self, other: "Tally") -> None:
        self.cor += other.cor
        self.inc += other.inc
        self.par += other.par
        self.mis += other.mis
        self.spu += other.spu

    @property
    def possible(self) -> int:  # спанов в эталоне
        return self.cor + self.inc + self.par + self.mis

    @property
    def actual(self) -> int:  # спанов у детектора
        return self.cor + self.inc + self.par + self.spu

    def _hit(self, partial: bool) -> float:
        return self.cor + 0.5 * self.par if partial else self.cor

    def precision(self, partial: bool = False) -> float:
        return self._hit(partial) / self.actual if self.actual else 0.0

    def recall(self, partial: bool = False) -> float:
        return self._hit(partial) / self.possible if self.possible else 0.0

    def f(self, beta: float = 1.0, partial: bool = False) -> float:
        p, r = self.precision(partial), self.recall(partial)
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0


@dataclass
class Chars:
    """Символы без пробелов: tp — ПДн под маской, fn — ПДн без маски, fp — под маской, но не ПДн."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Chars") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0


def _overlap(a: Span, b: Span) -> int:
    if a.turn != b.turn:
        return 0
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def match(gold: list[Span], pred: list[Span]) -> tuple[list[tuple[Span, Span, int]], list, list]:
    """Пары один к одному с ярусом (0 — точно и тип, 1 — точно, 2 — пересечение и тип, 3 — пересечение)."""
    options = []
    for g in gold:
        for p in pred:
            size = _overlap(g, p)
            if not size:
                continue
            same_bounds = (g.start, g.end) == (p.start, p.end)
            same_label = g.label == p.label
            tier = (0 if same_label else 1) if same_bounds else (2 if same_label else 3)
            options.append((tier, -size, g.start, p.start, g, p))
    options.sort(key=lambda o: o[:4])
    used_g: set[Span] = set()
    used_p: set[Span] = set()
    pairs = []
    for tier, _, _, _, g, p in options:
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        pairs.append((g, p, tier))
    return pairs, [g for g in gold if g not in used_g], [p for p in pred if p not in used_p]


# исход пары по ярусу в каждой схеме
_OUTCOME = {
    "strict": ("cor", "inc", "inc", "inc"),
    "exact": ("cor", "cor", "inc", "inc"),
    "partial": ("cor", "cor", "par", "par"),
    "type": ("cor", "inc", "cor", "inc"),
}


def score(gold: list[Span], pred: list[Span]) -> tuple[dict[str, Tally], dict[str, Tally]]:
    """Счетчики по схемам и по типам эталона (схема type; лишние предсказания — по своему типу)."""
    pairs, missed, spurious = match(gold, pred)
    schemes = {s: Tally() for s in SCHEMES}
    by_label: dict[str, Tally] = defaultdict(Tally)
    for g, _, tier in pairs:
        for s in SCHEMES:
            outcome = _OUTCOME[s][tier]
            setattr(schemes[s], outcome, getattr(schemes[s], outcome) + 1)
        outcome = _OUTCOME["type"][tier]
        setattr(by_label[g.label], outcome, getattr(by_label[g.label], outcome) + 1)
    for s in SCHEMES:
        schemes[s].mis += len(missed)
        schemes[s].spu += len(spurious)
    for g in missed:
        by_label[g.label].mis += 1
    for p in spurious:
        by_label[p.label].spu += 1
    return schemes, dict(by_label)


def chars(gold: list[Span], pred: list[Span], texts: dict[int, str]) -> Chars:
    def cover(spans):
        return {
            (s.turn, i)
            for s in spans
            for i in range(s.start, s.end)
            if i < len(texts.get(s.turn, "")) and not texts[s.turn][i].isspace()
        }

    g, p = cover(gold), cover(pred)
    return Chars(tp=len(g & p), fp=len(p - g), fn=len(g - p))


@dataclass(frozen=True)
class View:
    name: str
    profile_only: bool  # только типы, которые есть и в профиле детектора, и в разметке набора
    merge: bool = False  # склеить соседние части одного типа
    coarse: bool = False  # грубые классы вместо типов


VIEWS = (
    View("профиль", profile_only=True),
    View("профиль, части склеены", profile_only=True, merge=True),
    View("все ПДн", profile_only=False),
    View("все ПДн, грубые классы, части склеены", profile_only=False, merge=True, coarse=True),
)


def annotated_types(gold_sets: Iterable[tuple[GoldSpan, ...]]) -> set[str]:
    """Типы детектора, которые набор размечает: только их предсказания можно проверить."""
    return {g.detector_type for gold in gold_sets for g in gold if g.detector_type}


def merge_adjacent(spans: list[Span], texts: dict[int, str]) -> list[Span]:
    """Склеить спаны одного типа, между которыми не больше трех символов из пробелов и , . - /."""
    out: list[Span] = []
    for s in sorted(spans, key=lambda s: (s.turn, s.label, s.start, s.end)):
        last = out[-1] if out else None
        if last and last.turn == s.turn and last.label == s.label and s.start <= last.end + 3:
            gap = texts.get(s.turn, "")[last.end : s.start] if s.start > last.end else ""
            if _GAP.fullmatch(gap):
                out[-1] = Span(s.turn, last.start, max(last.end, s.end), s.label)
                continue
        out.append(s)
    return out


def maximal(spans: list[Span]) -> list[Span]:
    """Убрать спаны, вложенные в другой спан того же типа."""
    unique = set(spans)
    return sorted(
        s
        for s in unique
        if not any(
            o != s
            and o.turn == s.turn
            and o.label == s.label
            and o.start <= s.start
            and s.end <= o.end
            for o in unique
        )
    )


def gold_spans(gold: tuple[GoldSpan, ...], view: View) -> list[Span]:
    out = []
    for g in gold:
        if g.category in NOT_PII:
            continue
        if g.detector_type is None and view.profile_only:
            continue
        label = COARSE.get(g.type, f"{g.type}*") if view.coarse else g.detector_type or f"{g.type}*"
        out.append(Span(g.turn, g.start, g.end, label))
    return out


def pred_spans(log: DetectionLog, view: View, annotated: set[str]) -> list[Span]:
    # INN и SNILS детектора v5 сравниваем с NATIONAL_ID эталона: эталоны их не различают
    spans = [Span(e.turn, e.start, e.end, type_family(e.type)) for e in log.entities]
    if view.profile_only:
        spans = [s for s in spans if s.label in annotated]
    if view.coarse:
        spans = [s._replace(label=COARSE.get(s.label, s.label)) for s in spans]
    return maximal(spans)


@dataclass
class Report:
    schemes: dict[str, Tally] = field(default_factory=lambda: {s: Tally() for s in SCHEMES})
    by_label: dict[str, Tally] = field(default_factory=lambda: defaultdict(Tally))
    chars: Chars = field(default_factory=Chars)
    # по сессиям, для бутстрапа: (схемы, символы)
    per_session: list[tuple[dict[str, Tally], Chars]] = field(default_factory=list)


def evaluate(
    records: Iterable[tuple[Session, DetectionLog, tuple[GoldSpan, ...]]],
    view: View,
    annotated: set[str],
) -> Report:
    report = Report()
    for session, log, gold in records:
        texts = {m.turn: m.text for m in session.messages}
        g = gold_spans(gold, view)
        p = pred_spans(log, view, annotated)
        if view.merge:
            g, p = merge_adjacent(g, texts), merge_adjacent(p, texts)
        schemes, by_label = score(g, p)
        c = chars(g, p, texts)
        for s in SCHEMES:
            report.schemes[s].add(schemes[s])
        for label, t in by_label.items():
            report.by_label[label].add(t)
        report.chars.add(c)
        report.per_session.append((schemes, c))
    return report


def total(sessions: list[tuple[dict[str, Tally], Chars]]) -> tuple[dict[str, Tally], Chars]:
    schemes = {s: Tally() for s in SCHEMES}
    c = Chars()
    for sc, ch in sessions:
        for s in SCHEMES:
            schemes[s].add(sc[s])
        c.add(ch)
    return schemes, c
