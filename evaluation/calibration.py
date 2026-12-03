"""Калибровка: можно ли верить уверенности агента.

Агент в каждом ответе пишет confidence от 0 до 1. Здесь проверяется, совпадает ли она с тем, как часто
он на самом деле прав:

- ECE — средний по ответам разрыв между уверенностью и точностью в 10 равных корзинах (0 — идеально);
- Brier — средний квадрат разницы уверенности и исхода (1 — верно, 0 — неверно), меньше — лучше;
- AUROC — насколько уверенность отличает верные ответы от неверных: 1 — всегда, 0,5 — как монетка.

ECE маленький и тогда, когда агент почти всегда прав и почти всегда пишет 0,95+: поэтому рядом
AUROC и точность по уровням уверенности. Порог LOW — ниже него интерфейс просит проверить ответ.
"""

from collections.abc import Iterable
from dataclasses import dataclass

LOW = 0.9  # подобран на dev v5 (runs/v5-dev): ниже 0,9 — 7 % ответов и около половины ошибок; тот же в фронте
LEVELS = ((0.7, "ниже 0,7"), (LOW, "0,7–0,9"), (0.97, "0,9–0,97"), (1.01, "0,97 и выше"))


@dataclass(frozen=True)
class Calibration:
    n: int
    accuracy: float
    mean_confidence: float
    ece: float
    brier: float
    auroc: float | None  # None, если нет верных или неверных ответов
    wrong: int
    wrong_confident: int  # неверных с уверенностью не ниже LOW
    low: int  # ответов ниже LOW
    low_wrong: int  # из них неверных


def calibrate(pairs: Iterable[tuple[float, bool]], bins: int = 10) -> Calibration:
    """pairs — (уверенность агента, верен ли ответ)."""
    xs = [(min(max(float(c), 0.0), 1.0), bool(y)) for c, y in pairs]
    n = len(xs)
    if not n:
        return Calibration(0, 0.0, 0.0, 0.0, 0.0, None, 0, 0, 0, 0)
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, y in xs:
        buckets[min(int(c * bins), bins - 1)].append((c, y))
    ece = sum(
        len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(y for _, y in b) / len(b))
        for b in buckets
        if b
    )
    right = [c for c, y in xs if y]
    wrong = [c for c, y in xs if not y]
    auroc = (
        sum((p > q) + 0.5 * (p == q) for p in right for q in wrong) / (len(right) * len(wrong))
        if right and wrong
        else None
    )
    low = [y for c, y in xs if c < LOW]
    return Calibration(
        n=n,
        accuracy=len(right) / n,
        mean_confidence=sum(c for c, _ in xs) / n,
        ece=ece,
        brier=sum((c - y) ** 2 for c, y in xs) / n,
        auroc=auroc,
        wrong=len(wrong),
        wrong_confident=sum(c >= LOW for c in wrong),
        low=len(low),
        low_wrong=sum(not y for y in low),
    )


def by_level(pairs: Iterable[tuple[float, bool]]) -> list[tuple[str, int, int]]:
    """Точность по уровням уверенности: (уровень, ответов, верных)."""
    counts = {label: [0, 0] for _, label in LEVELS}
    for c, y in pairs:
        c = min(max(float(c), 0.0), 1.0)  # как в calibrate: 95 вместо 0.95 не роняет отчет
        label = next(label for limit, label in LEVELS if c < limit)
        counts[label][0] += 1
        counts[label][1] += bool(y)
    return [(label, n, k) for label, (n, k) in counts.items()]
