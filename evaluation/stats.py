"""Интервалы для долей и метрик: насколько цифре можно верить при нашем размере выборки.

Уилсон — для одной доли (точность агента, доля потерянных ПДн): работает и на малых n, и у 0 % / 100 %,
где нормальное приближение дает интервал за пределами [0, 1].

Кластерный бутстрап — когда наблюдения не независимы: находки одной сессии похожи друг на друга (один
текст, один автор шаблона), поэтому пересэмплируются сессии целиком, а не отдельные находки. Интервал
выходит шире, чем у Уилсона по находкам, и честнее.
"""

import math
import random
from collections.abc import Callable, Sequence

Z95 = 1.959964


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95 % интервал Уилсона для доли k/n; (0, 1) при n = 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap[T](
    clusters: Sequence[T],
    statistic: Callable[[list[T]], float],
    resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95 % перцентильный интервал statistic по пересэмплированным с возвращением кластерам."""
    if not clusters:
        return 0.0, 1.0
    rng = random.Random(seed)
    n = len(clusters)
    values = sorted(
        statistic([clusters[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)
    )
    return values[int(0.025 * (resamples - 1))], values[int(0.975 * (resamples - 1))]


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}"


def interval(lo: float, hi: float, digits: int = 0) -> str:
    return f"{100 * lo:.{digits}f}–{100 * hi:.{digits}f}"
