# SPDX-License-Identifier: Apache-2.0
"""Bootstrap confidence intervals over recordings, for pooled error rates."""
from __future__ import annotations

import random
from typing import Callable, Sequence


def bootstrap_ci(items: Sequence, statistic: Callable[[Sequence], float], n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of ``statistic`` over resamples of ``items`` (drawn with replacement)."""
    if len(items) < 2:
        value = statistic(items) if items else 0.0
        return value, value
    rng = random.Random(seed)
    values = sorted(statistic([items[rng.randrange(len(items))] for _ in items]) for _ in range(n))
    lo = values[int((1 - level) / 2 * n)]
    hi = values[min(n - 1, int((1 + level) / 2 * n))]
    return lo, hi


def paired_bootstrap(a: Sequence, b: Sequence, statistic: Callable[[Sequence], float], n: int = 2000, seed: int = 0) -> dict:
    """Difference statistic(a) - statistic(b) with a 95% interval, resampling the same recordings for both systems."""
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(len(a)) for _ in a]
        diffs.append(statistic([a[i] for i in idx]) - statistic([b[i] for i in idx]))
    diffs.sort()
    return {'difference': statistic(a) - statistic(b), 'ci95': [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]]}
