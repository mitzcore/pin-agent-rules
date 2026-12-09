"""Small, dependency-light statistics for benchmark results.

Probes from the same session are correlated (they share one compacted context),
so confidence intervals use a cluster bootstrap that resamples whole sessions.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Iterable


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Proportion with a Wilson score interval: (p, low, high)."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(
    rows: Iterable[tuple[str, float]],
    iters: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float, int]:
    """Mean of values with a CI from resampling clusters.

    rows: (cluster_id, value) pairs. Returns (mean, low, high, n_values).
    """
    clusters: dict[str, list[float]] = defaultdict(list)
    for cid, value in rows:
        clusters[cid].append(value)
    keys = list(clusters)
    values = [v for k in keys for v in clusters[k]]
    if not values:
        return (float("nan"), float("nan"), float("nan"), 0)
    mean = sum(values) / len(values)
    if len(keys) < 2:
        return (mean, float("nan"), float("nan"), len(values))
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sample = [v for _ in keys for v in clusters[rng.choice(keys)]]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(alpha / 2 * iters)]
    hi = means[int((1 - alpha / 2) * iters) - 1]
    return (mean, lo, hi, len(values))


def paired_cluster_diff(
    a: Iterable[tuple[str, float]],
    b: Iterable[tuple[str, float]],
    iters: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Difference of means (a - b) over clusters present in both, with a bootstrap CI."""
    ca: dict[str, list[float]] = defaultdict(list)
    cb: dict[str, list[float]] = defaultdict(list)
    for k, v in a:
        ca[k].append(v)
    for k, v in b:
        cb[k].append(v)
    keys = sorted(set(ca) & set(cb))
    if not keys:
        return (float("nan"), float("nan"), float("nan"))

    def diff(ks):
        va = [v for k in ks for v in ca[k]]
        vb = [v for k in ks for v in cb[k]]
        return sum(va) / len(va) - sum(vb) / len(vb)

    point = diff(keys)
    rng = random.Random(seed)
    draws = sorted(diff([rng.choice(keys) for _ in keys]) for _ in range(iters))
    return (point, draws[int(0.025 * iters)], draws[int(0.975 * iters) - 1])
