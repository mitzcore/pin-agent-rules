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


# ---------------------------------------------------------------------------
# Macro averages over groups (e.g. rule kinds), resampled by cluster
# ---------------------------------------------------------------------------
# A pooled pass rate lets whichever rule kind has the most probes set the headline.
# The macro average gives every group the same weight: the mean of per-group pass rates.


def _sums(rows) -> dict[str, dict[str, list[float]]]:
    """cluster -> group -> [sum, count]"""
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for cid, group, value in rows:
        cell = out[cid][group]
        cell[0] += value
        cell[1] += 1
    return out


def _macro(sums, keys, groups=None) -> dict[str, float]:
    tot: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for k in keys:
        for g, (s, n) in sums[k].items():
            if groups is None or g in groups:
                tot[g][0] += s
                tot[g][1] += n
    return {g: s / n for g, (s, n) in tot.items() if n}


def _avg(d: dict) -> float:
    return sum(d.values()) / len(d) if d else float("nan")


def macro_bootstrap(rows, iters: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float, int]:
    """Macro mean over groups with a cluster-bootstrap CI.

    rows: (cluster_id, group, value). Returns (mean, low, high, n_values).
    """
    rows = list(rows)
    sums = _sums(rows)
    keys = list(sums)
    if not keys:
        return (float("nan"), float("nan"), float("nan"), 0)
    point = _avg(_macro(sums, keys))
    if len(keys) < 2:
        return (point, float("nan"), float("nan"), len(rows))
    rng = random.Random(seed)
    draws = sorted(_avg(_macro(sums, [rng.choice(keys) for _ in keys])) for _ in range(iters))
    return (point, draws[int(alpha / 2 * iters)], draws[int((1 - alpha / 2) * iters) - 1], len(rows))


def paired_macro_diff(a, b, iters: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    """Macro(a) - macro(b) over clusters and groups present in both.

    Returns (diff, low, high, p): a percentile CI and a two-sided p-value from the
    bootstrap distribution shifted to the null (Hall & Wilson 1991).
    """
    sa, sb = _sums(a), _sums(b)
    keys = sorted(set(sa) & set(sb))
    if not keys:
        return (float("nan"),) * 4
    groups = {g for k in keys for g in sa[k]} & {g for k in keys for g in sb[k]}

    def diff(ks):
        ma, mb = _macro(sa, ks, groups), _macro(sb, ks, groups)
        common = set(ma) & set(mb)
        return _avg({g: ma[g] for g in common}) - _avg({g: mb[g] for g in common})

    point = diff(keys)
    if len(keys) < 2:
        return (point, float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    draws = sorted(diff([rng.choice(keys) for _ in keys]) for _ in range(iters))
    extreme = sum(1 for d in draws if abs(d - point) >= abs(point) - 1e-12)
    p = (1 + extreme) / (iters + 1)
    return (point, draws[int(0.025 * iters)], draws[int(0.975 * iters) - 1], p)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control, any dependence)."""
    items = sorted(((p, k) for k, p in pvals.items() if p == p))
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    for k, p in pvals.items():
        out.setdefault(k, float("nan"))
    return out
