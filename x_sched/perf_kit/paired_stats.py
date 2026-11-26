"""Subject/cluster-level paired bootstrap CI & sign-flip permutation testing.

Avoids three ubiquitous evaluation bugs across empirical ML/sensing papers:
1. Bootstrapping correlated windows instead of independent subjects/clusters;
2. Silently dropping NaN or unmatched IDs between baseline and candidate;
3. Unseeded random resamples that shift CIs between re-runs.

Works with pure Python stdlib and automatically uses a fast vectorized NumPy
path when NumPy is installed.
"""
from __future__ import annotations

import itertools
import math
import random
import statistics
from typing import Any, Callable, Mapping, Sequence


def _validate_finite(values: Sequence[float], label: str) -> list[float]:
    out = [float(v) for v in values]
    for i, v in enumerate(out):
        if not math.isfinite(v):
            raise ValueError(f"{label}[{i}] is not finite: {v!r}")
    return out


def align_paired_records(
    baseline_map: Mapping[str, float],
    candidate_map: Mapping[str, float],
    *,
    allow_missing: bool = False,
    drop_nan: bool = False,
) -> tuple[list[str], list[float], list[float]]:
    """Align two `{id: value}` dicts deterministically, guarding against silent drops."""
    b_keys = set(baseline_map)
    c_keys = set(candidate_map)
    if not allow_missing and b_keys != c_keys:
        only_b = sorted(b_keys - c_keys)[:5]
        only_c = sorted(c_keys - b_keys)[:5]
        raise ValueError(
            f"Unmatched paired IDs (only_baseline={len(b_keys - c_keys)} {only_b}, "
            f"only_candidate={len(c_keys - b_keys)} {only_c})"
        )
    shared = sorted(b_keys & c_keys)
    keys: list[str] = []
    b_vals: list[float] = []
    c_vals: list[float] = []
    for k in shared:
        bv = float(baseline_map[k])
        cv = float(candidate_map[k])
        if not (math.isfinite(bv) and math.isfinite(cv)):
            if drop_nan:
                continue
            raise ValueError(f"Non-finite value for key={k!r}: baseline={bv!r}, candidate={cv!r}")
        keys.append(k)
        b_vals.append(bv)
        c_vals.append(cv)
    if not keys:
        raise ValueError("No valid paired records after alignment")
    return keys, b_vals, c_vals


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _group_by_cluster(
    b: Sequence[float],
    c: Sequence[float],
    clusters: Sequence[Any] | None,
) -> tuple[list[list[int]], int]:
    n = len(b)
    if clusters is None:
        return [[i] for i in range(n)], n
    if len(clusters) != n:
        raise ValueError(f"clusters length ({len(clusters)}) != sample length ({n})")
    groups: dict[Any, list[int]] = {}
    for idx, cid in enumerate(clusters):
        groups.setdefault(cid, []).append(idx)
    ordered = [groups[cid] for cid in sorted(groups, key=lambda x: str(x))]
    return ordered, len(ordered)


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    clusters: Sequence[Any] | None = None,
    stat: str | Callable[[Sequence[float], Sequence[float]], float] = "mean",
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute paired (optionally cluster/subject-level) bootstrap CI and two-sided p-value.

    `delta = candidate - baseline` when `stat` is `'mean'` or `'median'`.
    When `stat` is a callable `fn(base_sample, cand_sample) -> float`, `delta` is `fn(baseline, candidate)`.
    """
    b = _validate_finite(baseline, "baseline")
    c = _validate_finite(candidate, "candidate")
    if len(b) != len(c) or not b:
        raise ValueError(f"baseline ({len(b)}) and candidate ({len(c)}) must be non-empty and equal length")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    nb = max(100, int(n_boot))

    groups, n_clusters = _group_by_cluster(b, c, clusters)
    diffs = [ci - bi for bi, ci in zip(b, c)]

    wins = 0.0
    for idxs in groups:
        cdiff = sum(diffs[i] for i in idxs) / len(idxs)
        if cdiff == 0.0:
            wins += 0.5
        elif (cdiff > 0.0 and higher_is_better) or (cdiff < 0.0 and not higher_is_better):
            wins += 1.0
    win_rate = wins / n_clusters

    if callable(stat):
        base_pt = statistics.fmean(b)
        cand_pt = statistics.fmean(c)
        delta_pt = float(stat(b, c))
        rng = random.Random(seed)
        boots: list[float] = []
        for _ in range(nb):
            sb: list[float] = []
            sc: list[float] = []
            for _g in range(n_clusters):
                for idx in groups[rng.randrange(n_clusters)]:
                    sb.append(b[idx])
                    sc.append(c[idx])
            boots.append(float(stat(sb, sc)))
        boots.sort()
        ci_low = _quantile_sorted(boots, alpha / 2.0)
        ci_high = _quantile_sorted(boots, 1.0 - alpha / 2.0)
        n_le = sum(1 for v in boots if v <= 0.0)
        n_ge = sum(1 for v in boots if v >= 0.0)
    else:
        mode = str(stat).strip().lower()
        if mode not in ("mean", "median"):
            raise ValueError(f"Unsupported stat={stat!r}; expected 'mean', 'median', or callable")

        if mode == "mean":
            base_pt = statistics.fmean(b)
            cand_pt = statistics.fmean(c)
            delta_pt = cand_pt - base_pt
        else:
            base_pt = statistics.median(b)
            cand_pt = statistics.median(c)
            delta_pt = statistics.median(diffs)

        used_numpy = False
        if mode == "mean" or (mode == "median" and clusters is None):
            try:
                import numpy as np  # type: ignore

                rng_np = np.random.default_rng(int(seed))
                if mode == "mean":
                    g_sums = np.array([sum(diffs[i] for i in g) for g in groups], dtype=np.float64)
                    g_lens = np.array([len(g) for g in groups], dtype=np.float64)
                    chunk_sz = max(1, min(nb, 2000000 // max(1, n_clusters)))
                    chunks = []
                    rem = nb
                    while rem > 0:
                        k = min(rem, chunk_sz)
                        pick = rng_np.integers(0, n_clusters, size=(k, n_clusters))
                        num = g_sums[pick].sum(axis=1)
                        den = g_lens[pick].sum(axis=1)
                        chunks.append(num / den)
                        rem -= k
                    b_arr = np.concatenate(chunks)
                else:
                    d_arr = np.array(diffs, dtype=np.float64)
                    chunk_sz = max(1, min(nb, 2000000 // max(1, len(d_arr))))
                    chunks = []
                    rem = nb
                    while rem > 0:
                        k = min(rem, chunk_sz)
                        pick = rng_np.integers(0, len(d_arr), size=(k, len(d_arr)))
                        chunks.append(np.median(d_arr[pick], axis=1))
                        rem -= k
                    b_arr = np.concatenate(chunks)
                ci_low = float(np.quantile(b_arr, alpha / 2.0))
                ci_high = float(np.quantile(b_arr, 1.0 - alpha / 2.0))
                n_le = int(np.sum(b_arr <= 0.0))
                n_ge = int(np.sum(b_arr >= 0.0))
                used_numpy = True
            except ImportError:
                used_numpy = False

        if not used_numpy:
            rng = random.Random(seed)
            boots = []
            if mode == "mean":
                g_sums_l = [sum(diffs[i] for i in g) for g in groups]
                g_lens_l = [len(g) for g in groups]
                for _ in range(nb):
                    s = 0.0
                    cnt = 0
                    for _g in range(n_clusters):
                        j = rng.randrange(n_clusters)
                        s += g_sums_l[j]
                        cnt += g_lens_l[j]
                    boots.append(s / cnt)
            else:
                for _ in range(nb):
                    sample = []
                    for _g in range(n_clusters):
                        for idx in groups[rng.randrange(n_clusters)]:
                            sample.append(diffs[idx])
                    boots.append(statistics.median(sample))
            boots.sort()
            ci_low = _quantile_sorted(boots, alpha / 2.0)
            ci_high = _quantile_sorted(boots, 1.0 - alpha / 2.0)
            n_le = sum(1 for v in boots if v <= 0.0)
            n_ge = sum(1 for v in boots if v >= 0.0)

    p_two = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (nb + 1))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)
    if not significant:
        direction = "tie"
    elif (delta_pt > 0.0 and higher_is_better) or (delta_pt < 0.0 and not higher_is_better):
        direction = "better"
    else:
        direction = "worse"

    return {
        "n": len(b),
        "n_clusters": n_clusters,
        "baseline": round(base_pt, 8),
        "candidate": round(cand_pt, 8),
        "delta": round(delta_pt, 8),
        "ci_low": round(ci_low, 8),
        "ci_high": round(ci_high, 8),
        "alpha": float(alpha),
        "p_two_sided": round(p_two, 8),
        "win_rate": round(win_rate, 6),
        "significant": significant,
        "direction": direction,
        "higher_is_better": bool(higher_is_better),
        "n_boot": nb,
    }


def paired_sign_flip_pvalue(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    clusters: Sequence[Any] | None = None,
    n_perm: int = 10000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip permutation p-value (exact when <= 12 clusters, Monte-Carlo otherwise)."""
    b = _validate_finite(baseline, "baseline")
    c = _validate_finite(candidate, "candidate")
    if len(b) != len(c) or not b:
        raise ValueError("baseline and candidate must be non-empty and equal length")
    groups, n_clusters = _group_by_cluster(b, c, clusters)
    c_diffs = [sum(c[i] - b[i] for i in g) / len(g) for g in groups]
    obs = abs(sum(c_diffs))
    if obs == 0.0:
        return 1.0
    eps = 1e-12 * max(1.0, obs)

    if n_clusters <= 12:
        total = 1 << n_clusters
        ge = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n_clusters):
            val = abs(sum(s * d for s, d in zip(signs, c_diffs)))
            if val >= obs - eps:
                ge += 1
        return ge / total

    rng = random.Random(seed)
    np_count = max(100, int(n_perm))
    ge = 0
    for _ in range(np_count):
        acc = 0.0
        for d in c_diffs:
            acc += d if rng.getrandbits(1) else -d
        if abs(acc) >= obs - eps:
            ge += 1
    return (ge + 1) / (np_count + 1)


def format_paired_summary(report: Mapping[str, Any], *, metric_name: str = "metric", digits: int = 4) -> str:
    """Format a `paired_bootstrap_ci` report into a concise publication-ready one-liner."""
    pct = int(round((1.0 - float(report.get("alpha", 0.05))) * 100))
    f = f".{int(digits)}f"
    cluster_note = (
        f", n={report['n']} ({report['n_clusters']} clusters)"
        if report.get("n_clusters") != report.get("n")
        else f", n={report['n']}"
    )
    return (
        f"{metric_name}: base={report['baseline']:{f}} -> cand={report['candidate']:{f}}, "
        f"delta={report['delta']:+{f}} [{pct}% CI {report['ci_low']:+{f}}, {report['ci_high']:+{f}}], "
        f"p={report['p_two_sided']:{f}}, {report['direction']}{cluster_note}"
    )
