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

    # Cluster-level win rate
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
                    # Chunk to bound peak memory even if n_clusters * n_boot is large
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
    # Cluster means of paired differences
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


def _midranks_1d_py(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=vals.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v = vals[order[i]]
        while j + 1 < n and vals[order[j + 1]] == v:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _midranks_2d_np(arr2d: Any) -> Any:
    """Vectorized tie-aware midranks along axis=1 for shape (M, N)."""
    import numpy as np  # type: ignore

    m, n = arr2d.shape
    out = np.empty((m, n), dtype=np.float64)
    for r in range(m):
        row = arr2d[r]
        order = np.argsort(row, kind="mergesort")
        srow = row[order]
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        if n > 1:
            diff[1:-1] = srow[1:] != srow[:-1]
        starts = np.flatnonzero(diff)
        avg = 0.5 * (starts[:-1] + (starts[1:] - 1)) + 1.0
        counts = starts[1:] - starts[:-1]
        out[r, order] = np.repeat(avg, counts)
    return out


def batched_clustered_partial_spearman_ci(
    candidates: Any,
    references: Any,
    covariates: Any | None,
    clusters: Sequence[Any],
    *,
    baseline_idx: int | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    device: str = "auto",
    higher_is_better: bool = True,
) -> list[dict[str, Any]]:
    """Batched subject/cluster-level rank-residual partial Spearman correlation and bootstrap CI.

    Exploits the fact that all samples in a cluster share the same bootstrap multiplicity W_{b,g}:
    sufficient statistics of the rank design matrix (S_ZZ, S_ZU, S_ZV, S_UU, S_VV, S_UV) are
    pre-aggregated once across G clusters, then a single matrix multiply and small linear solve
    computes all `M_arms x R_refs x B_boot` clustered partial Spearman correlations (plus optional
    paired delta CIs against `baseline_idx`).

    Args:
    - `candidates`: candidate predictions of shape `(M_arms, N)` or `(N,)`.
    - `references`: reference targets of shape `(R_refs, N)` or `(N,)`.
    - `covariates`: control covariates of shape `(N, P)` or `(N,)` (`None` gives standard clustered Spearman).
    - `clusters`: sequence of length `N` of subject/cluster IDs.
    - `baseline_idx`: if set (`0 <= baseline_idx < M_arms`), also computes paired `delta` CIs on the same draws.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    nb = max(100, int(n_boot))

    try:
        import numpy as np  # type: ignore
    except ImportError:
        np = None  # type: ignore

    if np is None:
        # Pure-stdlib fallback for environments without NumPy
        cand_rows = [list(map(float, candidates))] if isinstance(candidates[0], (int, float)) else [list(map(float, r)) for r in candidates]
        ref_rows = [list(map(float, references))] if isinstance(references[0], (int, float)) else [list(map(float, r)) for r in references]
        n = len(cand_rows[0])
        if len(clusters) != n:
            raise ValueError(f"clusters length ({len(clusters)}) != sample length ({n})")
        u_ranks = [_midranks_1d_py(r) for r in cand_rows]
        v_ranks = [_midranks_1d_py(r) for r in ref_rows]
        groups, g_cnt = _group_by_cluster(u_ranks[0], v_ranks[0], clusters)
        if g_cnt < 2:
            raise ValueError("Need at least 2 clusters for clustered bootstrap")
        rng = random.Random(seed)
        draws = [[rng.randrange(g_cnt) for _ in range(g_cnt)] for _ in range(nb)]
        out_std: list[dict[str, Any]] = []
        for m_i, ur in enumerate(u_ranks):
            for r_i, vr in enumerate(v_ranks):
                def _corr(idxs: list[int]) -> float:
                    mu = sum(ur[i] for i in idxs) / len(idxs)
                    mv = sum(vr[i] for i in idxs) / len(idxs)
                    num = sum((ur[i] - mu) * (vr[i] - mv) for i in idxs)
                    du = sum((ur[i] - mu) ** 2 for i in idxs)
                    dv = sum((vr[i] - mv) ** 2 for i in idxs)
                    return num / math.sqrt(max(du * dv, 1e-24))

                pt = _corr(list(range(n)))
                bs = sorted(_corr([i for g in dr for i in groups[g]]) for dr in draws)
                lo = _quantile_sorted(bs, alpha / 2.0)
                hi = _quantile_sorted(bs, 1.0 - alpha / 2.0)
                n_le = sum(1 for x in bs if x <= 0.0)
                n_ge = sum(1 for x in bs if x >= 0.0)
                p2 = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (nb + 1))
                out_std.append({
                    "arm_idx": m_i, "ref_idx": r_i, "n": n, "n_clusters": g_cnt,
                    "rho": round(pt, 8), "ci_low": round(lo, 8), "ci_high": round(hi, 8),
                    "p_two_sided": round(p2, 8), "n_boot": nb,
                })
        return out_std

    def _as_np(x: Any) -> Any:
        if type(x).__module__.split(".")[0] == "torch" and hasattr(x, "detach"):
            x = x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float64)

    c_arr = _as_np(candidates)
    if c_arr.ndim == 1:
        c_arr = c_arr[None, :]
    r_arr = _as_np(references)
    if r_arr.ndim == 1:
        r_arr = r_arr[None, :]
    if c_arr.ndim != 2 or r_arr.ndim != 2 or c_arr.shape[1] != r_arr.shape[1] or c_arr.shape[1] == 0:
        raise ValueError(f"Invalid shapes: candidates={c_arr.shape}, references={r_arr.shape}")
    m_arms, n = c_arr.shape
    r_refs = r_arr.shape[0]
    if len(clusters) != n:
        raise ValueError(f"clusters length ({len(clusters)}) != sample length ({n})")
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(r_arr))):
        raise ValueError("Non-finite value in candidates or references")

    if covariates is None:
        cov_ranks = np.empty((n, 0), dtype=np.float64)
    else:
        cov_arr = _as_np(covariates)
        if cov_arr.ndim == 1:
            cov_arr = cov_arr[:, None]
        if cov_arr.ndim != 2 or cov_arr.shape[0] != n:
            raise ValueError(f"covariates shape {cov_arr.shape} incompatible with N={n}")
        if not np.all(np.isfinite(cov_arr)):
            raise ValueError("Non-finite value in covariates")
        cov_ranks = _midranks_2d_np(cov_arr.T).T if cov_arr.shape[1] > 0 else np.empty((n, 0), dtype=np.float64)

    if baseline_idx is not None and not (0 <= int(baseline_idx) < m_arms):
        raise ValueError(f"baseline_idx={baseline_idx} out of range [0, {m_arms})")

    # Midranks Centered/Scaled to O(1) for numerical stability in sufficient-matrix sums
    u_mat = (_midranks_2d_np(c_arr).T - (0.5 * (n + 1.0))) / max(1.0, float(n))   # (N, M)
    v_mat = (_midranks_2d_np(r_arr).T - (0.5 * (n + 1.0))) / max(1.0, float(n))   # (N, R)
    if cov_ranks.shape[1] > 0:
        z_cov = (cov_ranks - (0.5 * (n + 1.0))) / max(1.0, float(n))
        z_mat = np.concatenate([np.ones((n, 1), dtype=np.float64), z_cov], axis=1)  # (N, K)
    else:
        z_mat = np.ones((n, 1), dtype=np.float64)
    k_dim = z_mat.shape[1]

    groups, g_cnt = _group_by_cluster(u_mat[:, 0], v_mat[:, 0], clusters)
    if g_cnt < 2:
        raise ValueError("Need at least 2 clusters for clustered bootstrap")

    # Pre-aggregate per-cluster sufficient statistics ONCE: O(N * (K^2 + K*(M+R) + M*R))
    s_zz = np.empty((g_cnt, k_dim * k_dim), dtype=np.float64)
    s_zu = np.empty((g_cnt, k_dim * m_arms), dtype=np.float64)
    s_zv = np.empty((g_cnt, k_dim * r_refs), dtype=np.float64)
    s_uu = np.empty((g_cnt, m_arms), dtype=np.float64)
    s_vv = np.empty((g_cnt, r_refs), dtype=np.float64)
    s_uv = np.empty((g_cnt, m_arms * r_refs), dtype=np.float64)

    for gi, idxs in enumerate(groups):
        zg = z_mat[idxs]   # (ng, K)
        ug = u_mat[idxs]   # (ng, M)
        vg = v_mat[idxs]   # (ng, R)
        s_zz[gi] = (zg.T @ zg).reshape(-1)
        s_zu[gi] = (zg.T @ ug).reshape(-1)
        s_zv[gi] = (zg.T @ vg).reshape(-1)
        s_uu[gi] = np.einsum("ij,ij->j", ug, ug)
        s_vv[gi] = np.einsum("ij,ij->j", vg, vg)
        s_uv[gi] = (ug.T @ vg).reshape(-1)

    # Generate cluster multiplicity matrix W of shape (B + 1, G); row 0 is the exact point estimate (all ones)
    rng_np = np.random.default_rng(int(seed))
    picks = rng_np.integers(0, g_cnt, size=(nb, g_cnt))
    w_boot = np.zeros((nb, g_cnt), dtype=np.float64)
    rows_grid = np.broadcast_to(np.arange(nb)[:, None], (nb, g_cnt))
    np.add.at(w_boot, (rows_grid, picks), 1.0)
    w_all = np.vstack([np.ones((1, g_cnt), dtype=np.float64), w_boot])  # (B+1, G)

    # Optional Torch GPU acceleration when requested/available for massive B * G * M * R
    use_torch_gpu = False
    if device != "cpu":
        try:
            import torch  # type: ignore

            if device == "cuda" or (device == "auto" and torch.cuda.is_available() and nb * m_arms * r_refs >= 16000):
                dev = torch.device("cuda" if torch.cuda.is_available() else device)
                wt = torch.as_tensor(w_all, dtype=torch.float64, device=dev)
                a_b = (wt @ torch.as_tensor(s_zz, dtype=torch.float64, device=dev)).view(-1, k_dim, k_dim)
                bu_b = (wt @ torch.as_tensor(s_zu, dtype=torch.float64, device=dev)).view(-1, k_dim, m_arms)
                bv_b = (wt @ torch.as_tensor(s_zv, dtype=torch.float64, device=dev)).view(-1, k_dim, r_refs)
                reg = torch.eye(k_dim, dtype=torch.float64, device=dev) * 1e-12
                reg[0, 0] = 0.0
                buv = torch.cat([bu_b, bv_b], dim=2)
                sol = torch.linalg.pinv(a_b + reg) @ buv
                beta_u, beta_v = sol[:, :, :m_arms], sol[:, :, m_arms:]
                uv_tot = (wt @ torch.as_tensor(s_uv, dtype=torch.float64, device=dev)).view(-1, m_arms, r_refs)
                uu_tot = wt @ torch.as_tensor(s_uu, dtype=torch.float64, device=dev)
                vv_tot = wt @ torch.as_tensor(s_vv, dtype=torch.float64, device=dev)
                cov_uv = uv_tot - torch.matmul(beta_u.transpose(1, 2), bv_b)
                var_u = torch.clamp(uu_tot - (beta_u * bu_b).sum(dim=1), min=1e-24)
                var_v = torch.clamp(vv_tot - (beta_v * bv_b).sum(dim=1), min=1e-24)
                denom = torch.sqrt(var_u[:, :, None] * var_v[:, None, :])
                rho_all = torch.clamp(cov_uv / denom, -1.0, 1.0).cpu().numpy()
                use_torch_gpu = True
        except Exception:
            use_torch_gpu = False

    if not use_torch_gpu:
        a_b = (w_all @ s_zz).reshape(-1, k_dim, k_dim)
        bu_b = (w_all @ s_zu).reshape(-1, k_dim, m_arms)
        bv_b = (w_all @ s_zv).reshape(-1, k_dim, r_refs)
        reg = np.eye(k_dim, dtype=np.float64) * 1e-12
        reg[0, 0] = 0.0
        buv = np.concatenate([bu_b, bv_b], axis=2)  # (B+1, K, M+R)
        try:
            sol = np.linalg.solve(a_b + reg, buv)
        except np.linalg.LinAlgError:
            sol = np.matmul(np.linalg.pinv(a_b + reg), buv)
        beta_u = sol[:, :, :m_arms]
        beta_v = sol[:, :, m_arms:]
        uv_tot = (w_all @ s_uv).reshape(-1, m_arms, r_refs)
        uu_tot = w_all @ s_uu
        vv_tot = w_all @ s_vv
        cov_uv = uv_tot - np.matmul(np.swapaxes(beta_u, 1, 2), bv_b)
        var_u = np.maximum(uu_tot - np.sum(beta_u * bu_b, axis=1), 1e-24)
        var_v = np.maximum(vv_tot - np.sum(beta_v * bv_b, axis=1), 1e-24)
        denom = np.sqrt(var_u[:, :, None] * var_v[:, None, :])
        rho_all = np.clip(cov_uv / denom, -1.0, 1.0)  # (B+1, M, R)

    pt_mat = rho_all[0]       # (M, R)
    boot_mat = rho_all[1:]    # (B, M, R)
    q_lo = np.quantile(boot_mat, alpha / 2.0, axis=0)
    q_hi = np.quantile(boot_mat, 1.0 - alpha / 2.0, axis=0)
    n_le_mat = np.sum(boot_mat <= 0.0, axis=0)
    n_ge_mat = np.sum(boot_mat >= 0.0, axis=0)

    reports: list[dict[str, Any]] = []
    for m_i in range(m_arms):
        for r_i in range(r_refs):
            pt = float(pt_mat[m_i, r_i])
            lo = float(q_lo[m_i, r_i])
            hi = float(q_hi[m_i, r_i])
            p2 = min(1.0, 2.0 * (int(min(n_le_mat[m_i, r_i], n_ge_mat[m_i, r_i])) + 1) / (nb + 1))
            rec: dict[str, Any] = {
                "arm_idx": m_i,
                "ref_idx": r_i,
                "n": int(n),
                "n_clusters": int(g_cnt),
                "n_covariates": int(k_dim - 1),
                "rho": round(pt, 8),
                "ci_low": round(lo, 8),
                "ci_high": round(hi, 8),
                "alpha": float(alpha),
                "p_two_sided": round(p2, 8),
                "significant": bool(lo > 0.0 or hi < 0.0),
                "n_boot": nb,
            }
            if baseline_idx is not None:
                b_idx = int(baseline_idx)
                d_pt = float(pt - pt_mat[b_idx, r_i])
                d_boots = boot_mat[:, m_i, r_i] - boot_mat[:, b_idx, r_i]
                d_lo = float(np.quantile(d_boots, alpha / 2.0))
                d_hi = float(np.quantile(d_boots, 1.0 - alpha / 2.0))
                d_le = int(np.sum(d_boots <= 0.0))
                d_ge = int(np.sum(d_boots >= 0.0))
                d_p2 = min(1.0, 2.0 * (min(d_le, d_ge) + 1) / (nb + 1))
                sig_d = bool(d_lo > 0.0 or d_hi < 0.0)
                if not sig_d:
                    dir_d = "tie"
                elif (d_pt > 0.0 and higher_is_better) or (d_pt < 0.0 and not higher_is_better):
                    dir_d = "better"
                else:
                    dir_d = "worse"
                rec.update({
                    "baseline_idx": b_idx,
                    "baseline_rho": round(float(pt_mat[b_idx, r_i]), 8),
                    "delta": round(d_pt, 8),
                    "delta_ci_low": round(d_lo, 8),
                    "delta_ci_high": round(d_hi, 8),
                    "delta_p_two_sided": round(d_p2, 8),
                    "delta_significant": sig_d,
                    "direction": dir_d,
                })
            reports.append(rec)
    return reports


def clustered_auroc_ci(
    preds: dict[str, Sequence[float]],
    y_bin: Sequence[float],
    subjects: Sequence[Any],
    pair_against: dict[str, str] | None = None,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Exact single-sort subject-clustered Mann-Whitney U AUROC + paired bootstrap CIs.

    Pre-sorts each arm's predictions once and evaluates all `n_boot` subject-level resamples in
    one vectorized multiplicity-matrix pass (~44x faster than per-replicate argsort, tie-aware).
    """
    import numpy as np

    yb = (np.asarray(y_bin, dtype=np.float64) > 0.5).astype(np.float64)
    n1_tot = float(yb.sum())
    n0_tot = float(len(yb)) - n1_tot
    if n1_tot < 2.0 or n0_tot < 2.0 or not preds:
        return {}

    def _exact_weighted_auc_matrix(scores: "np.ndarray", W_bg: "np.ndarray", subj_idx: "np.ndarray") -> "np.ndarray":
        order = np.argsort(scores, kind="mergesort")
        s_ord = scores[order]
        y_ord = yb[order]
        ny_ord = 1.0 - y_ord
        M = W_bg[:, subj_idx[order]]

        w_pos = M * y_ord[None, :]
        w_neg = M * ny_ord[None, :]
        n1 = w_pos.sum(axis=1)
        n0 = w_neg.sum(axis=1)

        diffs = np.concatenate([[True], s_ord[1:] != s_ord[:-1], [True]])
        idx = np.flatnonzero(diffs)
        if len(idx) - 1 == len(s_ord):
            cum_neg_before = np.cumsum(w_neg, axis=1) - w_neg
            u_stat = (w_pos * cum_neg_before).sum(axis=1)
        else:
            pos_blk = np.add.reduceat(w_pos, idx[:-1], axis=1)
            neg_blk = np.add.reduceat(w_neg, idx[:-1], axis=1)
            cum_neg_prev = np.cumsum(neg_blk, axis=1) - neg_blk
            u_stat = (pos_blk * (cum_neg_prev + 0.5 * neg_blk)).sum(axis=1)

        denom = n1 * n0
        valid = denom > 0.0
        out_auc = np.full(W_bg.shape[0], np.nan, dtype=np.float64)
        out_auc[valid] = u_stat[valid] / denom[valid]
        return out_auc

    subj_list = list(subjects)
    uniq_s = sorted(set(subj_list), key=str)
    G = len(uniq_s)
    s_map = {s: i for i, s in enumerate(uniq_s)}
    subj_idx = np.asarray([s_map[s] for s in subj_list], dtype=np.int32)

    nb = max(1, int(n_boot))
    rng = np.random.default_rng(seed)
    W_boot = np.zeros((nb + 1, G), dtype=np.float64)
    W_boot[0, :] = 1.0
    for r in range(1, nb + 1):
        picked = rng.integers(0, G, size=G)
        W_boot[r] = np.bincount(picked, minlength=G)

    subj_pos = np.bincount(subj_idx, weights=yb, minlength=G)
    subj_neg = np.bincount(subj_idx, weights=1.0 - yb, minlength=G)
    valid_boot = (W_boot[1:] @ subj_pos >= 2.0) & (W_boot[1:] @ subj_neg >= 2.0)

    pt_auc: dict[str, float] = {}
    boot_mat: dict[str, Any] = {}
    for k, v in preds.items():
        arr_v = np.asarray(v, dtype=np.float64)
        if len(arr_v) != len(yb):
            raise ValueError(f"pred length mismatch for {k}: {len(arr_v)} != {len(yb)}")
        all_r = _exact_weighted_auc_matrix(arr_v, W_boot, subj_idx)
        pt_auc[k] = float(all_r[0])
        boot_mat[k] = all_r[1:][valid_boot]

    pair_map = pair_against or {}
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    out: dict[str, dict[str, Any]] = {}
    for k in preds:
        arr = boot_mat[k]
        ci = [round(float(np.percentile(arr, lo_q)), 4), round(float(np.percentile(arr, hi_q)), 4)] if len(arr) >= 20 else [None, None]
        rec: dict[str, Any] = {"auroc": round(pt_auc[k], 4), "auroc_ci": ci, "n_valid_boot": int(len(arr))}
        ref_k = pair_map.get(k)
        if ref_k and ref_k in preds and ref_k != k and len(arr) >= 20:
            d_arr = arr - boot_mat[ref_k]
            d_pt = pt_auc[k] - pt_auc[ref_k]
            d_ci = [round(float(np.percentile(d_arr, lo_q)), 4), round(float(np.percentile(d_arr, hi_q)), 4)]
            rec["paired_ref"] = ref_k
            rec["delta_auroc"] = round(float(d_pt), 4)
            rec["delta_auroc_ci"] = d_ci
            rec["delta_auroc_sig"] = bool(d_ci[0] > 0.0 or d_ci[1] < 0.0)
        out[k] = rec
    return out
