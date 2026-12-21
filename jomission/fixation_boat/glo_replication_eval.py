"""Westerberg-Xiong (PMC11741236) original-paper estimands & P1-P10 grader.

Implements exact double-contrast `(P4 - P3)_main - (P4 - P3)_ctrl` analysis across
V1, V4, PFC (layers M, S, D; cell types E, PV, SST) with:
  - 50 ms moving-mean smoothing on 10 ms binned spike rates
  - Raw Hz, mouse-style (mean-rate divided), and monkey-style (trial-SEM z-scored) norms
  - 1D nonparametric cluster permutation (alpha=0.05, >= 25 ms contiguous)
  - Single-unit prevalence (%) and onset latency split into + / - / any polarity
  - Direct Oddball-Type x Hierarchy latency interaction (slope_LO - slope_GO)
  - Bivariate VAR Granger causality asymmetry (FF - FB) in baseline/early/late windows
  - p_LO context-probability scaling (100%, 80%, 12.5%) & early-vs-late GO adaptation
  - Automated P1-P10 grading into {REPRODUCED, PARTIAL, FAILED, INCONCLUSIVE, UNASSESSABLE}

Pure numpy/scipy module (no JAX imports); strictly independent of model internals.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference

# Neuron index map inside each 96-neuron area (from glo_full288.py)
# [0:24]=M(L4), [24:48]=S(L2/3), [48:72]=D(L5/6), [72:84]=PV, [84:96]=SST
N_L = 24
N_E = 72
N_PV = 12
N_SST = 12
N_PER_AREA = 96
AREAS = ("V1", "V4", "PFC")

IDX_M = np.arange(0, 24)
IDX_S = np.arange(24, 48)
IDX_D = np.arange(48, 72)
IDX_E = np.arange(0, 72)
IDX_XG = np.concatenate([IDX_S, IDX_D])
IDX_PV = np.arange(72, 84)
IDX_SST = np.arange(84, 96)
IDX_I = np.arange(72, 96)

BIN_MS = 10.0
SMOOTH_BINS = 5  # 50 ms moving mean on 10 ms bins
MIN_POP_CLUSTER_BINS = 3  # >= 30 ms (~ >= 25 ms criterion at 10 ms resolution)


def area_offset(area: str) -> int:
    return AREAS.index(area) * N_PER_AREA


def area_group_indices(area: str, group: str) -> np.ndarray:
    off = area_offset(area)
    if group == "E":
        return off + IDX_E
    if group == "M":
        return off + IDX_M
    if group == "S":
        return off + IDX_S
    if group == "D":
        return off + IDX_D
    if group == "XG":
        return off + IDX_XG
    if group == "PV":
        return off + IDX_PV
    if group == "SST":
        return off + IDX_SST
    if group == "I":
        return off + IDX_I
    raise ValueError(f"Unknown group: {group!r}")


def moving_mean_last(arr: np.ndarray, k: int = SMOOTH_BINS) -> np.ndarray:
    """Boxcar moving mean of width `k` along axis=-1 (edge-clamped length-preserving)."""
    if k <= 1:
        return np.asarray(arr, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    n = a.shape[-1]
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad_l, pad_r)], mode="edge")
    cs = np.cumsum(padded, axis=-1)
    cs = np.concatenate([np.zeros_like(cs[..., :1]), cs], axis=-1)
    out = (cs[..., k:] - cs[..., :-k]) / float(k)
    assert out.shape[-1] == n
    return out


def cluster_perm_1d_minlen(
    diff_nt: np.ndarray,
    *,
    alpha: float = 0.05,
    min_bins: int = MIN_POP_CLUSTER_BINS,
    n_perm: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """One-sample two-sided sign-flip 1D cluster permutation test on (N, T)."""
    d = np.asarray(diff_nt, dtype=np.float64)
    n, t_len = d.shape
    if n < 2:
        return {"sig": False, "onset_ms": None, "p_min": 1.0, "max_cluster_stat": 0.0, "n_sig_bins": 0}
    df = max(n - 1, 1)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=df))

    def _clusters(arr: np.ndarray) -> list[tuple[int, int, float, int]]:
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0, ddof=1)
        sem = np.maximum(sd / math.sqrt(float(n)), 1e-12)
        tv = mu / sem
        found: list[tuple[int, int, float, int]] = []
        for sign in (1.0, -1.0):
            mask = (tv > t_crit) if sign > 0 else (tv < -t_crit)
            i = 0
            while i < t_len:
                if mask[i]:
                    j = i
                    while j + 1 < t_len and mask[j + 1]:
                        j += 1
                    length = j - i + 1
                    if length >= min_bins:
                        found.append((i, j, float(np.sum(np.abs(tv[i : j + 1]))), int(sign)))
                    i = j + 1
                else:
                    i += 1
        return found

    obs = _clusters(d)
    if not obs:
        return {"sig": False, "onset_ms": None, "p_min": 1.0, "max_cluster_stat": 0.0, "n_sig_bins": 0}
    obs_max = max(c[2] for c in obs)

    rng = np.random.default_rng(int(seed))
    null_max = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        signs = rng.choice((-1.0, 1.0), size=(n, 1))
        cs = _clusters(d * signs)
        null_max[p] = max((c[2] for c in cs), default=0.0)

    sig_clusters = []
    p_min = 1.0
    for start, end, cstat, sgn in obs:
        pval = float((np.sum(null_max >= cstat) + 1.0) / (n_perm + 1.0))
        p_min = min(p_min, pval)
        if pval < alpha:
            sig_clusters.append((start, end, cstat, sgn, pval))

    if not sig_clusters:
        return {"sig": False, "onset_ms": None, "p_min": p_min, "max_cluster_stat": obs_max, "n_sig_bins": 0}
    earliest = min(c[0] for c in sig_clusters)
    n_sig_bins = int(sum(c[1] - c[0] + 1 for c in sig_clusters))
    return {
        "sig": True,
        "onset_ms": float(earliest * BIN_MS),
        "p_min": p_min,
        "max_cluster_stat": obs_max,
        "n_sig_bins": n_sig_bins,
        "dominant_sign": int(max(sig_clusters, key=lambda c: c[2])[3]),
    }


def unit_prevalence_and_latency(
    main_d: np.ndarray,
    ctrl_d: np.ndarray,
    *,
    alpha: float = 0.05,
    min_bins: int = 3,
    n_perm: int = 120,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Per-unit cluster-based permutation prevalence & onset latency (matching PMC11741236).

    Controls family-wise error across time bins via trial-label permutation max-cluster-mass
    null (alpha=0.05, contiguous cluster >= min_bins; default 3 bins = 30 ms ~ 25 ms empirical).
    Also separates positive vs negative earliest-significant-cluster polarity.

    Inputs:
      main_d: (n_tr_main, n_units, n_bins) representing (P4 - P3) on main trials
      ctrl_d: (n_tr_ctrl, n_units, n_bins) representing (P4 - P3) on control trials
    """
    n_m, n_u, n_t = main_d.shape
    n_c = ctrl_d.shape[0]
    if n_m < 3 or n_c < 3:
        return {
            "pct_any": 0.0,
            "pct_pos": 0.0,
            "pct_neg": 0.0,
            "mean_onset_ms": None,
            "median_onset_ms": None,
            "n_sig_units": 0,
            "n_units": n_u,
        }
    df = max(min(n_m, n_c) - 1, 1)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=df))

    def _unit_stats(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_a = np.mean(a, axis=0)
        mu_b = np.mean(b, axis=0)
        v_a = np.var(a, axis=0, ddof=1)
        v_b = np.var(b, axis=0, ddof=1)
        se = np.sqrt(np.maximum(v_a / float(a.shape[0]) + v_b / float(b.shape[0]), 1e-18))
        diff = mu_a - mu_b
        return diff, diff / se

    def _max_cluster_stats_batch(t_mat: np.ndarray) -> np.ndarray:
        """Compute max absolute cluster-sum t-stat per unit for rows of t_mat (n_u, n_t)."""
        out = np.zeros(t_mat.shape[0], dtype=np.float64)
        for u in range(t_mat.shape[0]):
            tv = t_mat[u]
            best = 0.0
            for sign in (1.0, -1.0):
                mask = (tv > t_crit) if sign > 0 else (tv < -t_crit)
                if not np.any(mask):
                    continue
                i = 0
                while i < n_t:
                    if mask[i]:
                        j = i
                        while j + 1 < n_t and mask[j + 1]:
                            j += 1
                        if (j - i + 1) >= min_bins:
                            s_val = float(np.sum(np.abs(tv[i : j + 1])))
                            if s_val > best:
                                best = s_val
                        i = j + 1
                    else:
                        i += 1
            out[u] = best
        return out

    obs_diff, obs_t = _unit_stats(main_d, ctrl_d)
    obs_max = _max_cluster_stats_batch(obs_t)

    # Fast pooled trial-label permutation null across all units simultaneously
    cand_units = np.where(obs_max > 0.0)[0]
    if cand_units.size == 0:
        return {
            "pct_any": 0.0,
            "pct_pos": 0.0,
            "pct_neg": 0.0,
            "mean_onset_ms": None,
            "median_onset_ms": None,
            "n_sig_units": 0,
            "n_units": int(n_u),
        }

    pooled = np.concatenate([main_d[:, cand_units, :], ctrl_d[:, cand_units, :]], axis=0)
    n_tot = pooled.shape[0]
    rng = np.random.default_rng(int(rng_seed))
    exceed = np.zeros(cand_units.size, dtype=np.int32)
    obs_cand_max = obs_max[cand_units]
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        _, pt = _unit_stats(pooled[perm[:n_m]], pooled[perm[n_m:]])
        pmax = _max_cluster_stats_batch(pt)
        exceed += (pmax >= obs_cand_max)

    sig_any = 0
    sig_pos = 0
    sig_neg = 0
    onsets: list[float] = []
    for ci, u in enumerate(cand_units):
        pval = float((exceed[ci] + 1.0) / (n_perm + 1.0))
        if pval >= alpha:
            continue
        tv = obs_t[u]
        # Find earliest qualifying cluster of either polarity
        earliest_i = n_t + 1
        earliest_sgn = 1.0
        for sign in (1.0, -1.0):
            mask = (tv > t_crit) if sign > 0 else (tv < -t_crit)
            i = 0
            while i < n_t:
                if mask[i]:
                    j = i
                    while j + 1 < n_t and mask[j + 1]:
                        j += 1
                    if (j - i + 1) >= min_bins:
                        if i < earliest_i:
                            earliest_i = i
                            earliest_sgn = float(np.mean(obs_diff[u, i : j + 1]))
                        break
                    i = j + 1
                else:
                    i += 1
        if earliest_i <= n_t:
            sig_any += 1
            if earliest_sgn >= 0.0:
                sig_pos += 1
            else:
                sig_neg += 1
            onsets.append(float(earliest_i * BIN_MS))

    return {
        "pct_any": float(100.0 * sig_any / max(n_u, 1)),
        "pct_pos": float(100.0 * sig_pos / max(n_u, 1)),
        "pct_neg": float(100.0 * sig_neg / max(n_u, 1)),
        "mean_onset_ms": float(np.mean(onsets)) if onsets else None,
        "median_onset_ms": float(np.median(onsets)) if onsets else None,
        "n_sig_units": int(sig_any),
        "n_units": int(n_u),
    }


def bivariate_granger_var(x_nt: np.ndarray, y_nt: np.ndarray, order: int = 3) -> float:
    """Pooled-trial time-domain bivariate Granger causality F_{x->y} = ln(var_red / var_full).

    Inputs x_nt, y_nt have shape (n_trials, n_bins) within a single time window.
    """
    x = np.asarray(x_nt, dtype=np.float64)
    y = np.asarray(y_nt, dtype=np.float64)
    n_tr, n_t = x.shape
    if n_tr < 2 or n_t <= order + 2:
        return 0.0
    # Subtract across-trial mean (evoked ERP) to isolate induced/dynamic directed coupling
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)

    rows_y = []
    rows_red = []
    rows_full = []
    for k in range(order, n_t):
        y_k = yc[:, k]
        lags_y = np.stack([yc[:, k - lag] for lag in range(1, order + 1)], axis=1)
        lags_x = np.stack([xc[:, k - lag] for lag in range(1, order + 1)], axis=1)
        rows_y.append(y_k)
        rows_red.append(lags_y)
        rows_full.append(np.concatenate([lags_y, lags_x], axis=1))
    yv = np.concatenate(rows_y, axis=0)
    ar = np.concatenate(rows_red, axis=0)
    af = np.concatenate(rows_full, axis=0)

    # Tiny ridge regularization for numerical stability on sparse spike bins
    reg_r = 1e-4 * np.eye(ar.shape[1])
    reg_f = 1e-4 * np.eye(af.shape[1])
    br = np.linalg.solve(ar.T @ ar + reg_r, ar.T @ yv)
    bf = np.linalg.solve(af.T @ af + reg_f, af.T @ yv)
    var_r = float(np.mean((yv - ar @ br) ** 2))
    var_f = float(np.mean((yv - af @ bf) ** 2))
    if var_r <= 1e-12 or var_f <= 1e-12:
        return 0.0
    return float(max(0.0, math.log(var_r / var_f)))


def calibrated_null_prevalence(
    ctrl_d: np.ndarray,
    *,
    alpha: float = 0.05,
    min_bins: int = 3,
    n_splits: int = 10,
    n_perm: int = 100,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Area-specific empirical null prevalence via random disjoint split-halves of ctrl trials.

    Splits physically matched control trials `(n_c, n_u, n_t)` into two equal disjoint
    halves across `n_splits` draws and runs `unit_prevalence_and_latency`. This measures
    the actual false-positive prevalence under the exact single-unit firing-rate,
    autocorrelation, and sparsity structure of each cortical area.
    """
    n_c = ctrl_d.shape[0]
    half = n_c // 2
    if half < 3:
        return {
            "n_splits": 0,
            "pct_any_mean": 0.0,
            "pct_pos_mean": 0.0,
            "pct_neg_mean": 0.0,
            "pct_any_splits": [],
            "pct_pos_splits": [],
            "pct_neg_splits": [],
        }
    rng = np.random.default_rng(int(rng_seed))
    any_s, pos_s, neg_s = [], [], []
    for sp in range(int(n_splits)):
        perm = rng.permutation(n_c)
        a_idx, b_idx = perm[:half], perm[half : 2 * half]
        r = unit_prevalence_and_latency(
            ctrl_d[a_idx],
            ctrl_d[b_idx],
            alpha=alpha,
            min_bins=min_bins,
            n_perm=n_perm,
            rng_seed=int(rng_seed) + 1000 + sp * 17,
        )
        any_s.append(float(r["pct_any"]))
        pos_s.append(float(r["pct_pos"]))
        neg_s.append(float(r["pct_neg"]))
    return {
        "n_splits": int(n_splits),
        "pct_any_mean": float(np.mean(any_s)),
        "pct_pos_mean": float(np.mean(pos_s)),
        "pct_neg_mean": float(np.mean(neg_s)),
        "pct_any_splits": any_s,
        "pct_pos_splits": pos_s,
        "pct_neg_splits": neg_s,
    }


def granger_asymmetry(area_ts: dict[str, np.ndarray], *, order: int = 3) -> dict[str, float]:
    """Compute FF - FB Granger asymmetry across V1->V4, V4->PFC, V1->PFC."""
    pairs = (("V1", "V4"), ("V4", "PFC"), ("V1", "PFC"))
    out: dict[str, float] = {}
    vals = []
    for low, high in pairs:
        ff = bivariate_granger_var(area_ts[low], area_ts[high], order=order)
        fb = bivariate_granger_var(area_ts[high], area_ts[low], order=order)
        asym = ff - fb
        out[f"{low}_to_{high}_ff"] = ff
        out[f"{high}_to_{low}_fb"] = fb
        out[f"{low}_{high}_asym"] = asym
        vals.append(asym)
    out["mean_ff_minus_fb"] = float(np.mean(vals))
    return out


def linear_hierarchy_slope(lat_v1: float | None, lat_v4: float | None, lat_pfc: float | None) -> float | None:
    """OLS slope (ms / hierarchical step) across available areas coded (0, 1, 2)."""
    xs, ys = [], []
    for x, y in ((0.0, lat_v1), (1.0, lat_v4), (2.0, lat_pfc)):
        if y is not None and math.isfinite(y):
            xs.append(x)
            ys.append(float(y))
    if len(xs) < 2:
        return None
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    denom = float(np.sum((xa - np.mean(xa)) ** 2))
    if denom <= 1e-12:
        return None
    return float(np.sum((xa - np.mean(xa)) * (ya - np.mean(ya))) / denom)


def _safe_mean_seed(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return {"n_valid": 0, "mean": None, "sd": None, "ci95": None}
    if len(clean) == 1:
        return {"n_valid": 1, "mean": clean[0], "sd": 0.0, "ci95": [clean[0], clean[0]]}
    mu = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1))
    tcrit = float(stats.t.ppf(0.975, df=len(clean) - 1))
    half = tcrit * sd / math.sqrt(len(clean))
    return {"n_valid": len(clean), "mean": mu, "sd": sd, "ci95": [mu - half, mu + half]}


def evaluate_glo_replication_battery(
    *,
    main_p3: np.ndarray,      # (S, T_main, 288, 50) rates Hz (10 ms bins)
    main_p4: np.ndarray,      # (S, T_main, 288, 50)
    main_pre4: np.ndarray,    # (S, T_main, 288, 10) (-100..0 ms pre-P4)
    main_is_lo: np.ndarray,   # (S, T_main) bool: True for LO (xxxy), False for GO (xxxx)
    ctrl_p3: np.ndarray,      # (S, T_ctrl, 288, 50)
    ctrl_p4: np.ndarray,      # (S, T_ctrl, 288, 50)
    ctrl_is_lo_ctrl: np.ndarray,  # (S, T_ctrl) bool: True for yyyy (LO ctrl), False for xxxx (GO ctrl)
    plo_means_hz: dict[str, dict[str, list[float]]],  # area -> {"100": [S], "80": [S], "12.5": [S]}
    fsi_r_lo: np.ndarray | None = None,  # (S, 288) mean rate to y in RRRR
    fsi_r_go: np.ndarray | None = None,  # (S, 288) mean rate to x in RRRR
    hab_p4_minus_p3_first_vs_last: dict[str, Any] | None = None,
    n_perm: int = 500,
    rng_seed: int = 12345,
) -> dict[str, Any]:
    """Compute all PMC11741236 replication metrics & automated P1-P10 grades."""
    S = main_p4.shape[0]
    assert main_p3.shape == main_p4.shape
    assert ctrl_p3.shape == ctrl_p4.shape

    # Smooth with 50 ms moving mean along time axis
    mp3 = moving_mean_last(main_p3, SMOOTH_BINS)
    mp4 = moving_mean_last(main_p4, SMOOTH_BINS)
    cp3 = moving_mean_last(ctrl_p3, SMOOTH_BINS)
    cp4 = moving_mean_last(ctrl_p4, SMOOTH_BINS)

    # Double-contrast building blocks: (P4 - P3) per trial
    md = mp4 - mp3
    cd = cp4 - cp3

    # Also compute per-seed mean firing rates for mouse normalization (divide by mean rate)
    all_cat = np.concatenate([mp3, mp4, cp3, cp4], axis=1)  # (S, T_tot, 288, 50)
    unit_mean_rate = np.maximum(np.mean(all_cat, axis=(1, 3), keepdims=True), 0.1)  # (S, 1, 288, 1)

    results: dict[str, Any] = {
        "areas": {},
        "hierarchy_timing": {},
        "granger_causality": {},
        "p_lo_scaling": {},
        "early_vs_late_go": {},
        "feature_selectivity": {},
    }

    # Per-seed onset latencies (unit-level median & mean) for LO and GO
    lo_lat_seed: dict[str, list[float | None]] = {a: [] for a in AREAS}
    go_lat_seed: dict[str, list[float | None]] = {a: [] for a in AREAS}

    for area in AREAS:
        a_res: dict[str, Any] = {}
        for grp in ("E", "M", "S", "D", "XG", "PV", "SST", "I"):
            idxs = area_group_indices(area, grp)
            g_res: dict[str, Any] = {}
            for kind in ("LO", "GO"):
                per_seed_hz = []
                per_seed_mouse_pct = []
                per_seed_monkey_z = []
                per_seed_pop_traces = []
                prev_10ms = []
                prev_20ms = []
                for si in range(S):
                    mm = main_is_lo[si] if kind == "LO" else (~main_is_lo[si])
                    cm = ctrl_is_lo_ctrl[si] if kind == "LO" else (~ctrl_is_lo_ctrl[si])
                    m_sub = md[si, mm][:, idxs, :]  # (n_m, n_u, 50)
                    c_sub = cd[si, cm][:, idxs, :]  # (n_c, n_u, 50)
                    umr = unit_mean_rate[si, 0, idxs, 0]  # (n_u,)

                    # Scalar mean difference across full 0..500 ms window
                    m_mean = np.mean(m_sub, axis=0)  # (n_u, 50)
                    c_mean = np.mean(c_sub, axis=0)
                    diff_ut = m_mean - c_mean
                    per_seed_hz.append(float(np.mean(diff_ut)))

                    # Mouse-style: % above control normalized by unit mean firing rate
                    per_seed_mouse_pct.append(float(np.mean(diff_ut / umr[:, None]) * 100.0))

                    # Monkey-style: z-score relative to pooled trial SEM (floor 0.1 Hz avoids silent-unit blowup)
                    n_m, n_c = max(m_sub.shape[0], 1), max(c_sub.shape[0], 1)
                    sem_ut = np.sqrt(
                        np.maximum(
                            np.var(m_sub, axis=0, ddof=1) / n_m + np.var(c_sub, axis=0, ddof=1) / n_c,
                            0.01,
                        )
                    )
                    per_seed_monkey_z.append(float(np.mean(diff_ut / sem_ut)))

                    # Area/group mean timecourse across trials for population cluster test
                    per_seed_pop_traces.append(np.mean(diff_ut, axis=0))

                    # Single-unit cluster-permutation prevalence & latency (FWER-controlled)
                    pr10 = unit_prevalence_and_latency(
                        m_sub, c_sub, alpha=0.05, min_bins=1, n_perm=100, rng_seed=rng_seed + si * 31 + hash((area, grp, kind)) % 1000
                    )
                    pr20 = unit_prevalence_and_latency(
                        m_sub, c_sub, alpha=0.05, min_bins=3, n_perm=100, rng_seed=rng_seed + 77 + si * 31 + hash((area, grp, kind)) % 1000
                    )
                    prev_10ms.append(pr10)
                    prev_20ms.append(pr20)

                    if grp == "E":
                        if kind == "LO":
                            lo_lat_seed[area].append(pr20["median_onset_ms"])
                        else:
                            go_lat_seed[area].append(pr20["median_onset_ms"])

                pop_nt = np.stack(per_seed_pop_traces, axis=0)  # (S, 50)
                cperm = cluster_perm_1d_minlen(
                    pop_nt, alpha=0.05, min_bins=MIN_POP_CLUSTER_BINS, n_perm=n_perm, seed=rng_seed + hash((area, grp, kind)) % 10000
                )
                g_res[kind] = {
                    "raw_hz": seed_inference(per_seed_hz, null_value=0.0),
                    "mouse_norm_pct": seed_inference(per_seed_mouse_pct, null_value=0.0),
                    "monkey_z": seed_inference(per_seed_monkey_z, null_value=0.0),
                    "pop_cluster_perm": cperm,
                    "unit_prev_10ms": {
                        "pct_any": seed_inference([p["pct_any"] for p in prev_10ms], metric_kind="descriptive"),
                        "pct_pos": seed_inference([p["pct_pos"] for p in prev_10ms], metric_kind="descriptive"),
                        "pct_neg": seed_inference([p["pct_neg"] for p in prev_10ms], metric_kind="descriptive"),
                        "median_onset_ms": _safe_mean_seed([p["median_onset_ms"] for p in prev_10ms]),
                    },
                    "unit_prev_20ms": {
                        "pct_any": seed_inference([p["pct_any"] for p in prev_20ms], metric_kind="descriptive"),
                        "pct_pos": seed_inference([p["pct_pos"] for p in prev_20ms], metric_kind="descriptive"),
                        "pct_neg": seed_inference([p["pct_neg"] for p in prev_20ms], metric_kind="descriptive"),
                        "median_onset_ms": _safe_mean_seed([p["median_onset_ms"] for p in prev_20ms]),
                    },
                }
            a_res[grp] = g_res

        # Direct V1 laminar contrast S - M and S - D for LO
        s_lo = a_res["S"]["LO"]["raw_hz"]["per_seed"]
        m_lo = a_res["M"]["LO"]["raw_hz"]["per_seed"]
        d_lo = a_res["D"]["LO"]["raw_hz"]["per_seed"]
        a_res["laminar_contrasts"] = {
            "LO_S_minus_M": paired_contrast(s_lo, m_lo, label=f"{area}_LO_S_minus_M"),
            "LO_S_minus_D": paired_contrast(s_lo, d_lo, label=f"{area}_LO_S_minus_D"),
            "GO_XG_minus_M": paired_contrast(
                a_res["XG"]["GO"]["raw_hz"]["per_seed"],
                a_res["M"]["GO"]["raw_hz"]["per_seed"],
                label=f"{area}_GO_XG_minus_M",
            ),
        }
        results["areas"][area] = a_res

    # Direct Oddball-Type x Hierarchy latency interaction across DEV_SEEDS_8
    lo_slopes = [linear_hierarchy_slope(lo_lat_seed["V1"][s], lo_lat_seed["V4"][s], lo_lat_seed["PFC"][s]) for s in range(S)]
    go_slopes = [linear_hierarchy_slope(go_lat_seed["V1"][s], go_lat_seed["V4"][s], go_lat_seed["PFC"][s]) for s in range(S)]
    paired_lo_s, paired_go_s = [], []
    for ls, gs in zip(lo_slopes, go_slopes):
        if ls is not None and gs is not None:
            paired_lo_s.append(ls)
            paired_go_s.append(gs)

    lo_valid_s = [float(v) for v in lo_slopes if v is not None]
    go_valid_s = [float(v) for v in go_slopes if v is not None]
    results["hierarchy_timing"] = {
        "LO_unit_median_onset_ms": {a: _safe_mean_seed(lo_lat_seed[a]) for a in AREAS},
        "GO_unit_median_onset_ms": {a: _safe_mean_seed(go_lat_seed[a]) for a in AREAS},
        "LO_hierarchy_slope_ms_per_step": _safe_mean_seed(lo_slopes),
        "GO_hierarchy_slope_ms_per_step": _safe_mean_seed(go_slopes),
        "LO_slope_seed_inf": seed_inference(lo_valid_s, null_value=0.0) if len(lo_valid_s) >= 2 else None,
        "GO_slope_seed_inf": seed_inference(go_valid_s, null_value=0.0) if len(go_valid_s) >= 2 else None,
        "interaction_LO_minus_GO_slope": (
            paired_contrast(paired_lo_s, paired_go_s, label="slope_LO_minus_GO") if len(paired_lo_s) >= 2 else None
        ),
    }

    # Bivariate Granger causality (ED Fig. 11): baseline [-100..100], early [100..300], late [300..500]
    gc_out: dict[str, dict[str, list[float]]] = {
        kind: {"baseline": [], "early": [], "late": [], "early_minus_base": [], "late_minus_base": []}
        for kind in ("LO", "GO")
    }
    for si in range(S):
        for kind in ("LO", "GO"):
            mm = main_is_lo[si] if kind == "LO" else (~main_is_lo[si])
            area_full = {}
            for area in AREAS:
                idxs = area_group_indices(area, "E")
                cat = np.concatenate([main_pre4[si, mm][:, idxs, :], main_p4[si, mm][:, idxs, :]], axis=2)  # (n_tr, 72, 60)
                area_full[area] = np.mean(cat, axis=1)  # (n_tr, 60), covering -100..500 ms
            w_base = {a: area_full[a][:, 0:20] for a in AREAS}   # -100..100 ms
            w_early = {a: area_full[a][:, 20:40] for a in AREAS} # 100..300 ms
            w_late = {a: area_full[a][:, 40:60] for a in AREAS}  # 300..500 ms
            gb = granger_asymmetry(w_base, order=3)["mean_ff_minus_fb"]
            ge = granger_asymmetry(w_early, order=3)["mean_ff_minus_fb"]
            gl = granger_asymmetry(w_late, order=3)["mean_ff_minus_fb"]
            gc_out[kind]["baseline"].append(gb)
            gc_out[kind]["early"].append(ge)
            gc_out[kind]["late"].append(gl)
            gc_out[kind]["early_minus_base"].append(ge - gb)
            gc_out[kind]["late_minus_base"].append(gl - gb)

    results["granger_causality"] = {
        kind: {
            w: seed_inference(gc_out[kind][w], null_value=0.0)
            for w in ("baseline", "early", "late", "early_minus_base", "late_minus_base")
        }
        for kind in ("LO", "GO")
    }
    results["granger_causality"]["LO_minus_GO_early_delta"] = paired_contrast(
        gc_out["LO"]["early_minus_base"], gc_out["GO"]["early_minus_base"], label="GC_LO_minus_GO_early"
    )
    results["granger_causality"]["LO_minus_GO_late_delta"] = paired_contrast(
        gc_out["LO"]["late_minus_base"], gc_out["GO"]["late_minus_base"], label="GC_LO_minus_GO_late"
    )

    # p_LO context-probability scaling (ED Fig. 7)
    for area in AREAS:
        pm = plo_means_hz[area]
        p100, p80, p12 = pm["100"], pm["80"], pm["12.5"]
        results["p_lo_scaling"][area] = {
            "mean_100": seed_inference(p100, null_value=0.0),
            "mean_80": seed_inference(p80, null_value=0.0),
            "mean_12.5": seed_inference(p12, null_value=0.0),
            "diff_12.5_minus_100": paired_contrast(p12, p100, label=f"{area}_pLO_12.5_minus_100"),
        }

    # Early (first 5 GO) vs late (remaining GO) dynamics (ED Fig. 10)
    for area in AREAS:
        idxs = area_group_indices(area, "E")
        first5, rem = [], []
        for si in range(S):
            go_idx = np.where(~main_is_lo[si])[0]
            if len(go_idx) >= 6:
                c_go = np.mean(cd[si, ~ctrl_is_lo_ctrl[si]][:, idxs, :], axis=(0, 1, 2))
                g_all = np.mean(md[si, go_idx][:, idxs, :], axis=(1, 2)) - c_go
                first5.append(float(np.mean(g_all[:5])))
                rem.append(float(np.mean(g_all[5:])))
        results["early_vs_late_go"][area] = {
            "first5_go_hz": seed_inference(first5, null_value=0.0) if len(first5) >= 2 else None,
            "remaining_go_hz": seed_inference(rem, null_value=0.0) if len(rem) >= 2 else None,
            "first5_minus_rem": paired_contrast(first5, rem, label=f"{area}_first5_minus_rem") if len(first5) >= 2 else None,
        }

    # Feature selectivity index from RRRR block
    if fsi_r_lo is not None and fsi_r_go is not None:
        denom = np.maximum(fsi_r_lo + fsi_r_go, 1e-6)
        fsi = (fsi_r_lo - fsi_r_go) / denom
        for area in AREAS:
            idxs = area_group_indices(area, "E")
            fa = fsi[:, idxs]
            results["feature_selectivity"][area] = {
                "mean_abs_fsi": seed_inference(np.mean(np.abs(fa), axis=1).tolist(), metric_kind="descriptive"),
                "pct_highly_selective_0p8": seed_inference(
                    (100.0 * np.mean(np.abs(fa) > 0.8, axis=1)).tolist(), metric_kind="descriptive"
                ),
            }

    if hab_p4_minus_p3_first_vs_last is not None:
        results["habituation_adaptation"] = hab_p4_minus_p3_first_vs_last

    # Area-specific calibrated null GO prevalence (split-half control)
    results["calibrated_null_go_prev"] = {}
    for area in AREAS:
        idxs = area_group_indices(area, "E")
        null_any_s, null_pos_s, null_neg_s = [], [], []
        for si in range(S):
            cm_go = ~ctrl_is_lo_ctrl[si]
            c_sub = cd[si, cm_go][:, idxs, :]
            cn = calibrated_null_prevalence(
                c_sub,
                alpha=0.05,
                min_bins=3,
                n_splits=10,
                n_perm=100,
                rng_seed=rng_seed + 9000 + si * 53 + hash(area) % 1000,
            )
            null_any_s.append(cn["pct_any_mean"])
            null_pos_s.append(cn["pct_pos_mean"])
            null_neg_s.append(cn["pct_neg_mean"])
        obs_any_s = results["areas"][area]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["per_seed"]
        obs_pos_s = results["areas"][area]["E"]["GO"]["unit_prev_20ms"]["pct_pos"]["per_seed"]
        results["calibrated_null_go_prev"][area] = {
            "null_pct_any": seed_inference(null_any_s, metric_kind="descriptive"),
            "null_pct_pos": seed_inference(null_pos_s, metric_kind="descriptive"),
            "null_pct_neg": seed_inference(null_neg_s, metric_kind="descriptive"),
            "excess_over_null_pct_any": paired_contrast(obs_any_s, null_any_s, label=f"{area}_GO_prev_excess_any"),
            "excess_over_null_pct_pos": paired_contrast(obs_pos_s, null_pos_s, label=f"{area}_GO_prev_excess_pos"),
        }

    results["proposition_grades"] = grade_p1_to_p10(results)
    return results


def grade_p1_to_p10(res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply frozen PMC11741236 grading criteria from SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md."""
    grades: dict[str, dict[str, Any]] = {}
    ar = res["areas"]
    ht = res["hierarchy_timing"]
    gc = res["granger_causality"]
    ps = res["p_lo_scaling"]

    # P1: LO ubiquity & magnitude
    n_lo_sig = sum(1 for a in AREAS if ar[a]["E"]["LO"]["pop_cluster_perm"]["sig"] and ar[a]["E"]["LO"]["raw_hz"]["mean"] > 0)
    lo_prevs = [ar[a]["E"]["LO"]["unit_prev_20ms"]["pct_any"]["mean"] for a in AREAS]
    med_lo_prev = float(np.median(lo_prevs))
    if n_lo_sig == 3 and med_lo_prev >= 50.0:
        g1 = "REPRODUCED"
    elif n_lo_sig >= 2 or med_lo_prev >= 25.0:
        g1 = "PARTIAL"
    else:
        g1 = "FAILED"
    grades["P1"] = {"grade": g1, "n_areas_sig_pos": n_lo_sig, "median_unit_prev_pct": med_lo_prev}

    # P2: LO feedforward latency gradient
    l_v1 = ht["LO_unit_median_onset_ms"]["V1"]["mean"]
    l_v4 = ht["LO_unit_median_onset_ms"]["V4"]["mean"]
    l_pfc = ht["LO_unit_median_onset_ms"]["PFC"]["mean"]
    lo_sl = ht["LO_slope_seed_inf"]
    ordered_ff = (l_v1 is not None and l_v4 is not None and l_pfc is not None and l_v1 < l_v4 < l_pfc)
    if ordered_ff and lo_sl is not None and lo_sl["mean"] > 0 and lo_sl["exact_sign_flip_p_two_sided"] < 0.05 and l_v1 <= 150.0:
        g2 = "REPRODUCED"
    elif lo_sl is not None and lo_sl["mean"] > 0:
        g2 = "PARTIAL"
    elif lo_sl is None:
        g2 = "INCONCLUSIVE"
    else:
        g2 = "FAILED"
    grades["P2"] = {"grade": g2, "onsets_ms": {"V1": l_v1, "V4": l_v4, "PFC": l_pfc}, "slope": lo_sl["mean"] if lo_sl else None}

    # P3: LO V1 superficial (L2/3 = S) enrichment
    s_m = ar["V1"]["laminar_contrasts"]["LO_S_minus_M"]
    s_d = ar["V1"]["laminar_contrasts"]["LO_S_minus_D"]
    if s_m["mean"] > 0 and s_d["mean"] > 0 and s_m["exact_sign_flip_p_two_sided"] < 0.05 and s_d["exact_sign_flip_p_two_sided"] < 0.05:
        g3 = "REPRODUCED"
    elif s_m["mean"] > 0 and s_d["mean"] > 0:
        g3 = "PARTIAL"
    else:
        g3 = "FAILED"
    grades["P3"] = {"grade": g3, "V1_S_minus_M_hz": s_m["mean"], "V1_S_minus_D_hz": s_d["mean"]}

    # P4: LO context-probability independence (NOT universal inverse scaling)
    inv_sig = {a: (ps[a]["diff_12.5_minus_100"]["mean"] > 0 and ps[a]["diff_12.5_minus_100"]["exact_sign_flip_p_two_sided"] < 0.05) for a in AREAS}
    n_inv = sum(inv_sig.values())
    if not inv_sig["V1"] and n_inv <= 1:
        g4 = "REPRODUCED"
    elif n_inv == 3:
        g4 = "FAILED"
    else:
        g4 = "PARTIAL"
    grades["P4"] = {"grade": g4, "inverse_scaling_sig_by_area": inv_sig}

    # P5: GO anatomical restriction (present in PFC, absent/near-zero in V1)
    pfc_go = ar["PFC"]["E"]["GO"]["raw_hz"]["mean"]
    v1_go = ar["V1"]["E"]["GO"]["raw_hz"]["mean"]
    pfc_sig = ar["PFC"]["E"]["GO"]["pop_cluster_perm"]["sig"]
    v1_sig = ar["V1"]["E"]["GO"]["pop_cluster_perm"]["sig"]
    ratio_v1_pfc = abs(v1_go) / max(abs(pfc_go), 1e-6)
    if pfc_sig and pfc_go > 0 and (not v1_sig) and ratio_v1_pfc < 0.15:
        g5 = "REPRODUCED"
    elif pfc_sig and pfc_go > abs(v1_go):
        g5 = "PARTIAL"
    else:
        g5 = "FAILED"
    grades["P5"] = {"grade": g5, "PFC_GO_hz": pfc_go, "V1_GO_hz": v1_go, "V1_sig": v1_sig, "ratio_V1_to_PFC": ratio_v1_pfc}

    # P6: GO single-unit sparsity (median 2-20% and <= 0.35 * LO_prev)
    # Hardened: NEVER grade REPRODUCED while population GO (P5) is unestablished.
    go_prevs = [ar[a]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"] for a in AREAS]
    med_go_prev = float(np.median(go_prevs))
    prev_ratio = med_go_prev / max(med_lo_prev, 1e-6)
    p6_note = None
    if g5 == "FAILED":
        g6 = "FAILED"
        p6_note = "unestablished_population_go"
    elif 2.0 <= med_go_prev <= 20.0 and prev_ratio <= 0.35:
        g6 = "REPRODUCED"
    elif (20.0 < med_go_prev <= 35.0) or (0.0 < med_go_prev < 2.0 and pfc_go > 0):
        g6 = "PARTIAL"
    else:
        g6 = "FAILED"
    grades["P6"] = {
        "grade": g6,
        "median_go_prev_pct": med_go_prev,
        "go_over_lo_prev_ratio": prev_ratio,
        **({"note": p6_note} if p6_note else {}),
    }

    # P7: GO non-FF / feedback timing & interaction
    inter = ht["interaction_LO_minus_GO_slope"]
    go_sl = ht["GO_slope_seed_inf"]
    xg_m_pfc = ar["PFC"]["laminar_contrasts"]["GO_XG_minus_M"]["mean"]
    p7_note = None
    if g5 == "FAILED":
        g7 = "INCONCLUSIVE"
        p7_note = "unestablished_population_go"
    elif (
        inter is not None and inter["mean"] > 0 and inter["exact_sign_flip_p_two_sided"] < 0.05
        and go_sl is not None and go_sl["mean"] <= 0.0
        and xg_m_pfc > 0.0
    ):
        g7 = "REPRODUCED"
    elif go_sl is not None and go_sl["mean"] > 0 and go_sl["exact_sign_flip_p_two_sided"] < 0.05:
        g7 = "FAILED"
    elif (inter is not None and inter["mean"] > 0) or xg_m_pfc > 0.0:
        g7 = "PARTIAL"
    else:
        g7 = "INCONCLUSIVE"
    grades["P7"] = {
        "grade": g7,
        "GO_slope": go_sl["mean"] if go_sl else None,
        "interaction_LO_minus_GO": inter["mean"] if inter else None,
        "PFC_XG_minus_M_GO_hz": xg_m_pfc,
        **({"note": p7_note} if p7_note else {}),
    }

    # P8: Granger causality dissociation
    lo_gc_e = gc["LO"]["early_minus_base"]
    lo_gc_l = gc["LO"]["late_minus_base"]
    go_gc_e = gc["GO"]["early_minus_base"]
    go_gc_l = gc["GO"]["late_minus_base"]
    lo_ff_sig = (lo_gc_e["mean"] > 0 and lo_gc_e["exact_sign_flip_p_two_sided"] < 0.05) or (
        lo_gc_l["mean"] > 0 and lo_gc_l["exact_sign_flip_p_two_sided"] < 0.05
    )
    diff_e = gc["LO_minus_GO_early_delta"]
    diff_l = gc["LO_minus_GO_late_delta"]
    go_non_ff = (go_gc_e["mean"] <= 0.0 or go_gc_l["mean"] <= 0.0)
    if lo_ff_sig and go_non_ff:
        g8 = "REPRODUCED"
    elif (diff_e["mean"] > 0 and diff_e["exact_sign_flip_p_two_sided"] < 0.05) or (
        diff_l["mean"] > 0 and diff_l["exact_sign_flip_p_two_sided"] < 0.05
    ):
        g8 = "PARTIAL"
    else:
        g8 = "FAILED"
    grades["P8"] = {
        "grade": g8,
        "LO_delta_early": lo_gc_e["mean"],
        "LO_delta_late": lo_gc_l["mean"],
        "GO_delta_early": go_gc_e["mean"],
        "GO_delta_late": go_gc_l["mean"],
    }

    # P9: E vs I cell-type recruitment dissociation
    # Hardened: require positive significant LO in PV/SST AND established PFC E GO before ratio grading.
    pv_lo_sig = all(ar[a]["PV"]["LO"]["raw_hz"]["mean"] > 0 and ar[a]["PV"]["LO"]["pop_cluster_perm"]["sig"] for a in AREAS)
    sst_lo_sig = all(ar[a]["SST"]["LO"]["raw_hz"]["mean"] > 0 and ar[a]["SST"]["LO"]["pop_cluster_perm"]["sig"] for a in AREAS)
    pfc_e_go_raw = float(ar["PFC"]["E"]["GO"]["raw_hz"]["mean"])
    pfc_pv_go_raw = float(ar["PFC"]["PV"]["GO"]["raw_hz"]["mean"])
    pfc_sst_go_raw = float(ar["PFC"]["SST"]["GO"]["raw_hz"]["mean"])
    pfc_e_go = max(abs(pfc_e_go_raw), 1e-6)
    pv_ratio = abs(pfc_pv_go_raw) / pfc_e_go
    sst_ratio = abs(pfc_sst_go_raw) / pfc_e_go
    pv_go_sig = ar["PFC"]["PV"]["GO"]["pop_cluster_perm"]["sig"]
    sst_go_sig = ar["PFC"]["SST"]["GO"]["pop_cluster_perm"]["sig"]
    p9_note = None
    if g5 == "FAILED":
        g9 = "INCONCLUSIVE"
        p9_note = "unestablished_pfc_e_go"
    elif not (pv_lo_sig and sst_lo_sig):
        g9 = "INCONCLUSIVE"
        p9_note = "unestablished_interneuron_lo"
    elif (not pv_go_sig) and (not sst_go_sig) and pv_ratio < 0.25 and sst_ratio < 0.25:
        g9 = "REPRODUCED"
    elif max(pv_ratio, sst_ratio) < 0.50:
        g9 = "PARTIAL"
    else:
        g9 = "FAILED"
    grades["P9"] = {
        "grade": g9,
        "PFC_E_GO_raw_hz": pfc_e_go_raw,
        "PFC_PV_GO_raw_hz": pfc_pv_go_raw,
        "PFC_SST_GO_raw_hz": pfc_sst_go_raw,
        "PFC_PV_GO_over_E_GO": pv_ratio,
        "PFC_SST_GO_over_E_GO": sst_ratio,
        "PFC_PV_GO_sig": pv_go_sig,
        "PFC_SST_GO_sig": sst_go_sig,
        "PV_LO_sig_all_areas": pv_lo_sig,
        "SST_LO_sig_all_areas": sst_lo_sig,
        **({"note": p9_note} if p9_note else {}),
    }

    # P10: Early-vs-late GO adaptation (descriptive / inconclusive unless localized)
    grades["P10"] = {
        "grade": "INCONCLUSIVE",
        "note": "Descriptive trial-by-trial check matching ED Fig. 10 (early GO varied across areas empirically).",
        "first5_minus_rem_mean_hz": {
            a: (res["early_vs_late_go"][a]["first5_minus_rem"]["mean"] if res["early_vs_late_go"][a]["first5_minus_rem"] else None)
            for a in AREAS
        },
    }
    return grades
