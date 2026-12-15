"""Dual-protocol GLO registry and Westerberg-Xiong (2025) statistical helpers.

Supports both:
  - westerberg_xiong_500ms: exact 500 ms grating + 500 ms blank (4,500 ms total)
  - canonical_531ms: canonical 531 ms grating + 500 ms blank (4,624 ms total, Ruling S1)

Strictly omission-free: never modifies jomission/paradigm/spec.py or conditions.py
and explicitly bans STIMULUS_OMITTED / 'X' tokens in all GLO streams.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from jomission.paradigm.conditions import STIMULUS_OMITTED
from jomission.paradigm.spec import SLOT_DURATION_MS, SLOT_ONSET_MS


@dataclass(frozen=True)
class GloProtocolConfig:
    name: str
    fx_ms: float
    p_ms: float
    d_ms: float
    total_trial_ms: float
    onset_interval_ms: float
    grating_a_deg: float
    grating_b_deg: float
    contrast: float
    tf_hz: float
    supported_controls: tuple[str, ...]
    default_control: str


GLO_PROTOCOLS: dict[str, GloProtocolConfig] = {
    "westerberg_xiong_500ms": GloProtocolConfig(
        name="westerberg_xiong_500ms",
        fx_ms=500.0,
        p_ms=500.0,
        d_ms=500.0,
        total_trial_ms=4500.0,
        onset_interval_ms=1000.0,
        grating_a_deg=45.0,
        grating_b_deg=135.0,
        contrast=0.8,
        tf_hz=2.0,
        supported_controls=("xxxx_yyyy_50_50", "RRRR"),
        default_control="xxxx_yyyy_50_50",
    ),
    "canonical_531ms": GloProtocolConfig(
        name="canonical_531ms",
        fx_ms=float(SLOT_DURATION_MS["fx"]),
        p_ms=float(SLOT_DURATION_MS["p1"]),
        d_ms=float(SLOT_DURATION_MS["d1"]),
        total_trial_ms=float(SLOT_ONSET_MS["d4"] + SLOT_DURATION_MS["d4"] - SLOT_ONSET_MS["fx"]),
        onset_interval_ms=float(SLOT_ONSET_MS["p2"] - SLOT_ONSET_MS["p1"]),
        grating_a_deg=45.0,
        grating_b_deg=135.0,
        contrast=0.8,
        tf_hz=2.0,
        supported_controls=("xxxx_yyyy_50_50", "RRRR"),
        default_control="xxxx_yyyy_50_50",
    ),
}


def assert_omission_free(sequences: list[tuple[str, ...]] | tuple[tuple[str, ...], ...]) -> None:
    """Enforce OGLO firewall: zero omission tokens allowed in any GLO stream."""
    for seq in sequences:
        for tok in seq:
            if tok in ("X", STIMULUS_OMITTED) or tok not in ("A", "B"):
                raise RuntimeError(f"OMISSION FIREWALL VIOLATION or invalid GLO token: {tok!r} in {seq!r}")


def get_glo_slot_durations(protocol_name: str) -> dict[str, float]:
    if protocol_name not in GLO_PROTOCOLS:
        raise ValueError(f"Unknown GLO protocol {protocol_name!r}; expected one of {tuple(GLO_PROTOCOLS)}")
    cfg = GLO_PROTOCOLS[protocol_name]
    return {
        "fx": cfg.fx_ms,
        "p1": cfg.p_ms,
        "d1": cfg.d_ms,
        "p2": cfg.p_ms,
        "d2": cfg.d_ms,
        "p3": cfg.p_ms,
        "d3": cfg.d_ms,
        "p4": cfg.p_ms,
        "d4": cfg.d_ms,
    }


def generate_glo_block_sequences(
    block_type: str,
    n_trials: int,
    *,
    seed: int,
    std_seq: tuple[str, str, str, str] = ("A", "A", "A", "B"),
    odd_seq: tuple[str, str, str, str] = ("A", "A", "A", "A"),
    lo_prob: float = 0.80,
) -> list[tuple[str, str, str, str]]:
    """Generate omission-free GLO trial sequences for habituation, main, or control blocks."""
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")
    rng = np.random.default_rng(int(seed))
    seqs: list[tuple[str, str, str, str]] = []
    if block_type == "habituation":
        seqs = [std_seq for _ in range(int(n_trials))]
    elif block_type == "main":
        for _ in range(int(n_trials)):
            seqs.append(std_seq if rng.random() < float(lo_prob) else odd_seq)
    elif block_type == "xxxx_yyyy_50_50":
        for _ in range(int(n_trials)):
            seqs.append(("A", "A", "A", "A") if rng.random() < 0.5 else ("B", "B", "B", "B"))
    elif block_type == "RRRR":
        for _ in range(int(n_trials)):
            seqs.append(tuple("A" if rng.random() < 0.5 else "B" for _ in range(4)))  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unknown block_type: {block_type!r}")
    assert_omission_free(seqs)
    return seqs


def cluster_permutation_test_1d(
    main_traces: np.ndarray,
    ctrl_traces: np.ndarray,
    *,
    alpha_cluster: float = 0.05,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """1D nonparametric cluster-based permutation test (two-sided paired/unit-level) on (N_units, T)."""
    a = np.asarray(main_traces, dtype=np.float64)
    b = np.asarray(ctrl_traces, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays (N, T), got {a.shape} and {b.shape}")
    diff = a - b
    n_units, n_t = diff.shape
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha_cluster, df=max(n_units - 1, 1)))

    def _t_and_clusters(d_arr: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
        mu = np.mean(d_arr, axis=0)
        sd = np.std(d_arr, axis=0, ddof=1)
        sem = np.maximum(sd / np.sqrt(max(n_units, 1)), 1e-12)
        t_vals = mu / sem
        clusters: list[tuple[int, int, float]] = []
        for sign in (1.0, -1.0):
            mask = (sign * t_vals) > t_crit
            i = 0
            while i < n_t:
                if mask[i]:
                    j = i
                    while j + 1 < n_t and mask[j + 1]:
                        j += 1
                    clusters.append((i, j + 1, float(np.sum(t_vals[i : j + 1]))))
                    i = j + 1
                else:
                    i += 1
        return t_vals, clusters

    t_obs, obs_clusters = _t_and_clusters(diff)
    rng = np.random.default_rng(int(seed))
    max_abs_null = np.zeros(int(n_perm), dtype=np.float64)
    for pi in range(int(n_perm)):
        signs = rng.choice((-1.0, 1.0), size=(n_units, 1))
        _, c_perm = _t_and_clusters(diff * signs)
        max_abs_null[pi] = max((abs(c[2]) for c in c_perm), default=0.0)

    sig_mask = np.zeros(n_t, dtype=bool)
    sig_clusters = []
    for s_idx, e_idx, c_mass in obs_clusters:
        p_c = float((1 + np.sum(max_abs_null >= abs(c_mass))) / (1 + int(n_perm)))
        if p_c < 0.05:
            sig_mask[s_idx:e_idx] = True
            sig_clusters.append({"start_idx": int(s_idx), "end_idx": int(e_idx), "mass": float(c_mass), "p": p_c})

    return {
        "t_obs": t_obs.tolist(),
        "sig_mask": sig_mask,
        "sig_clusters": sig_clusters,
        "any_significant": bool(np.any(sig_mask)),
    }


def extract_onset_latency_ms(
    main_unit_trials: np.ndarray,
    ctrl_unit_trials: np.ndarray,
    *,
    dt_ms: float = 1.0,
    min_contiguous_ms: float = 10.0,
    alpha: float = 0.05,
) -> float | None:
    """First contiguous significant cluster > min_contiguous_ms (Westerberg-Xiong Methods)."""
    a = np.asarray(main_unit_trials, dtype=np.float64)
    b = np.asarray(ctrl_unit_trials, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected 2D (n_trials, T) arrays with same T, got {a.shape}, {b.shape}")
    _, p_vals = stats.ttest_ind(a, b, axis=0, equal_var=False)
    sig = np.isfinite(p_vals) & (p_vals < float(alpha))
    min_bins = int(math.ceil(float(min_contiguous_ms) / float(dt_ms)))
    run = 0
    for i, flag in enumerate(sig):
        if flag:
            run += 1
            if run >= min_bins:
                return float((i - run + 1) * float(dt_ms))
        else:
            run = 0
    return None
