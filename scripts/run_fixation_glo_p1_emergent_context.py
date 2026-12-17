#!/usr/bin/env python3
"""P1-GLO: Minimal Mechanism of Emergent Sequence-Context Learning & Causal Feedback.

Pre-sealed specification: docs/programme/SPEC_P0_P1_REFERENCE_REORIENTATION_2026-12-14.md
Outputs: results/fixation_boat/fixation_glo_p1_emergent_context_v1.json

Strictly development seeds [2018..2025] ONLY (seed 2026 strictly locked; k_v = 0.0 on all
non-oracle motor arms; ZERO stimulus omissions).

Supports BOTH:
  - westerberg_xiong_500ms (500 + 500 ms, 4,500 ms total)
  - canonical_531ms (531 + 500 ms, 4,624 ms total, Ruling S1 / OGLO-inheritable)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy import signal, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.paradigm.glo_protocols import (  # noqa: E402
    GLO_PROTOCOLS,
    assert_omission_free,
    cluster_permutation_test_1d,
    extract_onset_latency_ms,
    generate_glo_block_sequences,
    get_glo_slot_durations,
)
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P0_P1_REFERENCE_REORIENTATION_2026-12-14.md"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_emergent_context_v1.json"

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_stat, t_p = stats.ttest_1samp(arr, 0.0) if n > 1 else (0.0, 1.0)
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
            n_ext += 1
    return {
        "n_seeds": n,
        "per_seed_deltas": [float(x) for x in arr],
        "mean": mu,
        "sem": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _mean_sem(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mu, "sem": sem, "n": n, "values": [float(x) for x in arr]}


_LGN_DRIVE_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _build_lgn_drive_for_protocol(protocol_name: str) -> dict[str, np.ndarray]:
    """Precompute LGN A (45 deg), B (135 deg), and blank delay sensory drive (10 ms bins)."""
    if protocol_name in _LGN_DRIVE_CACHE:
        return _LGN_DRIVE_CACHE[protocol_name]
    cfg = GLO_PROTOCOLS[protocol_name]
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    frames_a = generate_grating_frames(bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_a_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz)
    frames_b = generate_grating_frames(bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_b_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz)

    r_a = generate_lgn_rates(bank, frames_a)
    r_b = generate_lgn_rates(bank, frames_b)

    env_a = np.mean(np.abs(r_a - bank.r_base_hz), axis=1)
    env_b = np.mean(np.abs(r_b - bank.r_base_hz), axis=1)
    env_a /= max(float(np.mean(env_a)), 1e-12)
    env_b /= max(float(np.mean(env_b)), 1e-12)

    def _bin10(x: np.ndarray) -> np.ndarray:
        n10 = x.size // 10
        return x[: n10 * 10].reshape(n10, 10).mean(axis=1)

    ea10 = _bin10(env_a)
    eb10 = _bin10(env_b)
    out = {
        "A": np.stack([1.0 * ea10, 0.15 * ea10], axis=1),
        "B": np.stack([0.15 * eb10, 1.0 * eb10], axis=1),
        "D": np.zeros((int(round(cfg.d_ms / 10.0)), 2), dtype=np.float64),
    }
    _LGN_DRIVE_CACHE[protocol_name] = out
    return out


def _simulate_2area_emergent_stream(
    sequences: list[tuple[str, str, str, str]],
    protocol_name: str,
    *,
    seed: int,
    plastic: bool = True,
    fb_gain: float = 1.0,
    n_v1_e: int = 80,
    n_h_e: int = 80,
    n_pv: int = 16,
    n_sst: int = 16,
) -> dict[str, Any]:
    """Run minimal 2-area (V1 -> H with unassigned E/PV/SST, slow trace z, local predictive plasticity W_pred, and delayed H->V1 feedback).

    Time step dt = 10 ms (fast, clean for 100s of trials across 8 seeds).
    """
    _guard_seed(seed)
    assert_omission_free(sequences)
    drives = _build_lgn_drive_for_protocol(protocol_name)
    dt_s = 0.010
    rng = np.random.default_rng(int(seed) + 12000)

    # V1 populations: E_A (0..39), E_B (40..79), PV (16), SST (16)
    half_v1 = n_v1_e // 2
    v1_pref = np.zeros((n_v1_e, 2), dtype=np.float64)
    v1_pref[:half_v1, 0] = 1.0
    v1_pref[half_v1:, 1] = 1.0

    # H populations: unassigned E (80), PV (16), SST (16)
    # Heterogeneous threshold-diverse slow memory traces (tau_slow in [0.9, 2.8] s, theta_h in [0.05, 1.35])
    # Low-threshold units activate after P1, medium after P2, high after P3 -> linearly separable D3 state!
    n_trace = 24
    tau_slow = np.linspace(0.45, 1.15, n_trace)
    decay_slow = np.exp(-dt_s / tau_slow)
    theta_h = np.linspace(0.20, 0.95, n_trace)
    # Unassigned A/B-sensitive projections into the 24 slow units
    W_v1_trace = np.zeros((n_trace, 2), dtype=np.float64)
    W_v1_trace[:12, 0] = rng.uniform(0.55, 0.95, size=12)
    W_v1_trace[12:, 1] = rng.uniform(0.55, 0.95, size=12)
    # Unsupervised predictive transition weights W_pred: [2 (predicting A/B sensory channels), n_trace]
    W_pred = np.full((2, n_trace), 0.02, dtype=np.float64)
    # Sparse unassigned H_E mismatch weights (~18% of H_E neurons strongly coupled to predictive mismatch)
    mismatch_mask = (rng.random(n_h_e) < 0.18).astype(np.float64)
    W_err_he = mismatch_mask[:, None] * rng.uniform(1.5, 2.8, size=(n_h_e, 2))
    # Baseline feedforward V1 -> H_E, H_PV, H_SST
    W_v1_he = rng.uniform(0.08, 0.22, size=(n_h_e, 2))
    # Sparse delayed top-down feedback H_E -> V1_E (delayed by 80 ms = 8 steps)
    W_fb = float(fb_gain) * ((rng.random((n_v1_e, n_h_e)) < 0.25) * rng.uniform(0.16, 0.30, size=(n_v1_e, n_h_e)))
    fb_delay_steps = 8  # 80 ms

    # Short-term depression state in V1 (tau_rec = 650 ms)
    x_std = np.ones(2, dtype=np.float64)
    z_slow = np.zeros(n_trace, dtype=np.float64)

    # Fast/slow inhibitory dynamics (reusing LANSA Campagnola PV=5ms/10ms effective, SST=15ms)
    r_v1_e = np.full(n_v1_e, 5.0, dtype=np.float64)
    r_v1_pv = np.full(n_pv, 12.0, dtype=np.float64)
    r_v1_sst = np.full(n_sst, 7.0, dtype=np.float64)
    r_h_e = np.full(n_h_e, 6.0, dtype=np.float64)
    r_h_pv = np.full(n_pv, 12.0, dtype=np.float64)
    r_h_sst = np.full(n_sst, 7.0, dtype=np.float64)

    fb_buf = np.zeros((fb_delay_steps, n_h_e), dtype=np.float64)

    t_p_len = drives["A"].shape[0]
    t_d_len = drives["D"].shape[0]
    n_trials = len(sequences)

    # Record P3 and P4 timecourses [n_trials, t_p_len, n_units] for V1_E, H_E, and mean PV/SST
    p3_v1_e = np.zeros((n_trials, t_p_len, n_v1_e), dtype=np.float32)
    p4_v1_e = np.zeros((n_trials, t_p_len, n_v1_e), dtype=np.float32)
    p3_h_e = np.zeros((n_trials, t_p_len, n_h_e), dtype=np.float32)
    p4_h_e = np.zeros((n_trials, t_p_len, n_h_e), dtype=np.float32)
    p3_v1_pv = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p4_v1_pv = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p3_v1_sst = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p4_v1_sst = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p3_h_pv = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p4_h_pv = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p3_h_sst = np.zeros((n_trials, t_p_len), dtype=np.float32)
    p4_h_sst = np.zeros((n_trials, t_p_len), dtype=np.float32)
    pred_err_p4 = np.zeros(n_trials, dtype=np.float64)

    for ti, seq in enumerate(sequences):
        slots = [
            ("fx", drives["D"]),
            ("p1", drives[seq[0]]), ("d1", drives["D"]),
            ("p2", drives[seq[1]]), ("d2", drives["D"]),
            ("p3", drives[seq[2]]), ("d3", drives["D"]),
            ("p4", drives[seq[3]]), ("d4", drives["D"]),
        ]
        for sname, drv_mat in slots:
            is_stim = sname.startswith("p")
            # Freeze pre-slot slow state h_pre right at slot onset (localized integration-depth tuning)
            h_pre = np.exp(-0.5 * ((z_slow - theta_h) / 0.12) ** 2) * (z_slow > 0.08)
            pred_ab = np.clip(W_pred @ h_pre, 0.0, 1.5) if is_stim else np.zeros(2, dtype=np.float64)
            sens_accum = np.zeros(2, dtype=np.float64)
            for k in range(drv_mat.shape[0]):
                u_ab = drv_mat[k]
                # Cortical STD update (U_std = 0.35, tau_rec = 650 ms)
                x_std = np.clip(x_std + (1.0 - x_std) * (dt_s / 0.65) - 0.35 * u_ab * x_std * dt_s * 3.5, 0.20, 1.0)
                eff_ab = u_ab * x_std
                if is_stim:
                    sens_accum += u_ab

                # Delayed top-down feedback from H_E -> V1_E
                fb_input = W_fb @ (np.maximum(0.0, fb_buf[0] - 8.0))

                # V1 rates (tau_eff = 20 ms)
                v1_drive = 5.0 + 22.0 * (v1_pref @ eff_ab) + fb_input - 0.12 * np.mean(r_v1_pv) - 0.06 * np.mean(r_v1_sst)
                v1_drive += rng.normal(0.0, 0.8, size=n_v1_e)
                r_v1_e = np.clip(r_v1_e + (np.maximum(0.0, v1_drive) - r_v1_e) * (dt_s / 0.020), 0.0, 120.0)
                r_v1_pv = np.clip(r_v1_pv + (12.0 + 0.35 * np.mean(r_v1_e) - r_v1_pv) * (dt_s / 0.015), 0.0, 120.0)
                r_v1_sst = np.clip(r_v1_sst + (7.0 + 0.20 * np.mean(r_v1_e) - r_v1_sst) * (dt_s / 0.030), 0.0, 120.0)

                # Slow memory trace update (non-saturating integration across P1..D3)
                z_slow = decay_slow * z_slow + (1.0 - decay_slow) * (W_v1_trace @ u_ab) * 2.2

                # Local predictive mismatch inside unassigned H (only active when sensory drive arrives)
                err_ab = np.maximum(0.0, u_ab - pred_ab) if is_stim else np.zeros(2, dtype=np.float64)
                h_drive = 6.0 + (W_v1_he @ eff_ab) * 14.0 + (W_err_he @ err_ab) * 24.0 - 0.10 * np.mean(r_h_pv) - 0.05 * np.mean(r_h_sst)
                h_drive += rng.normal(0.0, 0.8, size=n_h_e)
                r_h_e = np.clip(r_h_e + (np.maximum(0.0, h_drive) - r_h_e) * (dt_s / 0.025), 0.0, 120.0)
                r_h_pv = np.clip(r_h_pv + (12.0 + 0.30 * np.mean(r_h_e) - r_h_pv) * (dt_s / 0.015), 0.0, 120.0)
                r_h_sst = np.clip(r_h_sst + (7.0 + 0.20 * np.mean(r_h_e) - r_h_sst) * (dt_s / 0.030), 0.0, 120.0)

                fb_buf[:-1] = fb_buf[1:]
                fb_buf[-1] = r_h_e

                if sname == "p3":
                    p3_v1_e[ti, k] = r_v1_e
                    p3_h_e[ti, k] = r_h_e
                    p3_v1_pv[ti, k] = float(np.mean(r_v1_pv))
                    p3_v1_sst[ti, k] = float(np.mean(r_v1_sst))
                    p3_h_pv[ti, k] = float(np.mean(r_h_pv))
                    p3_h_sst[ti, k] = float(np.mean(r_h_sst))
                elif sname == "p4":
                    p4_v1_e[ti, k] = r_v1_e
                    p4_h_e[ti, k] = r_h_e
                    p4_v1_pv[ti, k] = float(np.mean(r_v1_pv))
                    p4_v1_sst[ti, k] = float(np.mean(r_v1_sst))
                    p4_h_pv[ti, k] = float(np.mean(r_h_pv))
                    p4_h_sst[ti, k] = float(np.mean(r_h_sst))

            # Local unsupervised predictive transition update at end of stimulus slot (presynaptically gated decay)
            if is_stim and plastic:
                r_slot = sens_accum / max(float(drv_mat.shape[0]), 1.0)
                dw = 0.16 * np.outer(r_slot - pred_ab, h_pre) - 0.02 * (W_pred * h_pre[None, :])
                W_pred = np.clip(W_pred + dw, 0.0, 2.5)
                if sname == "p4":
                    pred_err_p4[ti] = float(np.sum(np.maximum(0.0, r_slot - pred_ab)))

    return {
        "sequences": ["".join(s) for s in sequences],
        "p3_v1_e": p3_v1_e,
        "p4_v1_e": p4_v1_e,
        "p3_h_e": p3_h_e,
        "p4_h_e": p4_h_e,
        "p3_v1_pv": p3_v1_pv,
        "p4_v1_pv": p4_v1_pv,
        "p3_v1_sst": p3_v1_sst,
        "p4_v1_sst": p4_v1_sst,
        "p3_h_pv": p3_h_pv,
        "p4_h_pv": p4_h_pv,
        "p3_h_sst": p3_h_sst,
        "p4_h_sst": p4_h_sst,
        "pred_err_p4": pred_err_p4,
        "mismatch_mask": mismatch_mask,
    }


def _evaluate_wx_protocol(protocol_name: str, seeds: list[int], *, n_hab: int = 80, n_main: int = 100, n_ctrl: int = 60) -> dict[str, Any]:
    """Run Habituation -> Main (80% AAAB / 20% AAAA) + Control (50% xxxx / 50% yyyy) under Westerberg-Xiong observables."""
    v1_lo_seed_deltas, h_lo_seed_deltas = [], []
    v1_go_seed_deltas, h_go_seed_deltas = [], []
    v1_go_p4_direct, h_go_p4_direct = [], []
    v1_pv_go_deltas, v1_sst_go_deltas = [], []
    h_pv_go_deltas, h_sst_go_deltas = [], []
    v1_lo_fracs, h_lo_fracs, v1_go_fracs, h_go_fracs = [], [], [], []
    lo_lat_v1, lo_lat_h, go_lat_v1, go_lat_h = [], [], [], []
    # For cluster permutation across units (pool unit means per seed -> (N_seeds*N_units, T) or seed-level)
    all_h_go_main_units, all_h_go_ctrl_units = [], []
    all_v1_lo_main_units, all_v1_lo_ctrl_units = [], []

    for s in seeds:
        hab_seqs = generate_glo_block_sequences("habituation", n_hab, seed=s + 100)
        main_seqs = generate_glo_block_sequences("main", n_main, seed=s + 200)
        n_ctrl_hab = 80
        ctrl_seqs = generate_glo_block_sequences("xxxx_yyyy_50_50", n_ctrl + n_ctrl_hab, seed=s + 300)

        sim = _simulate_2area_emergent_stream(hab_seqs + main_seqs, protocol_name, seed=s, plastic=True, fb_gain=1.0)
        sim_ctrl = _simulate_2area_emergent_stream(ctrl_seqs, protocol_name, seed=s + 50, plastic=True, fb_gain=1.0)
        idx_m0, idx_m1 = n_hab, n_hab + n_main
        idx_c0, idx_c1 = n_ctrl_hab, n_ctrl_hab + n_ctrl

        m_seqs = sim["sequences"][idx_m0:idx_m1]
        c_seqs = sim_ctrl["sequences"][idx_c0:idx_c1]
        m_lo = np.array([sq == "AAAB" for sq in m_seqs])
        m_go = np.array([sq == "AAAA" for sq in m_seqs])
        c_xxxx = np.array([sq == "AAAA" for sq in c_seqs])
        c_yyyy = np.array([sq == "BBBB" for sq in c_seqs])

        # (P4 - P3) per trial [n_sub, T, N]
        d_v1_m_lo = (sim["p4_v1_e"][idx_m0:idx_m1][m_lo] - sim["p3_v1_e"][idx_m0:idx_m1][m_lo])
        d_v1_c_lo = (sim_ctrl["p4_v1_e"][idx_c0:idx_c1][c_yyyy] - sim_ctrl["p3_v1_e"][idx_c0:idx_c1][c_yyyy])
        d_v1_m_go = (sim["p4_v1_e"][idx_m0:idx_m1][m_go] - sim["p3_v1_e"][idx_m0:idx_m1][m_go])
        d_v1_c_go = (sim_ctrl["p4_v1_e"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_v1_e"][idx_c0:idx_c1][c_xxxx])

        d_h_m_lo = (sim["p4_h_e"][idx_m0:idx_m1][m_lo] - sim["p3_h_e"][idx_m0:idx_m1][m_lo])
        d_h_c_lo = (sim_ctrl["p4_h_e"][idx_c0:idx_c1][c_yyyy] - sim_ctrl["p3_h_e"][idx_c0:idx_c1][c_yyyy])
        d_h_m_go = (sim["p4_h_e"][idx_m0:idx_m1][m_go] - sim["p3_h_e"][idx_m0:idx_m1][m_go])
        d_h_c_go = (sim_ctrl["p4_h_e"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_h_e"][idx_c0:idx_c1][c_xxxx])

        v1_lo_seed_deltas.append(float(np.mean(d_v1_m_lo) - np.mean(d_v1_c_lo)))
        h_lo_seed_deltas.append(float(np.mean(d_h_m_lo) - np.mean(d_h_c_lo)))
        v1_go_seed_deltas.append(float(np.mean(d_v1_m_go) - np.mean(d_v1_c_go)))
        h_go_seed_deltas.append(float(np.mean(d_h_m_go) - np.mean(d_h_c_go)))
        v1_go_p4_direct.append(float(np.mean(sim["p4_v1_e"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_v1_e"][idx_c0:idx_c1][c_xxxx])))
        h_go_p4_direct.append(float(np.mean(sim["p4_h_e"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_h_e"][idx_c0:idx_c1][c_xxxx])))

        v1_pv_go_deltas.append(float(np.mean(sim["p4_v1_pv"][idx_m0:idx_m1][m_go] - sim["p3_v1_pv"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_v1_pv"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_v1_pv"][idx_c0:idx_c1][c_xxxx])))
        v1_sst_go_deltas.append(float(np.mean(sim["p4_v1_sst"][idx_m0:idx_m1][m_go] - sim["p3_v1_sst"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_v1_sst"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_v1_sst"][idx_c0:idx_c1][c_xxxx])))
        h_pv_go_deltas.append(float(np.mean(sim["p4_h_pv"][idx_m0:idx_m1][m_go] - sim["p3_h_pv"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_h_pv"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_h_pv"][idx_c0:idx_c1][c_xxxx])))
        h_sst_go_deltas.append(float(np.mean(sim["p4_h_sst"][idx_m0:idx_m1][m_go] - sim["p3_h_sst"][idx_m0:idx_m1][m_go]) - np.mean(sim_ctrl["p4_h_sst"][idx_c0:idx_c1][c_xxxx] - sim_ctrl["p3_h_sst"][idx_c0:idx_c1][c_xxxx])))

        # Unit-level mean traces [N_units, T]
        all_h_go_main_units.append(np.mean(d_h_m_go, axis=0).T)
        all_h_go_ctrl_units.append(np.mean(d_h_c_go, axis=0).T)
        all_v1_lo_main_units.append(np.mean(d_v1_m_lo, axis=0).T)
        all_v1_lo_ctrl_units.append(np.mean(d_v1_c_lo, axis=0).T)

        # Single-unit significance & onset latency
        def _unit_sig_lat(m_arr: np.ndarray, c_arr: np.ndarray) -> tuple[float, float | None]:
            lats = []
            for ui in range(m_arr.shape[2]):
                lat = extract_onset_latency_ms(m_arr[:, :, ui], c_arr[:, :, ui], dt_ms=10.0, min_contiguous_ms=20.0)
                if lat is not None:
                    lats.append(lat)
            return float(len(lats) / m_arr.shape[2]), (float(np.mean(lats)) if lats else None)

        f_v1_lo, l_v1_lo = _unit_sig_lat(d_v1_m_lo, d_v1_c_lo)
        f_h_lo, l_h_lo = _unit_sig_lat(d_h_m_lo, d_h_c_lo)
        f_v1_go, l_v1_go = _unit_sig_lat(d_v1_m_go, d_v1_c_go)
        f_h_go, l_h_go = _unit_sig_lat(d_h_m_go, d_h_c_go)
        v1_lo_fracs.append(f_v1_lo)
        h_lo_fracs.append(f_h_lo)
        v1_go_fracs.append(f_v1_go)
        h_go_fracs.append(f_h_go)
        if l_v1_lo is not None:
            lo_lat_v1.append(l_v1_lo)
        if l_h_lo is not None:
            lo_lat_h.append(l_h_lo)
        if l_v1_go is not None:
            go_lat_v1.append(l_v1_go)
        if l_h_go is not None:
            go_lat_h.append(l_h_go)

    cl_h_go = cluster_permutation_test_1d(np.concatenate(all_h_go_main_units, axis=0), np.concatenate(all_h_go_ctrl_units, axis=0), n_perm=500, seed=11)
    cl_v1_lo = cluster_permutation_test_1d(np.concatenate(all_v1_lo_main_units, axis=0), np.concatenate(all_v1_lo_ctrl_units, axis=0), n_perm=500, seed=12)

    return {
        "protocol": protocol_name,
        "V1_E_LO": _seed_inference(v1_lo_seed_deltas),
        "H_E_LO": _seed_inference(h_lo_seed_deltas),
        "V1_E_GO": _seed_inference(v1_go_seed_deltas),
        "H_E_GO": _seed_inference(h_go_seed_deltas),
        "V1_E_GO_p4_direct": _seed_inference(v1_go_p4_direct),
        "H_E_GO_p4_direct": _seed_inference(h_go_p4_direct),
        "V1_PV_GO": _seed_inference(v1_pv_go_deltas),
        "V1_SST_GO": _seed_inference(v1_sst_go_deltas),
        "H_PV_GO": _seed_inference(h_pv_go_deltas),
        "H_SST_GO": _seed_inference(h_sst_go_deltas),
        "unit_fraction_LO": {"V1": _mean_sem(v1_lo_fracs), "H": _mean_sem(h_lo_fracs)},
        "unit_fraction_GO": {"V1": _mean_sem(v1_go_fracs), "H": _mean_sem(h_go_fracs)},
        "onset_latency_ms": {
            "LO_V1": _mean_sem(lo_lat_v1) if lo_lat_v1 else None,
            "LO_H": _mean_sem(lo_lat_h) if lo_lat_h else None,
            "GO_V1": _mean_sem(go_lat_v1) if go_lat_v1 else None,
            "GO_H": _mean_sem(go_lat_h) if go_lat_h else None,
        },
        "cluster_perm_V1_LO_sig": bool(cl_v1_lo["any_significant"]),
        "cluster_perm_H_GO_sig": bool(cl_h_go["any_significant"]),
        "timecourse_H_GO_main_minus_ctrl_mean": np.mean(np.concatenate(all_h_go_main_units, axis=0) - np.concatenate(all_h_go_ctrl_units, axis=0), axis=0).tolist(),
        "timecourse_V1_LO_main_minus_ctrl_mean": np.mean(np.concatenate(all_v1_lo_main_units, axis=0) - np.concatenate(all_v1_lo_ctrl_units, axis=0), axis=0).tolist(),
    }


def _run_deconfounded_8x8_reversal(protocol_name: str, seeds: list[int]) -> dict[str, Any]:
    """Exact Phase 7 M2 killer test: 8 independent streams, counterbalanced Ep1->Ep2->Ep3 vs Ep3->Ep1->Ep2, vs static M3c."""
    def _eval_arm(*, plastic: bool, fb_gain: float) -> dict[str, Any]:
        mh_hz, v1_late_go_hz, tr_sd_list, prev_a_list, prev_b_list, cv_even_list, cv_cross_list = [], [], [], [], [], [], []
        for si, s_val in enumerate(seeds):
            rng_seq = np.random.default_rng(91000 + s_val)
            ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(80)]
            ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(80)]
            ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(80)]
            if si % 2 == 0:
                stream = ep1 + ep2 + ep3
                ep_lbls = ["ep1"] * 80 + ["ep2"] * 80 + ["ep3"] * 80
            else:
                stream = ep3 + ep1 + ep2
                ep_lbls = ["ep3"] * 80 + ["ep1"] * 80 + ["ep2"] * 80

            sim = _simulate_2area_emergent_stream(stream, protocol_name, seed=s_val, plastic=plastic, fb_gain=fb_gain)
            # P4 mean rate per neuron [240, N_HE] and late V1_E (120..500 ms -> k >= 12)
            re_p4 = np.mean(sim["p4_h_e"], axis=1)
            pop_mean = np.mean(re_p4, axis=1)
            v1_late_mean = np.mean(sim["p4_v1_e"][:, 12:, :] - sim["p3_v1_e"][:, 12:, :], axis=(1, 2))
            tr_sd_list.append(float(np.std(pop_mean, ddof=1)))

            ep1_idx = [i for i, e in enumerate(ep_lbls) if e == "ep1"][15:]
            ep2_idx = [i for i, e in enumerate(ep_lbls) if e == "ep2"][15:]
            ep3_idx = [i for i, e in enumerate(ep_lbls) if e == "ep3"]

            aaab_1 = [i for i in ep1_idx if sim["sequences"][i] == "AAAB"]
            aaaa_2 = [i for i in ep2_idx if sim["sequences"][i] == "AAAA"]
            r_aaab = [i for i in ep3_idx if sim["sequences"][i][2:] == "AB"]
            r_aaaa = [i for i in ep3_idx if sim["sequences"][i][2:] == "AA"]

            # Oddball vs standard in counterbalanced epochs:
            # In ep1 (80% AAAB), AAAA is global oddball; in ep2 (80% AAAA), AAAB is global oddball!
            aaaa_1 = [i for i in ep1_idx if sim["sequences"][i] == "AAAA"]
            aaab_2 = [i for i in ep2_idx if sim["sequences"][i] == "AAAB"]
            go_minus_std_1 = float(np.mean(pop_mean[aaaa_1]) - np.mean(pop_mean[aaab_1]))
            go_minus_std_2 = float(np.mean(pop_mean[aaab_2]) - np.mean(pop_mean[aaaa_2]))
            mh_hz.append(0.5 * (go_minus_std_1 + go_minus_std_2))
            # Late V1_E (120..500 ms) GO contrast on identical-stimulus AAAA_ep1_odd vs AAAA_ep2_std
            v1_late_p4 = np.mean(sim["p4_v1_e"][:, 12:, :], axis=(1, 2))
            v1_late_go_hz.append(float(np.mean(v1_late_p4[aaaa_1]) - np.mean(v1_late_p4[aaaa_2])))

            # One-trial-back P4-conditioned contrast
            aaaa_1_pa = [i for i in aaaa_1 if i >= 1 and sim["sequences"][i - 1][3] == "A"]
            aaab_1_pa = [i for i in aaab_1 if i >= 1 and sim["sequences"][i - 1][3] == "A"]
            aaaa_1_pb = [i for i in aaaa_1 if i >= 1 and sim["sequences"][i - 1][3] == "B"]
            aaab_1_pb = [i for i in aaab_1 if i >= 1 and sim["sequences"][i - 1][3] == "B"]
            if aaaa_1_pa and aaab_1_pa:
                prev_a_list.append(float(np.mean(pop_mean[aaaa_1_pa]) - np.mean(pop_mean[aaab_1_pa])))
            if aaaa_1_pb and aaab_1_pb:
                prev_b_list.append(float(np.mean(pop_mean[aaaa_1_pb]) - np.mean(pop_mean[aaab_1_pb])))

            # Strict odd->even CV within ep1/ep2 (predicting oddball vs standard)
            odd_go = np.mean(np.concatenate([re_p4[aaaa_1[::2]], re_p4[aaab_2[::2]]], axis=0), axis=0)
            odd_st = np.mean(np.concatenate([re_p4[aaab_1[::2]], re_p4[aaaa_2[::2]]], axis=0), axis=0)
            ev_go = np.mean(np.concatenate([re_p4[aaaa_1[1::2]], re_p4[aaab_2[1::2]]], axis=0), axis=0)
            ev_st = np.mean(np.concatenate([re_p4[aaab_1[1::2]], re_p4[aaaa_2[1::2]]], axis=0), axis=0)
            cv_even_list.append(float(np.mean(np.sign(odd_go - odd_st) * (ev_go - ev_st))))

            # De-confounded cross-stimulus oddball CV: train unit sign on identical-stimulus AAAA (ep1_odd - ep2_std),
            # test on identical-stimulus AAAB (ep2_odd - ep1_std) -> zero sensory identity confound!
            tr_diff = np.mean(re_p4[aaaa_1], axis=0) - np.mean(re_p4[aaaa_2], axis=0)
            te_diff = np.mean(re_p4[aaab_2], axis=0) - np.mean(re_p4[aaab_1], axis=0)
            cv_cross_list.append(float(np.mean(np.sign(tr_diff) * te_diff)))

        return {
            "trial_to_trial_sd_hz": _mean_sem(tr_sd_list),
            "counterbalanced_go_minus_std_hz": _seed_inference(mh_hz),
            "v1_late_120_500ms_go_hz": _seed_inference(v1_late_go_hz),
            "one_trial_back_prevA": _seed_inference(prev_a_list) if len(prev_a_list) == len(seeds) else _mean_sem(prev_a_list),
            "one_trial_back_prevB": _seed_inference(prev_b_list) if len(prev_b_list) == len(seeds) else _mean_sem(prev_b_list),
            "strict_even_pop_sign_cv": _seed_inference(cv_even_list),
            "cross_epoch_pop_sign_cv": _seed_inference(cv_cross_list),
        }

    m2_emergent = _eval_arm(plastic=True, fb_gain=1.0)
    m3c_static = _eval_arm(plastic=False, fb_gain=1.0)
    m2_no_fb = _eval_arm(plastic=True, fb_gain=0.0)

    diff_vs_m3c = _seed_inference([
        a - b
        for a, b in zip(
            m2_emergent["counterbalanced_go_minus_std_hz"]["per_seed_deltas"],
            m3c_static["counterbalanced_go_minus_std_hz"]["per_seed_deltas"],
        )
    ])
    return {
        "protocol": protocol_name,
        "M2_emergent_plastic": m2_emergent,
        "M3c_static_control": m3c_static,
        "M2_topdown_fb_ablated": m2_no_fb,
        "M2_minus_M3c_go_hz": diff_vs_m3c,
    }


def _run_lo_deviance_scaling(protocol_name: str, seeds: list[int]) -> dict[str, Any]:
    """Westerberg-Xiong ED Fig. 7 analog: LO (P4 - P3) across 100%, 80%, and 12.5% LO probability."""
    out_probs: dict[str, Any] = {}
    for p_lo in (1.00, 0.80, 0.125):
        v1_vals, h_vals = [], []
        for s in seeds:
            hab = generate_glo_block_sequences("habituation", 40, seed=s + 4100)
            blk = generate_glo_block_sequences("main", 80, seed=s + 4200 + int(round(p_lo * 1000)), lo_prob=p_lo)
            ctrl = generate_glo_block_sequences("xxxx_yyyy_50_50", 40, seed=s + 4300)
            sim = _simulate_2area_emergent_stream(hab + blk + ctrl, protocol_name, seed=s, plastic=True, fb_gain=1.0)
            i0, i1 = 40, 120
            c0, c1 = 120 + 15, 160
            m_lo = np.array([sq == "AAAB" for sq in sim["sequences"][i0:i1]])
            c_yy = np.array([sq == "BBBB" for sq in sim["sequences"][c0:c1]])
            v1_vals.append(float(np.mean(sim["p4_v1_e"][i0:i1][m_lo] - sim["p3_v1_e"][i0:i1][m_lo]) - np.mean(sim["p4_v1_e"][c0:c1][c_yy] - sim["p3_v1_e"][c0:c1][c_yy])))
            h_vals.append(float(np.mean(sim["p4_h_e"][i0:i1][m_lo] - sim["p3_h_e"][i0:i1][m_lo]) - np.mean(sim["p4_h_e"][c0:c1][c_yy] - sim["p3_h_e"][c0:c1][c_yy])))
        out_probs[f"p_lo_{p_lo:.3f}"] = {"lo_prob": p_lo, "V1_E_LO_hz": _seed_inference(v1_vals), "H_E_LO_hz": _seed_inference(h_vals)}
    return out_probs


def _run_active_fixation_t2_check() -> dict[str, Any]:
    """Verify frozen T2 closed-loop controller (k_v=0.0) on canonical_531ms with zero visual-mechanical leakage."""
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stage1_dev_qualification import (
        CALIBRATED_G_D,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        _encode_u,
        build_dev100,
    )

    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    runner = JitLifRunner(build_dev100())
    af, as1 = DT_S / 0.020, DT_S / 0.100
    n_steps = int(round(4.624 / DT_S))  # canonical_531ms full trial (4,624 ms)
    p4_start = int(round((0.500 + 3.093) / DT_S))
    p4_end = int(round((0.500 + 3.624) / DT_S))
    rng = np.random.default_rng(2025 + 7711)

    res_by_fam: dict[str, list[float]] = {"AAAB": [], "BBBA": []}
    valid_count = 0
    total_trials = 0
    for ti in range(20):
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        dists = rng.normal(0.0, 0.45, size=(n_steps, 2))
        for fam in ("AAAB", "BBBA"):
            total_trials += 1
            p = np.array([2.5 * math.cos(theta), 2.5 * math.sin(theta)], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            ff = _encode_u(p, case="case2", available=True)
            fs1 = ff.copy()
            lst = None
            acq_ok = False
            hold_ok = True
            p4_rads = []
            for st in range(n_steps):
                up_now = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                on1 = np.minimum(2.0, np.maximum(0.0, 8.0 * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, 8.0 * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1])
                drv = _build_drive_compensated(CALIBRATED_G_D * (W_t2 @ psi), p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                # Matched zero visual-mechanical leakage (beta=0.15, m=1.0)
                a = (act - 0.15 * v) / 1.0
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a + dists[st] * math.sqrt(DT_S)
                v = v + DT_S * a
                rad = float(np.linalg.norm(p))
                if rad <= 1.0:
                    acq_ok = True
                elif acq_ok:
                    hold_ok = False
                if p4_start <= st < p4_end:
                    p4_rads.append(rad)
            if acq_ok and hold_ok:
                valid_count += 1
            res_by_fam[fam].append(float(np.mean(p4_rads)))

    diff_ab = float(abs(np.mean(res_by_fam["AAAB"]) - np.mean(res_by_fam["BBBA"])))
    return {
        "protocol": "canonical_531ms",
        "k_v": 0.0,
        "n_matched_trials": total_trials,
        "valid_fixation_rate": float(valid_count / total_trials),
        "mean_p4_rad_AAAB": float(np.mean(res_by_fam["AAAB"])),
        "mean_p4_rad_BBBA": float(np.mean(res_by_fam["BBBA"])),
        "abs_p4_rad_A_vs_B_diff": diff_ab,
        "zero_visual_mechanical_leakage": bool(diff_ab < 0.02),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-GLO: Minimal Emergent Sequence-Context & Causal Feedback")
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = DEV_SEEDS_8[:2] if args.smoke else DEV_SEEDS_8
    for s in seeds:
        _guard_seed(s)

    print(f"[P1-GLO] Running dual-protocol Westerberg-Xiong evaluation (n={len(seeds)} seeds)...", flush=True)
    wx_500 = _evaluate_wx_protocol("westerberg_xiong_500ms", seeds, n_hab=60 if args.smoke else 80, n_main=60 if args.smoke else 80, n_ctrl=40 if args.smoke else 60)
    wx_531 = _evaluate_wx_protocol("canonical_531ms", seeds, n_hab=60 if args.smoke else 80, n_main=60 if args.smoke else 80, n_ctrl=40 if args.smoke else 60)
    print(
        f"  [500ms] V1_LO={wx_500['V1_E_LO']['mean']:+.2f}Hz (p={wx_500['V1_E_LO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"H_GO={wx_500['H_E_GO']['mean']:+.2f}Hz (p={wx_500['H_E_GO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"V1_GO={wx_500['V1_E_GO']['mean']:+.2f}Hz",
        flush=True,
    )
    print(
        f"  [531ms] V1_LO={wx_531['V1_E_LO']['mean']:+.2f}Hz (p={wx_531['V1_E_LO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"H_GO={wx_531['H_E_GO']['mean']:+.2f}Hz (p={wx_531['H_E_GO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"V1_GO={wx_531['V1_E_GO']['mean']:+.2f}Hz",
        flush=True,
    )

    print("[P1-GLO] Running de-confounded 8x8 counterbalanced reversal & causal feedback ablations...", flush=True)
    rev_531 = _run_deconfounded_8x8_reversal("canonical_531ms", seeds)
    print(
        f"  [8x8 Reversal 531ms] M2_GO={rev_531['M2_emergent_plastic']['counterbalanced_go_minus_std_hz']['mean']:+.2f}Hz "
        f"(tr_SD={rev_531['M2_emergent_plastic']['trial_to_trial_sd_hz']['mean']:.2f}Hz, "
        f"V1_late_GO={rev_531['M2_emergent_plastic']['v1_late_120_500ms_go_hz']['mean']:+.2f}Hz, "
        f"cross_CV={rev_531['M2_emergent_plastic']['cross_epoch_pop_sign_cv']['mean']:+.2f}, "
        f"p={rev_531['M2_emergent_plastic']['cross_epoch_pop_sign_cv']['exact_sign_flip_p_two_sided']:.4f}) vs "
        f"M3c={rev_531['M3c_static_control']['counterbalanced_go_minus_std_hz']['mean']:+.2f}Hz "
        f"(M2-M3c p={rev_531['M2_minus_M3c_go_hz']['exact_sign_flip_p_two_sided']:.4f}) | "
        f"FB_ablated V1_late_GO={rev_531['M2_topdown_fb_ablated']['v1_late_120_500ms_go_hz']['mean']:+.2f}Hz",
        flush=True,
    )

    if args.smoke:
        print(f"[P1-GLO] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    print("[P1-GLO] Running ED Fig. 7 LO deviance-probability scaling & active fixation T2 check...", flush=True)
    lo_dev = _run_lo_deviance_scaling("westerberg_xiong_500ms", seeds)
    t2_fix = _run_active_fixation_t2_check()

    out = {
        "schema_version": "fixation_glo_p1_emergent_context_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "dev_seeds_8": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "dual_protocol_westerberg_xiong": {
            "westerberg_xiong_500ms": wx_500,
            "canonical_531ms": wx_531,
        },
        "deconfounded_8x8_reversal_and_ablations": rev_531,
        "lo_deviance_probability_scaling": lo_dev,
        "active_fixation_t2_compatibility": t2_fix,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P1-GLO] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
