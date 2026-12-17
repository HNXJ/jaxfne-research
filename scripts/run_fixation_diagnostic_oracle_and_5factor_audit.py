#!/usr/bin/env python3
"""Fixation Phase 2 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. Convergent diagnostic oracle using repeated antithetic CRN + smoothed expected objective (sigma_eval=0.20)
   and Stein/ES cross-check on W_ep15, W_ep100, and interior W_stab
2. Cost-vs-sustained-fixation landscape alignment audit across 5x5 (w_p, w_d) grid (homog & recruited)
3. Five-factor mechanistic separation & temporal velocity-information audit at k_v=0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jaxfne import paradigm as sp  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _u_vec_8,
)
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _add_iso_basis,
    _build_drive_compensated,
    _iso_kp_kd,
)
from run_fixation_oracle_convergence_and_bio_plasticity import (  # noqa: E402
    _measure_pool_tonic_and_slope,
    _reconstruct_W_ep15,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    ACTIVE_STEPS,
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    MOTOR_POOLS,
    N,
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    _motor_rates,
    _u_of,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import QU, QV, QX  # noqa: E402

IN_L2_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
OUT_JSON = ROOT / "results/fixation_boat/stage1_diagnostic_oracle_and_5factor_audit_2025.json"


def _fast_plant_step(p: np.ndarray, v: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of sp.sailor_step (k=0, beta=BETA, dt=DT_S) + [-10,10] clamp."""
    v_new = v + DT_S * (-BETA * v + act)
    p_new = p + 0.5 * DT_S * (v + v_new)
    p_c = np.clip(p_new, -10.0, 10.0)
    v_c = v_new.copy()
    for a_i in (0, 1):
        if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
            v_c[a_i] = 0.0
    return p_c, v_c


def _verify_plant_parity() -> float:
    cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    p0 = np.array([3.2, -4.1], dtype=np.float32)
    v0 = np.array([-0.5, 0.8], dtype=np.float32)
    s_state = sp.sailor_reset(cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
    p_np = np.asarray(p0, dtype=np.float64)
    v_np = np.asarray(v0, dtype=np.float64)
    max_err = 0.0
    for t in range(10):
        act = np.array([1.2 * math.sin(t), -0.9 * math.cos(t)], dtype=np.float64)
        s_state, _ = sp.sailor_step(cfg, s_state, act.astype(np.float32))
        p_np, v_np = _fast_plant_step(p_np, v_np, act)
        max_err = max(
            max_err,
            float(np.max(np.abs(np.asarray(s_state.p, dtype=np.float64) - p_np))),
            float(np.max(np.abs(np.asarray(s_state.v, dtype=np.float64) - v_np))),
        )
    if max_err >= 1e-5:
        raise RuntimeError(f"Fast plant parity failed: max_err={max_err}")
    return max_err


def _make_grid_W(w_p: float, w_d: float) -> np.ndarray:
    W = np.zeros((4, 8), dtype=np.float64)
    # Restoring position and velocity-damping opponent weights on axis-segregated 4x8 mask
    for r, c in ((0, 2), (1, 0), (2, 6), (3, 4)):
        W[r, c] = w_p
    for r, c in ((0, 3), (1, 2), (2, 7), (3, 6)):
        pass
    # Check exact _u_vec_8 indexing:
    # up = [u(px), u(py), u(-px), u(-py)]; uv = [u(vx), u(vy), u(-vx), u(-vy)]
    # motor rows: 0=+x, 1=-x, 2=+y, 3=-y
    # For restoring: +x motor (row 0) driven by -px (col 2); -x motor (row 1) driven by +px (col 0)
    #                +y motor (row 2) driven by -py (col 3); -y motor (row 3) driven by +py (col 1)
    # For damping:   +x motor (row 0) driven by -vx (col 6); -x motor (row 1) driven by +vx (col 4)
    #                +y motor (row 2) driven by -vy (col 7); -y motor (row 3) driven by +vy (col 5)
    W = np.zeros((4, 8), dtype=np.float64)
    for r, c in ((0, 2), (1, 0), (2, 3), (3, 1)):
        W[r, c] = w_p
    for r, c in ((0, 6), (1, 4), (2, 7), (3, 5)):
        W[r, c] = w_d
    return W * _AXIS_SEGREGATED_MASK_4X8


def _eval_fast(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    starts: list[np.ndarray],
    n_intervals: int,
    pool_offsets: np.ndarray,
    noise_seq: np.ndarray | None = None,
) -> dict[str, float]:
    """Fast evaluation on JitLifRunner with optional fixed CRN motor noise [n_starts, n_intervals, 4]."""
    n_s = len(starts)
    j_vals = []
    lyap_rews = []
    n_acq, n_sust = 0, 0
    occs = []

    for s_idx, p0 in enumerate(starts):
        p = np.asarray(p0, dtype=np.float64).copy()
        v = np.zeros(2, dtype=np.float64)
        lif_state = None
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep = 0.0
        rew_sum = 0.0
        prev_v_lyap = 0.5 * float(np.dot(p, p))

        for t_idx in range(n_intervals):
            avail = trial_state != "ITI"
            u = _u_vec_8(p, v, available=avail)
            motor_amps = CALIBRATED_G_D * (W @ u)
            if noise_seq is not None and avail:
                motor_amps = motor_amps + noise_seq[s_idx, t_idx]
            drive = _build_drive_compensated(motor_amps, p, avail, pool_offsets=pool_offsets, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float64), -6.0, 6.0)
            p, v = _fast_plant_step(p, v, act)

            r_now = math.hypot(float(p[0]), float(p[1]))
            j_ep += DT_S * (QX * float(np.dot(p, p)) + QV * float(np.dot(v, v)) + QU * float(np.dot(act, act)))
            v_lyap = 0.5 * float(np.dot(p, p)) + 0.5 * 0.15 * float(np.dot(v, v))
            rew_sum += ((prev_v_lyap - v_lyap) / DT_S) / 5.0
            prev_v_lyap = v_lyap

            if r_now <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ACQUISITION":
                if r_now <= ACQ_RADIUS:
                    ever_acq = True
                    trial_state = "ACTIVE"
                    act_cnt = 1
            elif trial_state == "ACTIVE":
                if r_now > ACQ_RADIUS:
                    trial_state = "ACQUISITION"
                    act_cnt = 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        n_comp += 1
                        trial_state = "ITI"
                        iti_cnt = 0
            else:
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state = "ACQUISITION"

        n_acq += int(ever_acq)
        n_sust += int(n_comp >= 1)
        j_vals.append(j_ep)
        lyap_rews.append(rew_sum / float(n_intervals))
        occs.append(float(in_fix / max(n_intervals, 1)))

    return {
        "normative_J_mean": float(np.mean(j_vals)),
        "mean_lyap_progress_reward": float(np.mean(lyap_rews)),
        "acquisition_rate": float(n_acq / n_s),
        "sustained_fixation_rate": float(n_sust / n_s),
        "mean_occupancy": float(np.mean(occs)),
    }


def _part1_convergent_oracle(
    runner: JitLifRunner,
    W_ep15: np.ndarray,
    W_ep100: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    starts_6 = _dev_starts_2025(n_starts=6, radius=5.0)
    n_intervals = 80
    M_pairs = 3
    sigma_eval = 0.20
    eps_grid = (0.04, 0.08, 0.16)
    W_stab = _make_grid_W(0.90, 0.70)

    # Pre-generate 3 antithetic CRN noise replicates (+xi, -xi)
    rng = np.random.default_rng(seed + 700)
    xi_pairs = [rng.normal(0.0, sigma_eval, size=(len(starts_6), n_intervals, 4)) for _ in range(M_pairs)]

    def _smoothed_J_pair(W: np.ndarray, xi: np.ndarray) -> float:
        jp = _eval_fast(runner, W=W, starts=starts_6, n_intervals=n_intervals, pool_offsets=np.zeros(5), noise_seq=xi)["normative_J_mean"]
        jm = _eval_fast(runner, W=W, starts=starts_6, n_intervals=n_intervals, pool_offsets=np.zeros(5), noise_seq=-xi)["normative_J_mean"]
        return 0.5 * (jp + jm)

    fd_conv: dict[str, Any] = {}
    for wlabel, W_ref in (("W_ep15", W_ep15), ("W_ep100", W_ep100), ("W_stab", W_stab)):
        sweep_rows = []
        for eps in eps_grid:
            gp_reps, gd_reps = [], []
            for xi in xi_pairs:
                j_pp = _smoothed_J_pair(_add_iso_basis(W_ref, eps, 0.0), xi)
                j_pm = _smoothed_J_pair(_add_iso_basis(W_ref, -eps, 0.0), xi)
                j_dp = _smoothed_J_pair(_add_iso_basis(W_ref, 0.0, eps), xi)
                j_dm = _smoothed_J_pair(_add_iso_basis(W_ref, 0.0, -eps), xi)
                gp_reps.append(-(j_pp - j_pm) / (2.0 * eps))
                gd_reps.append(-(j_dp - j_dm) / (2.0 * eps))
            gp_arr = np.asarray(gp_reps, dtype=np.float64)
            gd_arr = np.asarray(gd_reps, dtype=np.float64)
            gp_mean, gp_sem = float(np.mean(gp_arr)), float(np.std(gp_arr, ddof=1) / math.sqrt(M_pairs))
            gd_mean, gd_sem = float(np.mean(gd_arr)), float(np.std(gd_arr, ddof=1) / math.sqrt(M_pairs))
            sweep_rows.append({
                "eps": float(eps),
                "g_p_mean": gp_mean,
                "g_p_sem": gp_sem,
                "g_p_snr": float(abs(gp_mean) / max(gp_sem, 1e-12)),
                "g_d_mean": gd_mean,
                "g_d_sem": gd_sem,
                "g_d_snr": float(abs(gd_mean) / max(gd_sem, 1e-12)),
            })
        signs_p = [1 if r["g_p_mean"] > 0 else -1 for r in sweep_rows]
        signs_d = [1 if r["g_d_mean"] > 0 else -1 for r in sweep_rows]
        fd_conv[wlabel] = {
            "M_antithetic_pairs": M_pairs,
            "sigma_eval": sigma_eval,
            "eps_sweep": sweep_rows,
            "g_p_sign_consistent": len(set(signs_p)) == 1,
            "g_d_sign_consistent": len(set(signs_d)) == 1,
        }

        print(f"    CRN sweep done for {wlabel}", flush=True)

    # Gaussian-smoothed antithetic Stein/ES cross-check on W_ep15 & W_ep100 (K=8 directions, sigma_w=0.10)
    sigma_w = 0.10
    K_es = 8
    rng_es = np.random.default_rng(seed + 800)
    es_dirs = rng_es.normal(0.0, 1.0, size=(K_es, 2))
    es_check: dict[str, Any] = {}
    for wlabel, W_ref in (("W_ep15", W_ep15), ("W_ep100", W_ep100)):
        g_es_samples = []
        for k_i in range(K_es):
            dp, dd = float(sigma_w * es_dirs[k_i, 0]), float(sigma_w * es_dirs[k_i, 1])
            xi = xi_pairs[k_i % M_pairs]
            j_plus = _smoothed_J_pair(_add_iso_basis(W_ref, dp, dd), xi)
            j_minus = _smoothed_J_pair(_add_iso_basis(W_ref, -dp, -dd), xi)
            # Antithetic Stein score estimate of -grad J
            g_es_samples.append((-(j_plus - j_minus) / (2.0 * sigma_w)) * es_dirs[k_i])
        g_mat = np.asarray(g_es_samples, dtype=np.float64)
        gp_es, gd_es = float(np.mean(g_mat[:, 0])), float(np.mean(g_mat[:, 1]))
        gp_es_sem = float(np.std(g_mat[:, 0], ddof=1) / math.sqrt(K_es))
        gd_es_sem = float(np.std(g_mat[:, 1], ddof=1) / math.sqrt(K_es))
        es_check[wlabel] = {
            "K_antithetic_dirs": K_es,
            "sigma_w": sigma_w,
            "g_p_es_mean": gp_es,
            "g_p_es_sem": gp_es_sem,
            "g_d_es_mean": gd_es,
            "g_d_es_sem": gd_es_sem,
        }

    # Recompute 15-episode biological update alignment ONLY against verified convergent W_ep15 CRN reference (eps=0.08)
    ref_ep15 = next(r for r in fd_conv["W_ep15"]["eps_sweep"] if abs(r["eps"] - 0.08) < 1e-9)
    or_vec = np.array([ref_ep15["g_p_mean"], ref_ep15["g_d_mean"]], dtype=np.float64)
    or_norm = float(np.linalg.norm(or_vec))

    starts_train = _dev_starts_2025(12)
    mask = _AXIS_SEGREGATED_MASK_4X8
    slope_ratio = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)["eff_slope_hz_per_amp"] / max(
        _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"], 1e-6
    )
    bio_align = {}
    for label, offs, eta_scale in (
        ("homog_fast_elig", np.zeros(5), 1.0),
        ("recruit_sens_norm_eta", RECRUIT_OFFSETS, 1.0 / max(slope_ratio, 1.0)),
    ):
        rng_b = np.random.default_rng(seed + 50)
        W = np.full((4, 8), 0.30, dtype=np.float64) * mask
        alpha_e = DT_S / 0.10
        eta = 4.50 * eta_scale
        r_bar = 0.0
        rate_bar = np.full(4, _measure_pool_tonic_and_slope(runner, offs)["tonic_rate_hz"], dtype=np.float64)
        cos_list, sign_d_list = [], []
        for ep in range(1, 16):
            p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
            v = rng_b.uniform(-3.0, 3.0, size=2)
            lif_state = None
            elig = np.zeros_like(W)
            el_hist = [np.zeros_like(W)] * 2
            u_hist = [_u_vec_8(p, v, available=True)] * 4
            prev_v_lyap = 0.5 * float(np.dot(p, p)) + 0.5 * 0.15 * float(np.dot(v, v))
            ep_dw = np.zeros_like(W)
            for _ in range(150):
                u_del = u_hist[0]
                motor_amps = CALIBRATED_G_D * (W @ u_del) + rng_b.normal(0.0, 0.85, size=4)
                drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=offs)
                spk, lif_state = runner.step_interval(drive, lif_state)
                rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
                p, v = _fast_plant_step(p, v, act)
                u_hist.pop(0)
                u_hist.append(_u_vec_8(p, v, available=True))
                rates_post = _motor_rates(spk)
                rate_bar = 0.90 * rate_bar + 0.10 * rates_post
                post_dev = (rates_post - rate_bar) / 15.0
                elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask
                el_hist.append(elig.copy())
                el_used = el_hist.pop(0)
                v_lyap = 0.5 * float(np.dot(p, p)) + 0.5 * 0.15 * float(np.dot(v, v))
                raw_rew = ((prev_v_lyap - v_lyap) / DT_S) / 5.0
                r_bar = 0.95 * r_bar + 0.05 * raw_rew
                raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
                ep_dw += raw_dw
                W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
                W = W_clip * np.minimum(1.0, 2.8 / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
                prev_v_lyap = v_lyap
            dkp, dkd = _iso_kp_kd(ep_dw)
            dvec = np.array([dkp, dkd], dtype=np.float64)
            cos_list.append(float(np.dot(dvec, or_vec) / max(float(np.linalg.norm(dvec)) * or_norm, 1e-12)))
            sign_d_list.append(1.0 if dkd * ref_ep15["g_d_mean"] > 0.0 else 0.0)
        bio_align[label] = {
            "reference_point": "W_ep15_CRN_eps0.08",
            "oracle_cosine_mean": float(np.mean(cos_list)),
            "oracle_kd_sign_match_frac": float(np.mean(sign_d_list)),
        }

    return {
        "crn_antithetic_fd_convergence": fd_conv,
        "stein_es_cross_check": es_check,
        "bio_alignment_vs_convergent_W_ep15": bio_align,
    }


def _spearman(x: list[float], y: list[float]) -> float:
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64)))
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64)))
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    den = float(np.sqrt(np.sum(rxc ** 2) * np.sum(ryc ** 2)))
    return 0.0 if den < 1e-12 else float(np.sum(rxc * ryc) / den)


def _part2_cost_vs_fixation_landscape(runner: JitLifRunner) -> dict[str, Any]:
    starts_8 = _dev_starts_2025(n_starts=8, radius=5.0)
    wp_grid = [0.0, 0.35, 0.70, 1.05, 1.40]
    wd_grid = [0.0, 0.30, 0.65, 1.00, 1.35]
    regimes: dict[str, Any] = {}
    for rname, offs in (("homogeneous", np.zeros(5)), ("recruit_offsets", RECRUIT_OFFSETS)):
        cells = []
        for wp in wp_grid:
            for wd in wd_grid:
                W = _make_grid_W(wp, wd)
                ev = _eval_fast(runner, W=W, starts=starts_8, n_intervals=180, pool_offsets=offs, noise_seq=None)
                cells.append({"w_p": wp, "w_d": wd, **ev})
        j_list = [c["normative_J_mean"] for c in cells]
        rew_list = [c["mean_lyap_progress_reward"] for c in cells]
        sust_list = [c["sustained_fixation_rate"] for c in cells]
        zero_cell = next(c for c in cells if c["w_p"] == 0.0 and c["w_d"] == 0.0)
        ridge_cells = [c for c in cells if c["w_p"] >= 0.70 and c["w_d"] == 0.0]
        basin_cells = [c for c in cells if c["w_p"] >= 0.70 and c["w_d"] >= 0.65]
        best_sust = max(cells, key=lambda c: (c["sustained_fixation_rate"], -c["normative_J_mean"]))
        regimes[rname] = {
            "wp_grid": wp_grid,
            "wd_grid": wd_grid,
            "spearman_J_vs_sust": _spearman(j_list, sust_list),
            "spearman_lyap_rew_vs_sust": _spearman(rew_list, sust_list),
            "zero_gain_valley": zero_cell,
            "undamped_ridge_mean_J": float(np.mean([c["normative_J_mean"] for c in ridge_cells])),
            "undamped_ridge_mean_sust": float(np.mean([c["sustained_fixation_rate"] for c in ridge_cells])),
            "stabilizing_basin_mean_J": float(np.mean([c["normative_J_mean"] for c in basin_cells])),
            "stabilizing_basin_mean_sust": float(np.mean([c["sustained_fixation_rate"] for c in basin_cells])),
            "best_sustained_cell": best_sust,
            "grid_cells": cells,
        }
    return regimes


def _part3_five_factor_audit(runner: JitLifRunner, best_rec_cell: dict[str, Any], seed: int) -> dict[str, Any]:
    """Factor 1: Observability & temporal velocity decoding; Factor 3: Constructive TD control at k_v=0."""
    # Exact linear observability Gramian ranks on discrete planar plant (x, y, vx, vy)
    A_d = np.array([
        [1.0, 0.0, DT_S * (1.0 - 0.5 * BETA * DT_S), 0.0],
        [0.0, 1.0, 0.0, DT_S * (1.0 - 0.5 * BETA * DT_S)],
        [0.0, 0.0, 1.0 - BETA * DT_S, 0.0],
        [0.0, 0.0, 0.0, 1.0 - BETA * DT_S],
    ], dtype=np.float64)
    C_pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    C_u8 = np.eye(4, dtype=np.float64)
    O_1step = C_pos
    O_2step = np.vstack([C_pos, C_pos @ A_d])
    rank_pos_1step = int(np.linalg.matrix_rank(O_1step))
    rank_pos_2step = int(np.linalg.matrix_rank(O_2step))
    rank_u8 = int(np.linalg.matrix_rank(C_u8))

    # Empirical velocity decoding from 100-neuron LIF driven ONLY by 4-channel position p(t)
    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    rng = np.random.default_rng(seed + 900)
    W_pos_only = _make_grid_W(0.80, 0.0)
    feats_inst, feats_lag2, feats_lag5, feats_up2, feats_u8, v_targets = [], [], [], [], [], []

    for s_idx, p0 in enumerate(starts_20):
        p = np.asarray(p0, dtype=np.float64).copy()
        v = rng.uniform(-2.0, 2.0, size=2)
        lif_state = None
        r_hist = [np.zeros(N, dtype=np.float64)] * 5
        up_prev = _encode_u(p, case="case2", available=True)
        for t_idx in range(150):
            up_now = _encode_u(p, case="case2", available=True)
            u_8 = _u_vec_8(p, v, available=True)
            motor_amps = CALIBRATED_G_D * (W_pos_only @ u_8) + rng.normal(0.0, 0.4, size=4)
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            r_all = spk.sum(axis=0).astype(np.float64) / (5.0 * DT_S)  # 100-neuron rate (Hz)
            r_hist.pop(0)
            r_hist.append(r_all)
            if t_idx >= 5:
                feats_inst.append((s_idx, r_hist[-1]))
                feats_lag2.append((s_idx, np.concatenate([r_hist[-1], r_hist[-2]])))
                feats_lag5.append((s_idx, np.concatenate(r_hist[::-1])))
                feats_up2.append((s_idx, np.concatenate([up_now, up_prev])))
                feats_u8.append((s_idx, u_8))
                v_targets.append((s_idx, v.copy()))
            up_prev = up_now
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
            p, v = _fast_plant_step(p, v, act)

    def _fit_ridge_r2(feat_list: list[tuple[int, np.ndarray]], lam: float = 1e-2) -> float:
        X_tr = np.asarray([f for s, f in feat_list if s < 10], dtype=np.float64)
        Y_tr = np.asarray([y for s, y in v_targets if s < 10], dtype=np.float64)
        X_te = np.asarray([f for s, f in feat_list if s >= 10], dtype=np.float64)
        Y_te = np.asarray([y for s, y in v_targets if s >= 10], dtype=np.float64)
        mu_x = X_tr.mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Xtr_n = (X_tr - mu_x) / sd_x
        Xte_n = (X_te - mu_x) / sd_x
        d = Xtr_n.shape[1]
        B = np.linalg.solve(Xtr_n.T @ Xtr_n + lam * np.eye(d), Xtr_n.T @ Y_tr)
        pred = Xte_n @ B
        ss_res = float(np.sum((Y_te - pred) ** 2))
        ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    vel_decoding = {
        "R2_v_from_instant_100LIF": _fit_ridge_r2(feats_inst),
        "R2_v_from_2step_lag_100LIF": _fit_ridge_r2(feats_lag2),
        "R2_v_from_5step_lag_100LIF": _fit_ridge_r2(feats_lag5),
        "R2_v_from_2step_pos_4ch": _fit_ridge_r2(feats_up2),
        "R2_v_from_explicit_u8": _fit_ridge_r2(feats_u8),
    }

    # Factor 3: Constructive controllability at k_v = 0 (20 starts x 400 intervals)
    # 3A: Best grid 4x8 controller with explicit u8
    W_best = _make_grid_W(float(best_rec_cell["w_p"]), float(best_rec_cell["w_d"]))
    ev_best_u8 = _eval_fast(runner, W=W_best, starts=starts_20, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)

    # 3B: Constructive position-only 2-step temporal-difference spiking controller (ZERO explicit velocity input!)
    W_p_only = _make_grid_W(float(best_rec_cell["w_p"]), 0.0)[:, :4]
    W_d_td = _make_grid_W(0.0, float(best_rec_cell["w_d"]))[:, 4:8]
    n_acq_td, n_sust_td, j_td, occ_td = 0, 0, [], []
    for p0 in starts_20:
        p = np.asarray(p0, dtype=np.float64).copy()
        v = np.zeros(2, dtype=np.float64)
        lif_state = None
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep = 0.0
        up_prev = _encode_u(p, case="case2", available=True)
        for _ in range(400):
            avail = trial_state != "ITI"
            up_now = _encode_u(p, case="case2", available=avail)
            # Signed finite-difference velocity proxy from position-only 4-channel stream
            v_proxy_x = (up_now[0] - up_now[2] - (up_prev[0] - up_prev[2])) / DT_S
            v_proxy_y = (up_now[1] - up_now[3] - (up_prev[1] - up_prev[3])) / DT_S
            uv_proxy = np.array([_u_of(v_proxy_x), _u_of(v_proxy_y), _u_of(-v_proxy_x), _u_of(-v_proxy_y)], dtype=np.float64) if avail else np.zeros(4)
            motor_amps = CALIBRATED_G_D * (W_p_only @ up_now + W_d_td @ uv_proxy)
            drive = _build_drive_compensated(motor_amps, p, avail, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
            up_prev = up_now
            p, v = _fast_plant_step(p, v, act)
            r_now = math.hypot(float(p[0]), float(p[1]))
            j_ep += DT_S * (QX * float(np.dot(p, p)) + QV * float(np.dot(v, v)) + QU * float(np.dot(act, act)))
            if r_now <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ACQUISITION":
                if r_now <= ACQ_RADIUS:
                    ever_acq = True
                    trial_state = "ACTIVE"
                    act_cnt = 1
            elif trial_state == "ACTIVE":
                if r_now > ACQ_RADIUS:
                    trial_state = "ACQUISITION"
                    act_cnt = 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        n_comp += 1
                        trial_state = "ITI"
                        iti_cnt = 0
            else:
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state = "ACQUISITION"
        n_acq_td += int(ever_acq)
        n_sust_td += int(n_comp >= 1)
        j_td.append(j_ep)
        occ_td.append(float(in_fix / 400.0))

    return {
        "factor1_observability": {
            "gramian_rank_pos_1step": rank_pos_1step,
            "gramian_rank_pos_2step": rank_pos_2step,
            "gramian_rank_explicit_u8": rank_u8,
            "empirical_velocity_decoding_R2": vel_decoding,
        },
        "factor3_controllability_kv0": {
            "explicit_u8_spiking_controller": ev_best_u8,
            "position_only_2step_td_spiking_controller": {
                "sustained_fixation_rate": float(n_sust_td / len(starts_20)),
                "acquisition_rate": float(n_acq_td / len(starts_20)),
                "normative_J_mean": float(np.mean(j_td)),
                "mean_occupancy": float(np.mean(occ_td)),
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    plant_err = _verify_plant_parity()
    src_data = json.loads(IN_L2_JSON.read_text(encoding="utf-8"))
    W_ep100 = np.asarray(src_data["part_a_l2_ep100_deficit"]["W_ep100"], dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    print("[Part 1] Reconstructing W_ep15 & running CRN-antithetic diagnostic oracle...", flush=True)
    W_ep15 = _reconstruct_W_ep15(runner, seed=args.seed)
    part1 = _part1_convergent_oracle(runner, W_ep15, W_ep100, seed=args.seed)
    for wlbl in ("W_ep15", "W_ep100", "W_stab"):
        c = part1["crn_antithetic_fd_convergence"][wlbl]
        r08 = next(r for r in c["eps_sweep"] if abs(r["eps"] - 0.08) < 1e-9)
        print(f"  {wlbl} (eps=0.08): gp={r08['g_p_mean']:.2f}+/-{r08['g_p_sem']:.2f} (SNR={r08['g_p_snr']:.1f}), gd={r08['g_d_mean']:.2f}+/-{r08['g_d_sem']:.2f} (SNR={r08['g_d_snr']:.1f})", flush=True)

    print("[Part 2] Mapping 5x5 (w_p, w_d) cost-vs-fixation landscape...", flush=True)
    part2 = _part2_cost_vs_fixation_landscape(runner)
    for rname in ("homogeneous", "recruit_offsets"):
        r = part2[rname]
        print(f"  {rname}: rho(J, sust)={r['spearman_J_vs_sust']:.3f}, zero_J={r['zero_gain_valley']['normative_J_mean']:.1f}, best_sust={r['best_sustained_cell']['sustained_fixation_rate']:.2f}", flush=True)

    print("[Part 3] Running 5-factor observability & constructive controllability audit...", flush=True)
    part3 = _part3_five_factor_audit(runner, part2["recruit_offsets"]["best_sustained_cell"], seed=args.seed)
    print(f"  R2_v: inst={part3['factor1_observability']['empirical_velocity_decoding_R2']['R2_v_from_instant_100LIF']:.3f}, lag2_LIF={part3['factor1_observability']['empirical_velocity_decoding_R2']['R2_v_from_2step_lag_100LIF']:.3f}, lag2_pos={part3['factor1_observability']['empirical_velocity_decoding_R2']['R2_v_from_2step_pos_4ch']:.3f}", flush=True)
    print(f"  TD position-only sust={part3['factor3_controllability_kv0']['position_only_2step_td_spiking_controller']['sustained_fixation_rate']:.2f}", flush=True)

    res = {
        "schema_version": "fixation_diagnostic_oracle_and_5factor_audit_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "runtime_s": float(time.perf_counter() - t0),
        "part1_convergent_diagnostic_oracle": part1,
        "part2_cost_vs_fixation_landscape": part2,
        "part3_five_factor_audit": part3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
