#!/usr/bin/env python3
"""Fixation Priorities 1, 2 & 3 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. Nonlinear gain compensation on frozen L2@ep100 (I0..I4: bias, gain scheduling, distributed recruitment, combined)
2. Delayed credit assignment: lagged cross-covariance C_{m e_d}(ell) & native LIF finite-difference gradient oracle
3. Closed-loop causal learning (60 episodes, A0..A3) combining timing-corrected eligibility & distributed recruitment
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
import jax.numpy as jnp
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
from analyze_fixation_gain_noise_mechanism import _mcnemar_exact, _wilson_ci  # noqa: E402
from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _measure_4x8_jacobians,
    _u_vec_8,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    ACTIVE_STEPS,
    BETA,
    CALIBRATED_G_D,
    CONTROL_MS,
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    MOTOR_POOLS,
    N,
    NONMOTOR_E,
    D0,
    JitLifRunner,
    _dev_starts_2025,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import QU, QV, QX  # noqa: E402

IN_L2_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
OUT_JSON = ROOT / "results/fixation_boat/stage1_gain_compensation_and_credit_oracle_2025.json"

RECRUIT_OFFSETS = np.array([0.0, 0.35, 0.65, 0.95, 1.25], dtype=np.float64)


def _build_drive_compensated(
    motor_amps: np.ndarray,
    p_np: np.ndarray,
    available: bool,
    *,
    pool_offsets: np.ndarray,
    sched_gain: float = 0.0,
) -> np.ndarray:
    drive = np.zeros(N, dtype=np.float64)
    if available:
        e_dist = float(math.hypot(float(p_np[0]), float(p_np[1])))
        drive[NONMOTOR_E] = CALIBRATED_G_D * e_dist / (e_dist + D0)
        mult = 1.0 + sched_gain * (e_dist / (e_dist + 2.0))
        for m_idx, pool in enumerate(MOTOR_POOLS):
            drive[pool] = np.maximum(0.0, float(motor_amps[m_idx]) * mult + pool_offsets)
    return drive


def _eval_spiking_compensated(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    starts: list[np.ndarray],
    n_intervals: int,
    pool_offsets: np.ndarray,
    sched_gain: float = 0.0,
) -> dict[str, Any]:
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    n_sust, n_acq, n_clip_tot, n_hi_rate, n_steps_tot = 0, 0, 0, 0, 0
    j_vals, occs, sust_flags, late_x_list = [], [], [], []
    X_near, U_near, X_far, U_far = [], [], [], []

    for p0 in starts:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep = 0.0

        for step_idx in range(n_intervals):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            avail = trial_state != "ITI"
            u = _u_vec_8(p_np, v_np, available=avail)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_compensated(motor_amps, p_np, avail, pool_offsets=pool_offsets, sched_gain=sched_gain)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            n_hi_rate += sum(1 for r in rates if r > 100.0)
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            if abs(ax) > 6.0 or abs(ay) > 6.0:
                n_clip_tot += 1
            act = np.clip(np.array([ax, ay], dtype=np.float64), -6.0, 6.0).astype(np.float32)
            u_np = np.asarray(act, dtype=np.float64)
            j_ep += (QX * float(np.dot(p_np, p_np)) + QV * float(np.dot(v_np, v_np)) + QU * float(np.dot(u_np, u_np))) * DT_S

            if avail:
                r = float(math.hypot(p_np[0], p_np[1]))
                if r <= 1.5:
                    X_near.extend([[p_np[0], v_np[0]], [p_np[1], v_np[1]]])
                    U_near.extend([ax, ay])
                elif r > 2.0:
                    X_far.extend([[p_np[0], v_np[0]], [p_np[1], v_np[1]]])
                    U_far.extend([ax, ay])

            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            n_steps_tot += 1
            if step_idx >= n_intervals // 2:
                late_x_list.append(np.asarray(p_c, dtype=np.float64))

            r_next = float(math.hypot(float(p_c[0]), float(p_c[1])))
            if avail and r_next <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ITI":
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state, iti_cnt = "ACQUISITION", 0
            elif trial_state == "ACQUISITION":
                if r_next <= ACQ_RADIUS:
                    trial_state, act_cnt, ever_acq = "ACTIVE", 0, True
            elif trial_state == "ACTIVE":
                if r_next > ACQ_RADIUS:
                    trial_state, iti_cnt, act_cnt = "ITI", 0, 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        trial_state, iti_cnt, act_cnt = "ITI", 0, 0
                        n_comp += 1

        sust = bool(n_comp >= 1)
        n_acq += int(ever_acq)
        n_sust += int(sust)
        sust_flags.append(sust)
        j_vals.append(j_ep)
        occs.append(float(in_fix / max(n_intervals, 1)))

    def _fit_k(Xr: list[list[float]], Uv: list[float]) -> dict[str, Any]:
        if len(Xr) < 5:
            return {"kp_eff": 0.0, "kd_eff": 0.0, "n_samples": len(Xr)}
        beta_hat, _, _, _ = np.linalg.lstsq(np.asarray(Xr), -np.asarray(Uv), rcond=None)
        return {"kp_eff": float(beta_hat[0]), "kd_eff": float(beta_hat[1]), "n_samples": int(len(Xr))}

    late_x = np.asarray(late_x_list, dtype=np.float64)
    n_s = len(starts)
    return {
        "n_starts": n_s,
        "acquisition_rate": float(n_acq / n_s),
        "sustained_fixation_rate": float(n_sust / n_s),
        "sustained_count": n_sust,
        "sustained_wilson_95ci": _wilson_ci(n_sust, n_s),
        "sustained_flags": sust_flags,
        "mean_occupancy": float(np.mean(occs)),
        "normative_J_mean": float(np.mean(j_vals)),
        "actuator_clip_frac": float(n_clip_tot / max(n_steps_tot, 1)),
        "motor_gt100hz_frac": float(n_hi_rate / max(4 * n_steps_tot, 1)),
        "late_var_x": float(0.5 * (np.var(late_x[:, 0]) + np.var(late_x[:, 1]))),
        "stratified_local_gains": {
            "near_r_le_1p5": _fit_k(X_near, U_near),
            "far_r_gt_2p0": _fit_k(X_far, U_far),
        },
    }


def _iso_kp_kd(dW: np.ndarray) -> tuple[float, float]:
    kp = 0.25 * (float(dW[0, 1]) + float(dW[1, 0]) + float(dW[2, 5]) + float(dW[3, 4]))
    kd = 0.25 * (float(dW[0, 3]) + float(dW[1, 2]) + float(dW[2, 7]) + float(dW[3, 6]))
    return kp, kd


def _add_iso_basis(W: np.ndarray, dkp: float, dkd: float) -> np.ndarray:
    W2 = W.copy()
    for r, c in ((0, 1), (1, 0), (2, 5), (3, 4)):
        W2[r, c] = max(0.0, W2[r, c] + dkp)
    for r, c in ((0, 3), (1, 2), (2, 7), (3, 6)):
        W2[r, c] = max(0.0, W2[r, c] + dkd)
    return W2 * _AXIS_SEGREGATED_MASK_4X8


def _measure_lagged_credit_and_oracle(runner: JitLifRunner, W_ep100: np.ndarray, seed: int) -> dict[str, Any]:
    starts_train = _dev_starts_2025(12)
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_slow = DT_S / 0.80
    alpha_fast = DT_S / 0.10
    eta0, sigma_xi0, av = 4.50, 0.85, 0.15
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    ep_mods, ep_ep_slow, ep_ed_slow, ep_ep_fast, ep_ed_fast = [], [], [], [], []
    W_ep15 = W.copy()

    for ep in range(1, 31):
        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        el_slow = np.zeros_like(W)
        el_fast = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        m_seq, eps_seq, eds_seq, epf_seq, edf_seq = [], [], [], [], []
        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi0, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_compensated(motor_amps, p_np, True, pool_offsets=np.zeros(5))
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            u_hist.pop(0)
            u_hist.append(_u_vec_8(np.asarray(p_c, dtype=np.float64), np.asarray(v_c, dtype=np.float64), available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            el_slow = (1.0 - alpha_slow) * el_slow + alpha_slow * np.outer(post_dev, u_del) * mask
            el_fast = (1.0 - alpha_fast) * el_fast + alpha_fast * np.outer(post_dev, u_del) * mask

            v_lyap_now = 0.5 * float(np.dot(p_c, p_c)) + 0.5 * av * float(np.dot(v_c, v_c))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar

            kp_s, kd_s = _iso_kp_kd(el_slow)
            kp_f, kd_f = _iso_kp_kd(el_fast)
            m_seq.append(mod)
            eps_seq.append(kp_s)
            eds_seq.append(kd_s)
            epf_seq.append(kp_f)
            edf_seq.append(kd_f)

            raw_dw = eta0 * DT_S * mod * el_slow * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, 2.4 / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        ep_mods.append(np.asarray(m_seq))
        ep_ep_slow.append(np.asarray(eps_seq))
        ep_ed_slow.append(np.asarray(eds_seq))
        ep_ep_fast.append(np.asarray(epf_seq))
        ep_ed_fast.append(np.asarray(edf_seq))
        if ep == 15:
            W_ep15 = W.copy()

    lags = list(range(-5, 16))
    def _lag_cov(e_list: list[np.ndarray]) -> list[dict[str, float]]:
        out = []
        for ell in lags:
            covs = []
            for m_a, e_a in zip(ep_mods, e_list):
                if ell >= 0:
                    ms, es = m_a[ell:], e_a[: len(e_a) - ell]
                else:
                    ms, es = m_a[: len(m_a) + ell], e_a[-ell:]
                covs.append(float(np.mean((ms - ms.mean()) * (es - es.mean()))))
            out.append({"lag_steps": ell, "lag_ms": ell * CONTROL_MS, "cov": float(np.mean(covs))})
        return out

    cov_ed_slow = _lag_cov(ep_ed_slow)
    cov_ed_fast = _lag_cov(ep_ed_fast)
    cov_ep_fast = _lag_cov(ep_ep_fast)
    pos_fast = [r for r in cov_ed_fast if r["lag_steps"] >= 0]
    best_lag_d = max(pos_fast, key=lambda r: r["cov"])["lag_steps"]

    # Finite-difference gradient oracle on native JitLifRunner at W_ep15 and W_ep100
    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    eps_fd = 0.08
    oracles = {}
    for wlabel, W_ref in (("W_ep15", W_ep15), ("W_ep100", W_ep100)):
        j_kp_p = _eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, eps_fd, 0.0), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"]
        j_kp_m = _eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, -eps_fd, 0.0), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"]
        j_kd_p = _eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, 0.0, eps_fd), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"]
        j_kd_m = _eval_spiking_compensated(runner, W=_add_iso_basis(W_ref, 0.0, -eps_fd), starts=starts_20, n_intervals=250, pool_offsets=np.zeros(5))["normative_J_mean"]
        gp_or = -(j_kp_p - j_kp_m) / (2.0 * eps_fd)
        gd_or = -(j_kd_p - j_kd_m) / (2.0 * eps_fd)
        oracles[wlabel] = {"g_p_oracle": float(gp_or), "g_d_oracle": float(gd_or)}

    return {
        "cov_m_ed_slow_tau0p80": cov_ed_slow,
        "cov_m_ed_fast_tau0p10": cov_ed_fast,
        "cov_m_ep_fast_tau0p10": cov_ep_fast,
        "peak_positive_lag_ed_fast_steps": int(best_lag_d),
        "baseline_cov_ed_slow_lag0": next(r["cov"] for r in cov_ed_slow if r["lag_steps"] == 0),
        "corrected_cov_ed_fast_peak_lag": next(r["cov"] for r in cov_ed_fast if r["lag_steps"] == best_lag_d),
        "finite_diff_oracles": oracles,
    }


def _run_closed_loop_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    tau_e_s: float,
    elig_lag_steps: int,
    pool_offsets: np.ndarray,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    n_episodes: int = 60,
    seed: int = 2025,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_e = DT_S / tau_e_s
    eta0, sigma_xi0, av, w_norm_target = 4.50, 0.85, 0.15, 2.8
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    probes = []
    for ep in range(1, n_episodes + 1):
        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * (elig_lag_steps + 1)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi0, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_compensated(motor_amps, p_np, True, pool_offsets=pool_offsets, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            u_hist.pop(0)
            u_hist.append(_u_vec_8(np.asarray(p_c, dtype=np.float64), np.asarray(v_c, dtype=np.float64), available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            v_lyap_now = 0.5 * float(np.dot(p_c, p_c)) + 0.5 * av * float(np.dot(v_c, v_c))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod = raw_rew - r_bar

            raw_dw = eta0 * DT_S * mod * el_used * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        if ep % 5 == 0 or ep == n_episodes:
            jp = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
            probes.append({"episode": ep, "alpha": float(jp["max_real_eig_kv0"]), "kp_iso": float(jp["kp_iso"]), "kd_iso": float(jp["kd_iso"])})

    occ_S = float(sum(1 for p in probes if p["alpha"] < -1e-6) / max(len(probes), 1))
    ev = _eval_spiking_compensated(runner, W=W, starts=starts_eval, n_intervals=500, pool_offsets=pool_offsets, sched_gain=0.0)
    return {
        "arm_name": arm_name,
        "tau_e_s": tau_e_s,
        "elig_lag_steps": elig_lag_steps,
        "ep60_kp_iso": probes[-1]["kp_iso"],
        "ep60_kd_iso": probes[-1]["kd_iso"],
        "ep60_alpha": probes[-1]["alpha"],
        "stability_occupancy_S": occ_S,
        "eval": ev,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    src_data = json.loads(IN_L2_JSON.read_text(encoding="utf-8"))
    W_ep100 = np.asarray(src_data["part_a_l2_ep100_deficit"]["W_ep100"], dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    part1_specs = {
        "I0_native_baseline": (np.zeros(5), 0.0),
        "I1_operating_point_bias": (np.full(5, 0.65), 0.0),
        "I2_gain_scheduling": (np.zeros(5), 1.0),
        "I3_distributed_recruitment": (RECRUIT_OFFSETS, 0.0),
        "I4_combined_recruitment_plus_sched": (RECRUIT_OFFSETS, 1.0),
    }
    part1_conds: dict[str, Any] = {}
    for cname, (offs, scg) in part1_specs.items():
        part1_conds[cname] = _eval_spiking_compensated(
            runner, W=W_ep100, starts=starts_20, n_intervals=500, pool_offsets=offs, sched_gain=scg
        )
    i0_flags = part1_conds["I0_native_baseline"]["sustained_flags"]
    for cdict in part1_conds.values():
        cdict["vs_I0"] = _mcnemar_exact(i0_flags, cdict["sustained_flags"])

    # Part 2: Lagged cross-covariance & finite-difference gradient oracle
    part2_oracle = _measure_lagged_credit_and_oracle(runner, W_ep100, args.seed)
    lag_opt = max(1, min(6, int(part2_oracle["peak_positive_lag_ed_fast_steps"])))

    # Part 3: Closed-loop causal learning (60 episodes)
    starts_train = _dev_starts_2025(12)
    part3_arms = {
        "A0_baseline_learning": _run_closed_loop_arm(
            runner, arm_name="A0_baseline_learning", tau_e_s=0.80, elig_lag_steps=0,
            pool_offsets=np.zeros(5), starts_train=starts_train, starts_eval=starts_20, seed=args.seed,
        ),
        "A1_timing_corrected_elig": _run_closed_loop_arm(
            runner, arm_name="A1_timing_corrected_elig", tau_e_s=0.10, elig_lag_steps=lag_opt,
            pool_offsets=np.zeros(5), starts_train=starts_train, starts_eval=starts_20, seed=args.seed,
        ),
        "A2_distributed_recruitment_only": _run_closed_loop_arm(
            runner, arm_name="A2_distributed_recruitment_only", tau_e_s=0.80, elig_lag_steps=0,
            pool_offsets=RECRUIT_OFFSETS, starts_train=starts_train, starts_eval=starts_20, seed=args.seed,
        ),
        "A3_combined_timing_plus_recruitment": _run_closed_loop_arm(
            runner, arm_name="A3_combined_timing_plus_recruitment", tau_e_s=0.10, elig_lag_steps=lag_opt,
            pool_offsets=RECRUIT_OFFSETS, starts_train=starts_train, starts_eval=starts_20, seed=args.seed,
        ),
    }
    a0_flags = part3_arms["A0_baseline_learning"]["eval"]["sustained_flags"]
    for adict in part3_arms.values():
        adict["vs_A0"] = _mcnemar_exact(a0_flags, adict["eval"]["sustained_flags"])

    out = {
        "schema": "fixation_stage1_gain_compensation_and_credit_oracle_v1",
        "seed_used": int(args.seed),
        "held_out_seed_2026_touched": False,
        "jit_equivalence_check": jit_eq,
        "total_gpu_wall_s": float(time.perf_counter() - t0),
        "part1_nonlinear_gain_compensation": part1_conds,
        "part2_lagged_credit_and_oracle": part2_oracle,
        "part3_closed_loop_learning": part3_arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"DONE wall={out['total_gpu_wall_s']:.2f}s "
        f"I0..I4={[c['sustained_fixation_rate'] for c in part1_conds.values()]} "
        f"A0..A3={[a['eval']['sustained_fixation_rate'] for a in part3_arms.values()]}"
    )


if __name__ == "__main__":
    main()
