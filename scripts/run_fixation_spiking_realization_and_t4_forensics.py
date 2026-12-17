#!/usr/bin/env python3
"""Pre-sealed Fixation mechanistic bridge (B0..B5: C6->C1) & T2/T4 negative-damping forensics (seed 2025 ONLY)."""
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
from analyze_fixation_gain_noise_mechanism import (  # noqa: E402
    _calibrate_lif_slope,
    _eval_det_with_noise,
    _eval_spiking_and_measure_noise,
    _mcnemar_exact,
    _wilson_ci,
)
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
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    MOTOR_POOLS,
    JitLifRunner,
    _build_drive_from_motor,
    _dev_starts_2025,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import QU, QV, QX  # noqa: E402

IN_L2_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
OUT_JSON = ROOT / "results/fixation_boat/stage1_spiking_realization_and_t4_forensics_2025.json"


def _measure_static_fi_and_lag(runner: JitLifRunner) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Measure static LIF f-I curve (amp -> Hz) and step-response 1st-order lag alpha_lag."""
    amps = np.linspace(0.0, 3.0, 31)
    rates_hz = np.zeros_like(amps)
    for idx, a in enumerate(amps):
        lif_st = None
        drive = _build_drive_from_motor(np.array([a, 0.0, 0.0, 0.0]), np.zeros(2), True)
        rs = []
        for k in range(25):
            spk, lif_st = runner.step_interval(drive, lif_st)
            if k >= 10:
                rs.append(float(spk[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
        rates_hz[idx] = float(np.mean(rs))

    # Step response from rest to amp=1.0
    lif_st = None
    drive1 = _build_drive_from_motor(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(2), True)
    step_r = []
    for _ in range(15):
        spk, lif_st = runner.step_interval(drive1, lif_st)
        step_r.append(float(spk[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
    r_ss = max(float(np.mean(step_r[-5:])), 1e-6)
    first_frac = float(np.clip(step_r[0] / r_ss, 0.05, 1.0))
    tau_lif_s = float(-DT_S / math.log(max(1.0 - first_frac, 1e-4))) if first_frac < 0.999 else 1e-4
    return amps, rates_hz, first_frac, tau_lif_s


def _measure_stratified_local_gains(runner: JitLifRunner, W: np.ndarray, starts: list[np.ndarray], n_intervals: int) -> dict[str, Any]:
    """Measure effective (kp, kd) in near-target (|x|<=1.5) vs far (|x|>2.0) regimes from native C1."""
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    X_near, U_near = [], []
    X_far, U_far = [], []
    for p0 in starts:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt = 0, 0
        for _ in range(n_intervals):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            avail = trial_state != "ITI"
            u = _u_vec_8(p_np, v_np, available=avail)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, avail)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            ax = F0_DECODER * (rates[0] - rates[1]) / 60.0
            ay = F0_DECODER * (rates[2] - rates[3]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float64), -6.0, 6.0).astype(np.float32)
            if avail:
                r = float(math.hypot(p_np[0], p_np[1]))
                row_x = [p_np[0], v_np[0]]
                row_y = [p_np[1], v_np[1]]
                if r <= 1.5:
                    X_near.extend([row_x, row_y])
                    U_near.extend([ax, ay])
                elif r > 2.0:
                    X_far.extend([row_x, row_y])
                    U_far.extend([ax, ay])
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_c = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_c = np.asarray(s_state.v, dtype=np.float32).copy()
            for a_i in (0, 1):
                if (p_c[a_i] <= -10.0 and v_c[a_i] < 0.0) or (p_c[a_i] >= 10.0 and v_c[a_i] > 0.0):
                    v_c[a_i] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_c), v=jnp.asarray(v_c))
            r_next = float(math.hypot(float(p_c[0]), float(p_c[1])))
            if trial_state == "ITI":
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state, iti_cnt = "ACQUISITION", 0
            elif trial_state == "ACQUISITION":
                if r_next <= ACQ_RADIUS:
                    trial_state, act_cnt = "ACTIVE", 0
            elif trial_state == "ACTIVE":
                if r_next > ACQ_RADIUS:
                    trial_state, iti_cnt, act_cnt = "ITI", 0, 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        trial_state, iti_cnt, act_cnt = "ITI", 0, 0

    def _fit_k(X_rows: list[list[float]], U_vals: list[float]) -> dict[str, Any]:
        if len(X_rows) < 5:
            return {"kp_eff": 0.0, "kd_eff": 0.0, "n_samples": len(X_rows)}
        X_m = np.asarray(X_rows, dtype=np.float64)
        U_v = np.asarray(U_vals, dtype=np.float64)
        beta_hat, _, _, _ = np.linalg.lstsq(X_m, -U_v, rcond=None)
        return {"kp_eff": float(beta_hat[0]), "kd_eff": float(beta_hat[1]), "n_samples": int(len(X_rows))}

    return {"near_r_le_1p5": _fit_k(X_near, U_near), "far_r_gt_2p0": _fit_k(X_far, U_far)}


def _eval_bridge_surrogate(
    *,
    W: np.ndarray,
    gain_slope: float,
    starts: list[np.ndarray],
    n_intervals: int,
    use_static_fi: bool,
    use_lag: bool,
    use_poisson: bool,
    amps_grid: np.ndarray,
    rates_grid: np.ndarray,
    alpha_lag: float,
    noise_cov: np.ndarray | None,
    rho_1: float,
    seed: int,
) -> dict[str, Any]:
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(noise_cov + 1e-12 * np.eye(2)) if (noise_cov is not None and not use_poisson) else None
    innov_scale = math.sqrt(max(1.0 - rho_1 * rho_1, 0.0))

    n_sust, n_acq, n_clip_tot, n_steps_tot = 0, 0, 0, 0
    j_vals, occs, sust_flags, late_x_list = [], [], [], []

    for p0 in starts:
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep = 0.0
        xi_prev = (chol @ rng.normal(size=2)) if chol is not None else np.zeros(2, dtype=np.float64)
        r_pool_filt = np.zeros(4, dtype=np.float64)

        for step_idx in range(n_intervals):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            avail = trial_state != "ITI"
            u = _u_vec_8(p_np, v_np, available=avail)
            m_amps = CALIBRATED_G_D * (W @ u)

            if use_static_fi:
                r_target = np.interp(np.maximum(m_amps, 0.0), amps_grid, rates_grid)
            else:
                r_target = np.maximum(m_amps, 0.0) * (gain_slope * 60.0 / F0_DECODER)

            if use_lag:
                r_pool_filt = (1.0 - alpha_lag) * r_pool_filt + alpha_lag * r_target
                r_used = r_pool_filt
            else:
                r_used = r_target

            if use_poisson:
                counts = rng.poisson(np.maximum(r_used * (5.0 * DT_S), 0.0))
                r_real = counts / (5.0 * DT_S)
                ax = F0_DECODER * (r_real[0] - r_real[1]) / 60.0
                ay = F0_DECODER * (r_real[2] - r_real[3]) / 60.0
            else:
                ax = F0_DECODER * (r_used[0] - r_used[1]) / 60.0
                ay = F0_DECODER * (r_used[2] - r_used[3]) / 60.0
                if chol is not None:
                    xi_prev = rho_1 * xi_prev + innov_scale * (chol @ rng.normal(size=2))
                    if avail:
                        ax += float(xi_prev[0])
                        ay += float(xi_prev[1])

            if abs(ax) > 6.0 or abs(ay) > 6.0:
                n_clip_tot += 1
            act = np.clip(np.array([ax, ay], dtype=np.float64), -6.0, 6.0).astype(np.float32)
            u_np = np.asarray(act, dtype=np.float64)
            j_ep += (QX * float(np.dot(p_np, p_np)) + QV * float(np.dot(v_np, v_np)) + QU * float(np.dot(u_np, u_np))) * DT_S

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

            r = float(math.hypot(float(p_c[0]), float(p_c[1])))
            if avail and r <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ITI":
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state, iti_cnt = "ACQUISITION", 0
            elif trial_state == "ACQUISITION":
                if r <= ACQ_RADIUS:
                    trial_state, act_cnt, ever_acq = "ACTIVE", 0, True
            elif trial_state == "ACTIVE":
                if r > ACQ_RADIUS:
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
        "late_var_x": float(0.5 * (np.var(late_x[:, 0]) + np.var(late_x[:, 1]))),
    }


def _iso_kp_kd_from_dw(dW: np.ndarray) -> tuple[float, float]:
    # Motor pool 0 (+x) wants -x, -v (indices 1, 3) -> +W[0,1], +W[0,3]; pool 1 (-x) wants +x, +v (indices 0, 2) -> +W[1,0], +W[1,2]
    kp = 0.25 * (float(dW[0, 1]) + float(dW[1, 0]) + float(dW[2, 5]) + float(dW[3, 4]))
    kd = 0.25 * (float(dW[0, 3]) + float(dW[1, 2]) + float(dW[2, 7]) + float(dW[3, 6]))
    return kp, kd


def _replay_t4_forensics(
    runner: JitLifRunner,
    *,
    arm_name: str,
    w_norm_target: float,
    bounded_mod: bool,
    starts_train: list[np.ndarray],
    n_episodes: int = 30,
    seed: int = 2025,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    delay_steps = 3
    alpha_e = DT_S / 0.80
    eta0 = 4.50
    sigma_xi0 = 0.85
    av = 0.15
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    all_mod_raw: list[float] = []
    all_mod_tanh2: list[float] = []
    all_elig_kp: list[float] = []
    all_elig_kd: list[float] = []

    cf_dkp = {"unclipped_mod": 0.0, "symmetric_tanh_2": 0.0, "wider_tanh_6": 0.0, "zero_mean_clipped_mod": 0.0}
    cf_dkd = {"unclipped_mod": 0.0, "symmetric_tanh_2": 0.0, "wider_tanh_6": 0.0, "zero_mean_clipped_mod": 0.0}

    for ep in range(1, n_episodes + 1):
        p0 = starts_train[(ep - 1) % len(starts_train)]
        v0 = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=v0)
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_u_vec_8(p0, np.asarray(v0, dtype=np.float64), available=True)] * (delay_steps + 1)
        prev_v_lyap = 0.5 * float(np.dot(p0, p0)) + 0.5 * av * float(np.dot(v0, v0))

        ep_mods_t2: list[float] = []
        ep_eligs: list[np.ndarray] = []

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, sigma_xi0, size=4)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_from_motor(motor_amps, p_np, True)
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

            p_next = np.asarray(p_c, dtype=np.float64)
            v_next = np.asarray(v_c, dtype=np.float64)
            u_hist.pop(0)
            u_hist.append(_u_vec_8(p_next, v_next, available=True))

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del) * mask

            v_lyap_now = 0.5 * float(np.dot(p_next, p_next)) + 0.5 * av * float(np.dot(v_next, v_next))
            raw_rew = ((prev_v_lyap - v_lyap_now) / DT_S) / 5.0
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            mod_raw = raw_rew - r_bar
            mod_t2 = 2.0 * math.tanh(mod_raw / 2.0)
            mod_t6 = 6.0 * math.tanh(mod_raw / 6.0)

            ekp, ekd = _iso_kp_kd_from_dw(elig)
            all_mod_raw.append(mod_raw)
            all_mod_tanh2.append(mod_t2)
            all_elig_kp.append(ekp)
            all_elig_kd.append(ekd)
            ep_mods_t2.append(mod_t2)
            ep_eligs.append(elig.copy())

            scale = eta0 * DT_S
            for cname, mval in (("unclipped_mod", mod_raw), ("symmetric_tanh_2", mod_t2), ("wider_tanh_6", mod_t6)):
                cf_dkp[cname] += scale * mval * ekp
                cf_dkd[cname] += scale * mval * ekd

            mod_used = mod_t2 if bounded_mod else mod_raw
            raw_dw = scale * mod_used * elig * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            row_norms = np.linalg.norm(W_clip, axis=1, keepdims=True)
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
            prev_v_lyap = v_lyap_now

        ep_mean_t2 = float(np.mean(ep_mods_t2))
        for mt2, el in zip(ep_mods_t2, ep_eligs):
            ekp, ekd = _iso_kp_kd_from_dw(el)
            cf_dkp["zero_mean_clipped_mod"] += eta0 * DT_S * (mt2 - ep_mean_t2) * ekp
            cf_dkd["zero_mean_clipped_mod"] += eta0 * DT_S * (mt2 - ep_mean_t2) * ekd

    jp_end = _measure_4x8_jacobians(runner, W, beta=BETA, k_v=0.0)
    m_raw = np.asarray(all_mod_raw, dtype=np.float64)
    m_t2 = np.asarray(all_mod_tanh2, dtype=np.float64)
    e_kd = np.asarray(all_elig_kd, dtype=np.float64)
    skew_raw = float(np.mean(((m_raw - m_raw.mean()) / max(m_raw.std(), 1e-12)) ** 3))
    return {
        "arm_name": arm_name,
        "w_norm_target": w_norm_target,
        "bounded_mod": bounded_mod,
        "ep30_kp_iso": float(jp_end["kp_iso"]),
        "ep30_kd_iso": float(jp_end["kd_iso"]),
        "ep30_alpha": float(jp_end["max_real_eig_kv0"]),
        "mod_raw_stats": {
            "mean": float(np.mean(m_raw)),
            "sd": float(np.std(m_raw)),
            "skewness": skew_raw,
            "frac_gt_pos2": float(np.mean(m_raw > 2.0)),
            "frac_lt_neg2": float(np.mean(m_raw < -2.0)),
            "p99": float(np.percentile(m_raw, 99)),
            "p01": float(np.percentile(m_raw, 1)),
        },
        "mod_tanh2_stats": {
            "mean": float(np.mean(m_t2)),
            "sd": float(np.std(m_t2)),
            "mean_elig_kd": float(np.mean(e_kd)),
            "cov_raw_mod_elig_kd": float(np.mean((m_raw - m_raw.mean()) * (e_kd - e_kd.mean()))),
            "cov_tanh2_elig_kd": float(np.mean((m_t2 - m_t2.mean()) * (e_kd - e_kd.mean()))),
        },
        "counterfactual_delta_kp_raw": cf_dkp,
        "counterfactual_delta_kd_raw": cf_dkd,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    src_data = json.loads(IN_L2_JSON.read_text(encoding="utf-8"))
    W_l2 = np.asarray(src_data["part_a_l2_ep100_deficit"]["W_ep100"], dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")
    lif_slope = _calibrate_lif_slope(runner)

    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    amps_g, rates_g, alpha_lag, tau_lif_s = _measure_static_fi_and_lag(runner)

    b5_ref = _eval_spiking_and_measure_noise(runner, W=W_l2, starts=starts_20, n_intervals=500)
    sigma_u = np.asarray(b5_ref["noise_stats"]["Sigma_u"], dtype=np.float64)
    rho_1 = float(b5_ref["noise_stats"]["lag1_autocorr_rho1"])
    strat_gains = _measure_stratified_local_gains(runner, W_l2, starts_20, n_intervals=500)

    b0 = _eval_det_with_noise(
        W=W_l2, gain_slope=lif_slope, starts=starts_20, n_intervals=500,
        noise_cov=sigma_u, rho_1=rho_1, noise_scale=1.0, seed=202502,
    )
    b1 = _eval_bridge_surrogate(
        W=W_l2, gain_slope=lif_slope, starts=starts_20, n_intervals=500,
        use_static_fi=True, use_lag=False, use_poisson=False,
        amps_grid=amps_g, rates_grid=rates_g, alpha_lag=alpha_lag,
        noise_cov=sigma_u, rho_1=rho_1, seed=202502,
    )
    b2 = _eval_bridge_surrogate(
        W=W_l2, gain_slope=lif_slope, starts=starts_20, n_intervals=500,
        use_static_fi=False, use_lag=True, use_poisson=False,
        amps_grid=amps_g, rates_grid=rates_g, alpha_lag=alpha_lag,
        noise_cov=sigma_u, rho_1=rho_1, seed=202502,
    )
    b3 = _eval_bridge_surrogate(
        W=W_l2, gain_slope=lif_slope, starts=starts_20, n_intervals=500,
        use_static_fi=False, use_lag=False, use_poisson=True,
        amps_grid=amps_g, rates_grid=rates_g, alpha_lag=alpha_lag,
        noise_cov=None, rho_1=0.0, seed=202502,
    )
    b4 = _eval_bridge_surrogate(
        W=W_l2, gain_slope=lif_slope, starts=starts_20, n_intervals=500,
        use_static_fi=True, use_lag=True, use_poisson=True,
        amps_grid=amps_g, rates_grid=rates_g, alpha_lag=alpha_lag,
        noise_cov=None, rho_1=0.0, seed=202502,
    )

    bridge_conds = {
        "B0_linear_colored_noise": b0,
        "B1_static_fI_nonlinearity_colored_noise": b1,
        "B2_linear_plus_lif_lag_colored_noise": b2,
        "B3_linear_plus_discrete_poisson_noise": b3,
        "B4_static_fI_plus_lag_plus_poisson": b4,
        "B5_native_spiking_C1": b5_ref,
    }
    b0_flags = b0["sustained_flags"]
    b5_flags = b5_ref["sustained_flags"]
    for cname, cdict in bridge_conds.items():
        cdict["vs_B0"] = _mcnemar_exact(b0_flags, cdict["sustained_flags"])
        cdict["vs_B5"] = _mcnemar_exact(b5_flags, cdict["sustained_flags"])

    # Part 2: T0/T1/T2 matched-trajectory forensics (episodes 1..30)
    starts_train = _dev_starts_2025(12)
    t4_forensics = {
        "T0_baseline_L0": _replay_t4_forensics(
            runner, arm_name="T0_baseline_L0", w_norm_target=2.4, bounded_mod=False,
            starts_train=starts_train, n_episodes=30, seed=args.seed,
        ),
        "T1_headroom_only": _replay_t4_forensics(
            runner, arm_name="T1_headroom_only", w_norm_target=3.2, bounded_mod=False,
            starts_train=starts_train, n_episodes=30, seed=args.seed,
        ),
        "T2_headroom_plus_bounded_mod": _replay_t4_forensics(
            runner, arm_name="T2_headroom_plus_bounded_mod", w_norm_target=3.2, bounded_mod=True,
            starts_train=starts_train, n_episodes=30, seed=args.seed,
        ),
    }

    out = {
        "schema": "fixation_stage1_spiking_realization_and_t4_forensics_v1",
        "seed_used": int(args.seed),
        "held_out_seed_2026_touched": False,
        "jit_equivalence_check": jit_eq,
        "total_gpu_wall_s": float(time.perf_counter() - t0),
        "part1_spiking_realization_bridge": {
            "lif_characterization": {
                "alpha_lag_first_step_frac": alpha_lag,
                "tau_lif_s": tau_lif_s,
                "amps_grid": amps_g.tolist(),
                "rates_grid_hz": rates_g.tolist(),
                "stratified_local_gains": strat_gains,
            },
            "conditions": bridge_conds,
        },
        "part2_t4_negative_damping_forensics": t4_forensics,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE wall={out['total_gpu_wall_s']:.2f}s B0..B5={[c['sustained_fixation_rate'] for c in bridge_conds.values()]}")


if __name__ == "__main__":
    main()
