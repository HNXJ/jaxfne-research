#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 7: Fable Coauthor P0 Experimental Resolution.

Strictly development seeds [2018..2025] ONLY (seed 2026 strictly locked; k_v = 0.0 on all
non-oracle motor arms; ZERO stimulus omissions).

Executes 4 bounded packages:
  Part 1: De-confounded causal pulse-4 controls (7 arms x 6 pulse amplitudes, n=8 seeds)
          including U2s_Plastic_RNN_SpikingPool, U3a_WithinEpoch_Shuffled_M2,
          U3b_Static_RNN_M3c_SameReadout, and U3c_Constant_Carrier_SameReadout.
  Part 2: Real open-loop measured describing function of actual C2, C3, C4, and
          C4_Symmetrized controllers across A in {0.25..1.50} and f in {0.5..4.0 Hz}.
  Part 3: Multi-seed (8 seeds x 200 trials) 6-controller ladder (with C1 effort) and
          full 5-arm consolidation audit (A0..A4).
  Part 4: De-confounded plastic RNN (8 independent streams, counterbalanced epoch order,
          variance/SD stats, one-trial-back P4 control, CV p-values) + same-session
          unified plastic 960-reward MVUE & moving-block bootstrap audit.

Outputs:
  results/fixation_boat/fixation_glo_phase7_fable_p0_v1.json
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase7_fable_p0_v1.json"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
T2_GAIN_DIFF = 8.0


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _t2_psi(ff: np.ndarray, fs1: np.ndarray) -> np.ndarray:
    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
    return np.concatenate([ff, on1, off1])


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


def _run_parts_2_and_3_motor(p4: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Part 2 (real open-loop describing fn), Part 3 (8x200 ladder + 5-arm consolidation), and 960r session."""
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stability_plasticity_and_variance import _arm_schedule
    from run_fixation_stage1_dev_qualification import (
        ACQ_RADIUS,
        CALIBRATED_G_D,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        _encode_u,
        build_dev100,
    )

    for s in DEV_SEEDS_8:
        _guard_seed(s)

    def _plant_step(p: np.ndarray, v: np.ndarray, act: np.ndarray, *, beta: float, mass: float) -> tuple[np.ndarray, np.ndarray]:
        a = (act - beta * v) / mass
        return p + DT_S * v + 0.5 * (DT_S ** 2) * a, v + DT_S * a

    import jax
    import jax.numpy as jnp
    model = build_dev100()
    runner = JitLifRunner(model)
    _vmap_step0 = jax.jit(jax.vmap(lambda d: runner._jit_fn(d, None)))
    _vmap_stepn = jax.jit(jax.vmap(lambda d, st: runner._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))

    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    # Symmetrized W_t2 across +x/-x and +y/-y opponent pairs to test bias/asymmetry hypothesis
    W_sym = W_t2.copy()
    for c_pos, c_neg in ((0, 2), (4, 6), (8, 10)):
        m0 = 0.5 * (W_sym[0, c_pos] + W_sym[1, c_neg])
        m1 = 0.5 * (W_sym[1, c_pos] + W_sym[0, c_neg])
        W_sym[0, c_pos], W_sym[1, c_neg] = m0, m0
        W_sym[1, c_pos], W_sym[0, c_neg] = m1, m1
    for c_pos, c_neg in ((1, 3), (5, 7), (9, 11)):
        m2 = 0.5 * (W_sym[2, c_pos] + W_sym[3, c_neg])
        m3 = 0.5 * (W_sym[3, c_pos] + W_sym[2, c_neg])
        W_sym[2, c_pos], W_sym[3, c_neg] = m2, m2
        W_sym[3, c_pos], W_sym[2, c_neg] = m3, m3

    af, as1 = DT_S / 0.020, DT_S / 0.100

    # Deterministic rate-based LUT for C3
    amp_grid = np.linspace(-1.5, 4.0, 23)
    obs_rates = []
    for a in amp_grid:
        st_tmp = None
        rs = []
        for _ in range(12):
            drv = _build_drive_compensated(np.array([a, 0.0, 0.0, 0.0]), np.zeros(2), True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, st_tmp = runner.step_interval(drv, st_tmp)
            rs.append(float(spk[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
        obs_rates.append(float(np.mean(rs[3:])))

    def _det_pool_rates(motor_amps: np.ndarray) -> np.ndarray:
        return np.interp(motor_amps, amp_grid, obs_rates)

    # --- PART 2: Real open-loop measured describing function ---
    print("[Part 2] Measuring real open-loop describing function of C2, C3, C4, C4_sym...", flush=True)
    amps_df = [0.25, 0.50, 1.00, 1.50]
    freqs_df = [0.5, 1.0, 2.0, 4.0]
    df_results: dict[str, Any] = {}
    dur_df_s = 4.0
    n_df = int(round(dur_df_s / DT_S))
    discard_df = int(round(1.0 / DT_S))

    for cname in ("C2_Causal_Filtered_PD", "C3_Rate_Based_Opponent_ON_OFF", "C4_Frozen_Spiking_ON_OFF", "C4_Symmetrized_Spiking_ON_OFF"):
        df_results[cname] = {}
        W_u = W_sym if cname == "C4_Symmetrized_Spiking_ON_OFF" else W_t2
        offs_u = np.zeros_like(RECRUIT_OFFSETS) if cname == "C4_Symmetrized_Spiking_ON_OFF" else RECRUIT_OFFSETS
        for freq in freqs_df:
            fkey = f"f_{freq}Hz"
            df_results[cname][fkey] = {}
            for amp in amps_df:
                t_arr = np.arange(n_df, dtype=np.float64) * DT_S
                px_arr = amp * np.sin(2.0 * math.pi * freq * t_arr)
                up0 = _encode_u(np.array([px_arr[0], 0.0]), case="case2", available=True)
                ff, fs1 = up0.copy(), up0.copy()
                lst = None
                u_out = np.zeros(n_df, dtype=np.float64)
                for st in range(n_df):
                    p_now = np.array([px_arr[st], 0.0], dtype=np.float64)
                    up_now = _encode_u(p_now, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    if cname == "C2_Causal_Filtered_PD":
                        pos_err_est = np.array([ff[0] - ff[2], ff[1] - ff[3]], dtype=np.float64) * 3.0
                        diff_vec = T2_GAIN_DIFF * (ff - fs1)
                        vel_est = np.array([diff_vec[0] - diff_vec[2], diff_vec[1] - diff_vec[3]], dtype=np.float64) * 3.0
                        act = np.clip(-3.2 * pos_err_est - 1.6 * vel_est, -6.0, 6.0)
                    elif cname == "C3_Rate_Based_Opponent_ON_OFF":
                        psi = _t2_psi(ff, fs1)
                        rts = _det_pool_rates(CALIBRATED_G_D * (W_u @ psi))
                        act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                    else:
                        psi = _t2_psi(ff, fs1)
                        drv = _build_drive_compensated(CALIBRATED_G_D * (W_u @ psi), p_now, True, pool_offsets=offs_u, sched_gain=0.0)
                        spk, lst = runner.step_interval(drv, lst)
                        rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                        act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                    u_out[st] = float(act[0])

                # Fundamental Fourier projection on steady-state window [discard_df:]
                t_ss = t_arr[discard_df:]
                u_ss = u_out[discard_df:]
                dc_bias = float(np.mean(u_ss))
                c1 = (2.0 / u_ss.size) * np.sum(u_ss * np.exp(-1j * 2.0 * math.pi * freq * t_ss))
                # Input is A * sin(w t) = A * Im(e^{iwt}) => positive-gain -G * sin(wt + phi) corresponds to i * c1
                # Transfer G(A, w) = U_1 / X_1 where X_1 = A / (1j) => G = 1j * c1 / A
                g_complex = (1j * c1) / amp
                mag = float(abs(g_complex))
                phase_deg = float(np.rad2deg(np.angle(-g_complex)))  # phase relative to negative feedback -p
                df_results[cname][fkey][f"A_{amp}"] = {"gain_mag": mag, "phase_lag_deg_vs_negfb": phase_deg, "dc_bias": dc_bias}
        print(f"  DF {cname} at f=2.0Hz, A=1.0: gain={df_results[cname]['f_2.0Hz']['A_1.0']['gain_mag']:.3f}, phase={df_results[cname]['f_2.0Hz']['A_1.0']['phase_lag_deg_vs_negfb']:.1f} deg, bias={df_results[cname]['f_2.0Hz']['A_1.0']['dc_bias']:+.3f}", flush=True)

    # --- PART 3: Multi-seed (8 seeds x 200 trials) 6-controller ladder + 5-arm consolidation ---
    print("[Part 3] Running 8-seed x 200-trial 6-controller ladder & 5-arm consolidation...", flush=True)
    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
    ]

    def _eval_ctrl_seed(ctrl_name: str, seed_val: int, beta: float, mass: float, delay_steps: int, *, W_ovr: np.ndarray | None = None, n_trials: int = 200) -> dict[str, float]:
        rng_e = np.random.default_rng(seed_val + 18800 + int(round(beta * 100 + mass * 10 + delay_steps)))
        thetas = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        dists = rng_e.normal(0.0, 0.45, size=(n_trials, tot_steps, 2))
        W_use = W_t2 if W_ovr is None else W_ovr

        p = np.stack([2.5 * np.cos(thetas), 2.5 * np.sin(thetas)], axis=1)
        v = np.zeros((n_trials, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        lst_b = None

        def _enc_batch(pa: np.ndarray) -> np.ndarray:
            x, y = pa[:, 0], pa[:, 1]
            arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
            return arr / (arr + 1.0)

        ff = _enc_batch(p)
        fs1 = ff.copy()
        acq_ok = np.zeros(n_trials, dtype=bool)
        hold_ok = np.ones(n_trials, dtype=bool)
        u2_sum = np.zeros(n_trials, dtype=np.float64)
        sp_tot = np.zeros(n_trials, dtype=np.float64)
        nonmotor_idx = np.arange(20, 80)

        for st in range(tot_steps):
            p_obs = p_buf[0]
            up_now = _enc_batch(p_obs)
            ff = (1.0 - af) * ff + af * up_now
            fs1 = (1.0 - as1) * fs1 + as1 * up_now
            if ctrl_name == "C1_Exact_Velocity_PD_Oracle":
                act = np.clip(-3.5 * p_obs - 2.2 * v, -6.0, 6.0)
            elif ctrl_name == "C2_Causal_Filtered_PD":
                pos_err_est = np.stack([ff[:, 0] - ff[:, 2], ff[:, 1] - ff[:, 3]], axis=1) * 3.0
                diff_vec = T2_GAIN_DIFF * (ff - fs1)
                vel_est = np.stack([diff_vec[:, 0] - diff_vec[:, 2], diff_vec[:, 1] - diff_vec[:, 3]], axis=1) * 3.0
                act = np.clip(-3.2 * pos_err_est - 1.6 * vel_est, -6.0, 6.0)
            elif ctrl_name == "C3_Rate_Based_Opponent_ON_OFF":
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                rts = _det_pool_rates(CALIBRATED_G_D * (psi @ W_use.T))
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
            else:
                if ctrl_name == "C0_Position_only_P":
                    motor_amps = CALIBRATED_G_D * 1.5 * (ff @ W_t2[:, :4].T)
                else:
                    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                    psi = np.concatenate([ff, on1, off1], axis=1)
                    motor_amps = CALIBRATED_G_D * (psi @ W_use.T)
                drv = np.zeros((n_trials, 100), dtype=np.float32)
                e_dist = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv[:, nonmotor_idx] = (CALIBRATED_G_D * e_dist / (e_dist + 1.0))[:, None]
                for m_idx, pool in enumerate(MOTOR_POOLS):
                    drv[:, pool] = np.maximum(0.0, motor_amps[:, m_idx : m_idx + 1] + RECRUIT_OFFSETS[None, :])
                out_b = _vmap_step0(jnp.asarray(drv)) if lst_b is None else _vmap_stepn(jnp.asarray(drv), lst_b)
                spk_b = np.asarray(out_b["spikes"], dtype=np.float64)
                lst_b = out_b["lif_state"]
                sp_tot += np.sum(spk_b, axis=(1, 2))
                rts = np.stack([np.sum(spk_b[:, :, pool], axis=(1, 2)) / (5.0 * DT_S) for pool in MOTOR_POOLS], axis=1)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)

            a_p = (act + dists[:, st, :] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
            v = v + DT_S * a_p
            p_buf.append(p.copy())
            p_buf.pop(0)
            rn = np.hypot(p[:, 0], p[:, 1])
            u2_sum += np.sum(act ** 2, axis=1)
            if st == 149:
                acq_ok = rn <= ACQ_RADIUS
            elif st >= 175:
                hold_ok &= (rn <= ACQ_RADIUS)
        return {
            "valid_rate": float(np.mean(acq_ok & hold_ok)),
            "effort_u2": float(np.mean(u2_sum / tot_steps)),
            "spikes_per_trial": float(np.mean(sp_tot)),
        }

    # Helper to train any consolidation arm A1..A4 per seed & regime
    eta0 = 0.015
    c_ratio_anchor = float(np.mean([W_t2[1, 0], W_t2[0, 2], W_t2[3, 1], W_t2[2, 3]]) / max(
        np.mean([W_t2[1, 4], W_t2[0, 6], W_t2[3, 5], W_t2[2, 7]]) + np.mean([W_t2[0, 8], W_t2[1, 10], W_t2[2, 9], W_t2[3, 11]]), 1e-6
    ))

    def _adapt_arm_8seeds(arm_name: str, beta: float, mass: float, delay_steps: int) -> list[np.ndarray]:
        B_s = len(DEV_SEEDS_8)
        if arm_name == "A0_Frozen_ZeroShot":
            return [W_t2.copy() for _ in range(B_s)]
        Ws = np.broadcast_to(W_t2[None, :, :], (B_s, 4, 12)).copy()
        W_anc = W_t2.copy()
        W_commit = Ws.copy()
        rb = np.full(B_s, 0.50, dtype=np.float64)
        rb_pre = np.full(B_s, 0.50, dtype=np.float64)
        rngs = [np.random.default_rng(sv + 22000 + int(round(beta * 100 + mass * 10 + delay_steps))) for sv in DEV_SEEDS_8]
        nonmotor_a = np.arange(20, 80)

        for ep_o in range(51, 81):
            eta_o = np.zeros(B_s, dtype=np.float64)
            sig_o = np.zeros(B_s, dtype=np.float64)
            ths = np.zeros(B_s, dtype=np.float64)
            for si in range(B_s):
                eo, so = _arm_schedule("B6_local_synaptic_consolidation", ep_o, eta0, float(rb[si]))
                if arm_name == "A2_LowNoise_ExplorationGated":
                    eo *= 0.25
                    so *= 0.25
                elif arm_name == "A4_PerformanceGated_Consolidation":
                    eo *= 0.50
                    so *= 0.50
                eta_o[si], sig_o[si] = eo, so
                ths[si] = rngs[si].uniform(0.0, 2.0 * math.pi)
            p = np.stack([2.5 * np.cos(ths), 2.5 * np.sin(ths)], axis=1)
            v = np.zeros((B_s, 2), dtype=np.float64)
            p_buf = [p.copy() for _ in range(delay_steps + 1)]
            lst_b = None
            x0, y0 = p[:, 0], p[:, 1]
            arr0 = np.stack([np.maximum(x0, 0.0), np.maximum(y0, 0.0), np.maximum(-x0, 0.0), np.maximum(-y0, 0.0)], axis=1)
            ff = arr0 / (arr0 + 1.0)
            fs1 = ff.copy()
            e_tr = np.zeros_like(Ws)
            d_list = np.zeros((150, B_s), dtype=np.float64)
            v_abs_sum = np.zeros(B_s, dtype=np.float64)
            xis = np.stack([rngs[si].normal(0.0, sig_o[si], size=(150, 4)) for si in range(B_s)], axis=1)
            noises = np.stack([rngs[si].normal(0.0, 0.45, size=(150, 2)) for si in range(B_s)], axis=1)

            for st in range(150):
                p_obs = p_buf[0]
                xo, yo = p_obs[:, 0], p_obs[:, 1]
                arro = np.stack([np.maximum(xo, 0.0), np.maximum(yo, 0.0), np.maximum(-xo, 0.0), np.maximum(-yo, 0.0)], axis=1)
                up_now = arro / (arro + 1.0)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                motor_amps = CALIBRATED_G_D * (np.einsum("bij,bj->bi", Ws, psi) + xis[st])
                drv = np.zeros((B_s, 100), dtype=np.float32)
                e_dist = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv[:, nonmotor_a] = (CALIBRATED_G_D * e_dist / (e_dist + 1.0))[:, None]
                for m_idx, pool in enumerate(MOTOR_POOLS):
                    drv[:, pool] = np.maximum(0.0, motor_amps[:, m_idx : m_idx + 1] + RECRUIT_OFFSETS[None, :])
                out_b = _vmap_step0(jnp.asarray(drv)) if lst_b is None else _vmap_stepn(jnp.asarray(drv), lst_b)
                spk_b = np.asarray(out_b["spikes"], dtype=np.float64)
                lst_b = out_b["lif_state"]
                rts = np.stack([np.sum(spk_b[:, :, pool], axis=(1, 2)) / (5.0 * DT_S) for pool in MOTOR_POOLS], axis=1)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
                a_p = (act + noises[st] - beta * v) / mass
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
                v = v + DT_S * a_p
                p_buf.append(p.copy())
                p_buf.pop(0)
                d_list[st] = np.hypot(p[:, 0], p[:, 1])
                v_abs_sum += np.mean(np.abs(v), axis=1)
                e_tr = 0.90 * e_tr + np.einsum("bi,bj->bij", xis[st], psi)

            r_ep = -np.mean(d_list[-25:], axis=0) - 0.10 * (v_abs_sum / 150.0)
            for si in range(B_s):
                if arm_name == "A1_Unconstrained_Online":
                    Ws[si] = np.clip(Ws[si] + eta_o[si] * (r_ep[si] - rb[si]) * e_tr[si], 0.0, 2.5)
                elif arm_name == "A2_LowNoise_ExplorationGated":
                    Ws[si] = np.clip(Ws[si] + eta_o[si] * (r_ep[si] - rb[si]) * e_tr[si] - 0.01 * (Ws[si] - W_anc), 0.0, 2.5)
                elif arm_name == "A3_DampingRatio_Preserving_Online":
                    Ws[si] = np.clip(Ws[si] + eta_o[si] * (r_ep[si] - rb[si]) * e_tr[si], 0.0, 2.5)
                    W = Ws[si]
                    kp_m = float(np.mean([W[1, 0], W[0, 2], W[3, 1], W[2, 3]]))
                    kd_m = float(np.mean([W[1, 4], W[0, 6], W[3, 5], W[2, 7]]) + np.mean([W[0, 8], W[1, 10], W[2, 9], W[3, 11]]))
                    if kd_m > 1e-6 and kp_m / kd_m > c_ratio_anchor:
                        Ws[si, :, :4] *= (c_ratio_anchor * kd_m / kp_m)
                elif arm_name == "A4_PerformanceGated_Consolidation":
                    if r_ep[si] >= rb_pre[si] - 0.15:
                        W_cand = np.clip(Ws[si] + eta_o[si] * (r_ep[si] - rb[si]) * e_tr[si] - 0.01 * (Ws[si] - W_anc), 0.0, 2.5)
                        for row in range(4):
                            rn_c = float(np.linalg.norm(W_cand[row]))
                            rn_0 = float(np.linalg.norm(W_anc[row]))
                            if rn_c > 1.25 * rn_0:
                                W_cand[row] *= (1.25 * rn_0 / rn_c)
                        Ws[si] = W_cand
                        W_commit[si] = W_cand.copy()
                    else:
                        Ws[si] = W_commit[si].copy()
                    rb_pre[si] = 0.90 * rb_pre[si] + 0.10 * r_ep[si]
                rb[si] = 0.85 * rb[si] + 0.15 * r_ep[si]
        return [Ws[si].copy() for si in range(B_s)]

    w_cache: dict[tuple[str, float, float, int], list[np.ndarray]] = {}

    def _get_w_arm(arm_name: str, si: int, beta: float, mass: float, delay_steps: int) -> np.ndarray:
        key = (arm_name, beta, mass, delay_steps)
        if key not in w_cache:
            w_cache[key] = _adapt_arm_8seeds(arm_name, beta, mass, delay_steps)
        return w_cache[key][si]

    ladder_8x200: dict[str, Any] = {}
    for rname, beta, mass, d_st in regimes:
        ladder_8x200[rname] = {"beta": beta, "mass": mass, "delay_ms": d_st * 20, "controllers": {}}
        for cname in (
            "C0_Position_only_P",
            "C1_Exact_Velocity_PD_Oracle",
            "C2_Causal_Filtered_PD",
            "C3_Rate_Based_Opponent_ON_OFF",
            "C4_Frozen_Spiking_ON_OFF",
            "C5_Plastic_Spiking_ON_OFF_A4",
        ):
            per_s = []
            for si, s in enumerate(DEV_SEEDS_8):
                W_ovr = _get_w_arm("A4_PerformanceGated_Consolidation", si, beta, mass, d_st) if cname == "C5_Plastic_Spiking_ON_OFF_A4" else None
                per_s.append(_eval_ctrl_seed(cname, s, beta, mass, d_st, W_ovr=W_ovr, n_trials=200))
            ladder_8x200[rname]["controllers"][cname] = {
                "valid_rate": _mean_sem([x["valid_rate"] for x in per_s]),
                "effort_u2": _mean_sem([x["effort_u2"] for x in per_s]),
                "spikes_per_trial": _mean_sem([x["spikes_per_trial"] for x in per_s]),
            }
        print(f"  Ladder {rname}: C2={ladder_8x200[rname]['controllers']['C2_Causal_Filtered_PD']['valid_rate']['mean']:.3f}, C4={ladder_8x200[rname]['controllers']['C4_Frozen_Spiking_ON_OFF']['valid_rate']['mean']:.3f}, C5={ladder_8x200[rname]['controllers']['C5_Plastic_Spiking_ON_OFF_A4']['valid_rate']['mean']:.3f}", flush=True)

    # Full 5-arm consolidation audit across 4 regimes (n=8 seeds x 200 trials)
    cons_8x200: dict[str, Any] = {}
    for rname, beta, mass, d_st in (regimes[0], regimes[2], regimes[3], regimes[4]):
        cons_8x200[rname] = {}
        for aname in (
            "A0_Frozen_ZeroShot",
            "A1_Unconstrained_Online",
            "A2_LowNoise_ExplorationGated",
            "A3_DampingRatio_Preserving_Online",
            "A4_PerformanceGated_Consolidation",
        ):
            per_s = []
            for si, s in enumerate(DEV_SEEDS_8):
                W_a = _get_w_arm(aname, si, beta, mass, d_st)
                per_s.append(_eval_ctrl_seed("C4_Frozen_Spiking_ON_OFF", s, beta, mass, d_st, W_ovr=W_a, n_trials=200))
            cons_8x200[rname][aname] = {
                "valid_rate": _mean_sem([x["valid_rate"] for x in per_s]),
                "effort_u2": _mean_sem([x["effort_u2"] for x in per_s]),
            }

    # --- Same-session unified plastic 960-reward session (exact binary outcomes -> MVUE & block bootstrap) ---
    print("[Part 4b] Running same-session unified plastic 960-reward session...", flush=True)
    W_sess = W_t2.copy()
    W_anc = W_t2.copy()
    W_commit = W_t2.copy()
    rb_s, rb_pre_s = 0.50, 0.50
    rng_s = np.random.default_rng(2025 + 999)

    def _run_unified_block(n_target_rewards: int | None, max_attempts: int) -> dict[str, Any]:
        nonlocal W_sess, W_commit, rb_s, rb_pre_s
        outcomes: list[int] = []
        att = 0
        while (n_target_rewards is None and att < max_attempts) or (n_target_rewards is not None and sum(outcomes) < n_target_rewards and att < max_attempts):
            att += 1
            th = rng_s.uniform(0.0, 2.0 * math.pi)
            p = np.array([2.5 * math.cos(th), 2.5 * math.sin(th)], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()
            acq_ok, hold_ok = False, True
            e_tr = np.zeros_like(W_sess)
            d_list = []
            eta_o, sig_o = _arm_schedule("B6_local_synaptic_consolidation", 60, eta0, rb_s)
            eta_o *= 0.25
            sig_o *= 0.25
            for st in range(381):
                up_now = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                psi = _t2_psi(ff, fs1)
                xi = rng_s.normal(0.0, sig_o, size=4) if st < 150 else np.zeros(4)
                drv = _build_drive_compensated(CALIBRATED_G_D * (W_sess @ psi + xi), p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                p, v = _plant_step(p, v, act + rng_s.normal(0.0, 0.45, size=2), beta=0.50, mass=1.0)
                rn = math.hypot(float(p[0]), float(p[1]))
                if st < 150:
                    d_list.append(rn)
                    e_tr = 0.90 * e_tr + np.outer(xi, psi)
                if st == 149:
                    acq_ok = bool(rn <= ACQ_RADIUS)
                elif st >= 175 and rn > ACQ_RADIUS:
                    hold_ok = False
            ok = 1 if (acq_ok and hold_ok) else 0
            outcomes.append(ok)
            r_ep = -float(np.mean(d_list[-25:])) - 0.10 * float(np.mean(np.abs(v)))
            if r_ep >= rb_pre_s - 0.15:
                W_sess = np.clip(W_sess + eta_o * (r_ep - rb_s) * e_tr - 0.01 * (W_sess - W_anc), 0.0, 2.5)
                W_commit = W_sess.copy()
            else:
                W_sess = W_commit.copy()
            rb_pre_s = 0.90 * rb_pre_s + 0.10 * r_ep
            rb_s = 0.85 * rb_s + 0.15 * r_ep

        arr = np.asarray(outcomes, dtype=np.float64)
        n_att = arr.size
        k_rew = int(np.sum(arr))
        # Exact inverse-binomial MVUE (when stopped at k_rew) and Clopper-Pearson exact 95% CI
        p_mvue = float((k_rew - 1) / max(n_att - 1, 1)) if n_target_rewards is not None else float(k_rew / max(n_att, 1))
        ci_lo = float(stats.beta.ppf(0.025, k_rew, n_att - k_rew + 1)) if n_att > k_rew else 0.0
        ci_hi = float(stats.beta.ppf(0.975, k_rew + 1, max(n_att - k_rew, 1))) if n_att > k_rew else 1.0
        # Sample ACF lags 1..3
        acfs = {}
        x_c = arr - np.mean(arr)
        den = float(np.dot(x_c, x_c))
        for lag in (1, 2, 3):
            acfs[f"lag_{lag}"] = float(np.dot(x_c[:-lag], x_c[lag:]) / den) if den > 1e-12 else 0.0
        # Moving-block bootstrap (block lengths 5, 10, 20; 1,000 resamples)
        rng_b = np.random.default_rng(7777 + n_att)
        boot_cis = {}
        for blen in (5, 10, 20):
            n_blk = max(1, math.ceil(n_att / blen))
            starts = np.arange(0, max(1, n_att - blen + 1))
            rates_b = []
            for _ in range(1000):
                b_idx = rng_b.choice(starts, size=n_blk, replace=True)
                samp = np.concatenate([arr[bi: bi + blen] for bi in b_idx])[:n_att]
                rates_b.append(float(np.mean(samp)))
            boot_cis[f"block_{blen}"] = [float(np.percentile(rates_b, 2.5)), float(np.percentile(rates_b, 97.5))]
        roll_50 = [float(np.mean(arr[i: i + 50])) for i in range(0, max(1, n_att - 49), 10)]
        return {
            "rewards": k_rew,
            "attempts": n_att,
            "attempted_rate": float(k_rew / max(n_att, 1)),
            "p_mvue": p_mvue,
            "exact_ci95": [ci_lo, ci_hi],
            "sample_acf": acfs,
            "moving_block_bootstrap_95ci": boot_cis,
            "rolling_50_accuracy": roll_50,
        }

    unified_960r = {
        "Block_A": _run_unified_block(480, 1200),
        "Block_B": _run_unified_block(480, 1200),
        "RRRR": _run_unified_block(None, 120),
    }
    print(
        f"  Unified plastic 960r: Block A {unified_960r['Block_A']['rewards']}/{unified_960r['Block_A']['attempts']} "
        f"(MVUE={unified_960r['Block_A']['p_mvue']:.3f}), Block B {unified_960r['Block_B']['rewards']}/{unified_960r['Block_B']['attempts']}",
        flush=True,
    )
    return df_results, {"ladder_8x200": ladder_8x200, "consolidation_8x200": cons_8x200}, unified_960r


def _run_parts_1_and_4_rnn(p4: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Part 4a (de-confounded 8x8 plastic RNN) and Part 1 (7-arm causal pulse-4 dose-response)."""
    import jax
    import jax.numpy as jnp
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stage1_dev_qualification import (
        ACQ_RADIUS,
        CALIBRATED_G_D,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        _encode_u,
        build_dev100,
    )

    print("[Part 4a] Running de-confounded 8-seed x 8-stream counterbalanced plastic RNN...", flush=True)
    S = len(DEV_SEEDS_8)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    dur_p = float(int(round(SLOT_DURATION_MS["p1"])))
    dur_d = float(int(round(SLOT_DURATION_MS["d1"])))
    f_a = generate_grating_frames(bank, duration_ms=dur_p, theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_b = generate_grating_frames(bank, duration_ms=dur_p, theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_d = generate_grating_frames(bank, duration_ms=dur_d, contrast=0.0)
    r_a = np.asarray(generate_lgn_rates(bank, f_a), dtype=np.float64)
    r_b = np.asarray(generate_lgn_rates(bank, f_b), dtype=np.float64)
    r_d = np.asarray(generate_lgn_rates(bank, f_d), dtype=np.float64)

    n_e, n_pv, n_sst = 100, 30, 30
    n_ea, n_v1 = 50, 160
    n_re, n_ri, n_rec = 80, 20, 100

    # Build LGN quadrature weights (identical to Phase 6)
    ux, uy = bank.unit_x_deg, bank.unit_y_deg
    utype = np.array(bank.unit_type)
    sf_rad = 2.0 * math.pi * 0.04
    is_son = utype == "sON"
    phases = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
    env = np.exp(-(ux ** 2 + uy ** 2) / (2.0 * 9.0 ** 2))

    def _quad_bank(theta_deg: float) -> np.ndarray:
        th = math.radians(theta_deg)
        proj = math.cos(th) * ux + math.sin(th) * uy
        cols = []
        for phi in phases:
            g = np.cos(sf_rad * proj + phi) * env
            g = g.copy()
            g[is_son] -= float(np.mean(g[is_son]))
            g[~is_son] -= float(np.mean(g[~is_son]))
            cols.append(np.where(is_son, g, -g))
        return np.stack(cols, axis=1)

    w_qa, w_qb = _quad_bank(45.0), _quad_bank(135.0)
    raw_pref = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ w_qa), axis=-1)))
    raw_null = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ w_qb), axis=-1)))
    scale = 0.065 / max(0.5 * (raw_pref + raw_null), 1e-12)
    w_qa *= scale
    w_qb *= scale
    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)
    theta_tc = 0.015
    rng_test = np.random.default_rng(12345)
    sp_a, sp_b = rng_test.poisson(r_a * 1e-3), rng_test.poisson(r_b * 1e-3)
    raw_aa = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ w_qa, axis=0) - theta_tc), axis=-1)))
    raw_bb = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ w_qb, axis=0) - theta_tc), axis=-1)))
    post_scale = 0.065 / max(0.5 * (raw_aa + raw_bb), 1e-12)

    W_e_pv, W_e_sst, W_pv_e, W_sst_e = [], [], [], []
    W_v1_rec, W_rec_ee, W_rec_ei, W_rec_ie = [], [], [], []
    for s in DEV_SEEDS_8:
        rng = np.random.default_rng(s + 81000)
        W_e_pv.append(((rng.random((n_e, n_pv)) < 0.25) * rng.uniform(0.06, 0.14, size=(n_e, n_pv))).astype(np.float32))
        W_e_sst.append(((rng.random((n_e, n_sst)) < 0.20) * rng.uniform(0.05, 0.11, size=(n_e, n_sst))).astype(np.float32))
        W_pv_e.append(((rng.random((n_pv, n_e)) < 0.30) * rng.uniform(0.08, 0.16, size=(n_pv, n_e))).astype(np.float32))
        W_sst_e.append(((rng.random((n_sst, n_e)) < 0.25) * rng.uniform(0.06, 0.13, size=(n_sst, n_e))).astype(np.float32))
        W_v1_rec.append(((rng.random((n_e, n_rec)) < 0.18) * rng.uniform(0.04, 0.09, size=(n_e, n_rec))).astype(np.float32))
        W_rec_ee.append(((rng.random((n_re, n_re)) < 0.15) * rng.uniform(0.03, 0.07, size=(n_re, n_re))).astype(np.float32))
        W_rec_ei.append(((rng.random((n_re, n_ri)) < 0.20) * rng.uniform(0.05, 0.10, size=(n_re, n_ri))).astype(np.float32))
        W_rec_ie.append(((rng.random((n_ri, n_re)) < 0.30) * rng.uniform(0.06, 0.12, size=(n_ri, n_re))).astype(np.float32))

    W_e_pv_j = jnp.asarray(np.stack(W_e_pv))
    W_e_sst_j = jnp.asarray(np.stack(W_e_sst))
    W_pv_e_j = jnp.asarray(np.stack(W_pv_e))
    W_sst_e_j = jnp.asarray(np.stack(W_sst_e))
    W_v1_rec_j = jnp.asarray(np.stack(W_v1_rec))
    W_rec_ee_j = jnp.asarray(np.stack(W_rec_ee))
    W_rec_ei_j = jnp.asarray(np.stack(W_rec_ei))
    W_rec_ie_init = jnp.asarray(np.stack(W_rec_ie))

    dt_f32 = jnp.float32(1.0)
    tau_v1_j, tau_rec_j = jnp.float32(20.0), jnp.float32(20.0)
    decay_ampa = jnp.exp(-dt_f32 / jnp.float32(5.0))
    decay_pv = jnp.exp(-dt_f32 / jnp.float32(5.0))
    decay_sst = jnp.exp(-dt_f32 / jnp.float32(15.0))
    decay_nmda_rec = jnp.exp(-dt_f32 / jnp.float32(120.0))
    decay_inh_rec = jnp.exp(-dt_f32 / jnp.float32(8.0))

    @jax.jit
    def _run_slot_jit(state, drv_a_slot, drv_b_slot, W_ie_j, key_slot, apply_std: bool):
        def _step(carry, xs):
            v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std = carry
            da, db, ms_idx = xs
            k1, k2 = jax.random.split(jax.random.fold_in(key_slot, ms_idx), 2)
            tc_a, tc_b = da * x_std[:, 0], db * x_std[:, 1]
            x_std = jnp.stack([
                jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
            ], axis=1)
            bg_v1 = jax.random.poisson(k1, 0.05, shape=(S, n_v1)).astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1 * decay_ampa
            g_pv_v1 = g_pv_v1 * decay_pv
            g_sst_v1 = g_sst_v1 * decay_sst
            g_ampa_v1 = g_ampa_v1.at[:, :n_ea].add((2.2 * tc_a + 0.15 * tc_b)[:, None] + 0.15 * bg_v1[:, :n_ea])
            g_ampa_v1 = g_ampa_v1.at[:, n_ea:n_e].add((2.2 * tc_b + 0.15 * tc_a)[:, None] + 0.15 * bg_v1[:, n_ea:n_e])
            g_ampa_v1 = g_ampa_v1.at[:, n_e:].add(0.15 * bg_v1[:, n_e:])
            i_syn_v1 = g_ampa_v1 * (0.0 - v_v1)
            i_syn_v1 = i_syn_v1.at[:, :n_e].add((g_pv_v1 + g_sst_v1) * (-80.0 - v_v1[:, :n_e]))
            act_v1 = ref_v1 == 0
            v_v1 = jnp.where(act_v1, v_v1 + (-(v_v1 + 70.0) + i_syn_v1 + 11.5) * (dt_f32 / tau_v1_j), -65.0)
            sp_v1 = act_v1 & (v_v1 >= -50.0)
            v_v1 = jnp.where(sp_v1, -65.0, v_v1)
            ref_v1 = jnp.where(sp_v1, 2, jnp.maximum(0, ref_v1 - 1))

            sp_e, sp_pv, sp_sst = sp_v1[:, :n_e].astype(jnp.float32), sp_v1[:, n_e:n_e + n_pv].astype(jnp.float32), sp_v1[:, n_e + n_pv:].astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1.at[:, n_e:n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_e_pv_j))
            g_ampa_v1 = g_ampa_v1.at[:, n_e + n_pv:].add(jnp.einsum("si,sij->sj", sp_e, W_e_sst_j))
            g_pv_v1 = g_pv_v1 + jnp.einsum("si,sij->sj", sp_pv, W_pv_e_j)
            g_sst_v1 = g_sst_v1 + jnp.einsum("si,sij->sj", sp_sst, W_sst_e_j)

            bg_rec = jax.random.poisson(k2, 0.05, shape=(S, n_rec)).astype(jnp.float32)
            v1_to_rec = jnp.einsum("si,sij->sj", sp_e, W_v1_rec_j)
            g_ampa_rec = g_ampa_rec * decay_ampa + v1_to_rec + 0.045 * bg_rec
            g_nmda_rec = g_nmda_rec * decay_nmda_rec + 0.08 * v1_to_rec
            g_inh_rec = g_inh_rec * decay_inh_rec

            i_rec = (g_ampa_rec + g_nmda_rec) * (0.0 - v_rec)
            i_rec = i_rec.at[:, :n_re].add(g_inh_rec * (-80.0 - v_rec[:, :n_re]))
            act_rec = ref_rec == 0
            v_rec = jnp.where(act_rec, v_rec + (-(v_rec + 70.0) + i_rec + 19.5) * (dt_f32 / tau_rec_j), -65.0)
            sp_rec = act_rec & (v_rec >= -50.0)
            v_rec = jnp.where(sp_rec, -65.0, v_rec)
            ref_rec = jnp.where(sp_rec, 2, jnp.maximum(0, ref_rec - 1))

            sp_re, sp_ri = sp_rec[:, :n_re].astype(jnp.float32), sp_rec[:, n_re:].astype(jnp.float32)
            g_ampa_rec = g_ampa_rec.at[:, :n_re].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ee_j))
            g_ampa_rec = g_ampa_rec.at[:, n_re:].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ei_j))
            g_inh_rec = g_inh_rec + jnp.einsum("si,sij->sj", sp_ri, W_ie_j)
            return (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std), (
                jnp.sum(sp_e, axis=1), sp_re, sp_ri
            )
        return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, jnp.arange(drv_a_slot.shape[1])))

    # 8 independent stimulus streams, counterbalanced epoch order (4 seeds: Ep1->Ep2->Ep3, 4 seeds: Ep3->Ep1->Ep2)
    streams_per_seed: list[list[tuple[str, ...]]] = []
    epoch_labels_per_seed: list[list[str]] = []
    for si, s_val in enumerate(DEV_SEEDS_8):
        rng_seq = np.random.default_rng(91000 + s_val)
        ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(80)]
        ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(80)]
        ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(80)]
        if si % 2 == 0:
            streams_per_seed.append(ep1 + ep2 + ep3)
            epoch_labels_per_seed.append(["ep1"] * 80 + ["ep2"] * 80 + ["ep3"] * 80)
        else:
            streams_per_seed.append(ep3 + ep1 + ep2)
            epoch_labels_per_seed.append(["ep3"] * 80 + ["ep1"] * 80 + ["ep2"] * 80)

    slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]

    def _run_rnn_arm(W_ie_fixed: jnp.ndarray, *, plastic: bool) -> tuple[dict[str, Any], jnp.ndarray, list[dict[str, Any]]]:
        rng_lgn = np.random.default_rng(95001)
        key_s = jax.random.PRNGKey(95001)
        state = (
            jnp.full((S, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((S, n_v1), dtype=jnp.int32),
            jnp.zeros((S, n_v1), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.full((S, n_rec), -68.0, dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.int32),
            jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_re), dtype=jnp.float32),
            jnp.ones((S, 2), dtype=jnp.float32),
        )
        W_ie_j = W_ie_fixed
        w_ie_accum = np.zeros((S, n_ri, n_re), dtype=np.float64)
        step_ctr = 0
        trial_recs = []

        for ti in range(240):
            p4_re_neurons = np.zeros((S, n_re))
            d3_re_neurons = np.zeros((S, n_re))
            # Build per-seed slot drive for slot p1..p4
            for sname, r_fixed in slot_order:
                if sname.startswith("p"):
                    p_idx = int(sname[1]) - 1
                    n_ms = r_a.shape[0]
                    drv_a_l, drv_b_l = [], []
                    for si in range(S):
                        tok = streams_per_seed[si][ti][p_idx]
                        if tok == "X" or tok == STIMULUS_OMITTED:
                            raise RuntimeError("OMISSION FIREWALL VIOLATION!")
                        rm = r_a if tok == "A" else r_b
                        lgn_sp = rng_lgn.poisson(rm * 1e-3)
                        za = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qa, axis=0)
                        zb = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qb, axis=0)
                        drv_a_l.append(post_scale * np.sum(np.maximum(0.0, za - theta_tc), axis=-1))
                        drv_b_l.append(post_scale * np.sum(np.maximum(0.0, zb - theta_tc), axis=-1))
                    drv_a = jnp.asarray(np.stack(drv_a_l), dtype=jnp.float32)
                    drv_b = jnp.asarray(np.stack(drv_b_l), dtype=jnp.float32)
                else:
                    n_ms = r_fixed.shape[0]
                    lgn_sp = rng_lgn.poisson(np.broadcast_to(r_fixed[None, :, :] * 1e-3, (S, n_ms, r_fixed.shape[1])))
                    za = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qa, axis=1)
                    zb = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qb, axis=1)
                    drv_a = jnp.asarray(post_scale * np.sum(np.maximum(0.0, za - theta_tc), axis=-1), dtype=jnp.float32)
                    drv_b = jnp.asarray(post_scale * np.sum(np.maximum(0.0, zb - theta_tc), axis=-1), dtype=jnp.float32)
                state, (cv1, spre, spri) = _run_slot_jit(state, drv_a, drv_b, W_ie_j, jax.random.fold_in(key_s, step_ctr), sname.startswith("p"))
                step_ctr += 1
                if sname == "d3":
                    d3_re_neurons = np.sum(np.asarray(spre[:, -150:, :], dtype=np.float64), axis=1) / 0.150
                if sname == "p4":
                    r_e_slot = np.sum(np.asarray(spre, dtype=np.float64), axis=0) / 0.531
                    r_i_slot = np.sum(np.asarray(spri, dtype=np.float64), axis=0) / 0.531
                    p4_re_neurons = r_e_slot
                    if plastic:
                        r_e_j = jnp.asarray(r_e_slot, dtype=jnp.float32)
                        r_i_j = jnp.asarray(r_i_slot, dtype=jnp.float32)
                        dw = 0.00018 * jnp.einsum("si,sj->sij", r_i_j, r_e_j - 12.0) - 0.08 * (W_ie_j - W_rec_ie_init)
                        W_ie_j = jnp.clip(W_ie_j + dw, 0.0, 0.25)
            w_ie_accum += np.asarray(W_ie_j, dtype=np.float64)
            trial_recs.append({
                "ti": ti,
                "epochs": [epoch_labels_per_seed[si][ti] for si in range(S)],
                "seqs": ["".join(streams_per_seed[si][ti]) for si in range(S)],
                "prev_p4": [streams_per_seed[si][ti - 1][3] if ti >= 1 else "" for si in range(S)],
                "re_mean": np.mean(p4_re_neurons, axis=1),
                "re_neurons": p4_re_neurons,
                "d3_re_neurons": d3_re_neurons,
            })

        # Compute variance stats, matched-history Hz & SD effect, one-trial-back P4 control, and CV p-values
        all_re = np.stack([r["re_neurons"] for r in trial_recs], axis=1)  # (S, 240, n_re)
        all_mean = np.stack([r["re_mean"] for r in trial_recs], axis=1)    # (S, 240)
        per_neu_sd = [float(np.std(np.mean(all_re[si], axis=0), ddof=1)) for si in range(S)]
        tr_var = [float(np.var(all_mean[si], ddof=1)) for si in range(S)]
        tr_sd = [math.sqrt(v) for v in tr_var]
        pw_cov = [float((np.sum(np.cov(all_re[si].T)) - np.trace(np.cov(all_re[si].T))) / max(n_re * (n_re - 1), 1)) for si in range(S)]

        mh_hz, mh_sd, mh_prev_a, mh_prev_b = [], [], [], []
        cv_even_pop, cv_cross_pop = [], []
        for si in range(S):
            ep1_recs = [r for r in trial_recs if r["epochs"][si] == "ep1"][15:]
            ep2_recs = [r for r in trial_recs if r["epochs"][si] == "ep2"][15:]
            ep3_recs = [r for r in trial_recs if r["epochs"][si] == "ep3"]
            aaab_1 = [r for r in ep1_recs if r["seqs"][si] == "AAAB"]
            aaaa_2 = [r for r in ep2_recs if r["seqs"][si] == "AAAA"]
            r_aaab = [r for r in ep3_recs if r["seqs"][si][2:] == "AB"]
            r_aaaa = [r for r in ep3_recs if r["seqs"][si][2:] == "AA"]
            d_hz = 0.5 * ((np.mean([r["re_mean"][si] for r in aaaa_2]) - np.mean([r["re_mean"][si] for r in r_aaaa])) + (np.mean([r["re_mean"][si] for r in ep1_recs if r["seqs"][si] == "AAAA"]) - np.mean([r["re_mean"][si] for r in r_aaaa])))
            # Standard matched-history contrast matching Phase 6 (AAAA in ep2 vs AAAA in ep3, AAAB in ep1 vs AAAB in ep3)
            c_aaaa = np.mean([r["re_mean"][si] for r in aaaa_2]) - np.mean([r["re_mean"][si] for r in r_aaaa])
            c_aaab = np.mean([r["re_mean"][si] for r in aaab_1]) - np.mean([r["re_mean"][si] for r in r_aaab])
            mh_val = float(0.5 * (c_aaaa + c_aaab))
            mh_hz.append(mh_val)
            mh_sd.append(float(mh_val / max(tr_sd[si], 1e-12)))

            # One-trial-back P4-conditioned contrast (prev_p4 == 'A' vs prev_p4 == 'B')
            aaaa_2_pa = [r["re_mean"][si] for r in aaaa_2 if r["prev_p4"][si] == "A"]
            r_aaaa_pa = [r["re_mean"][si] for r in r_aaaa if r["prev_p4"][si] == "A"]
            aaaa_2_pb = [r["re_mean"][si] for r in aaaa_2 if r["prev_p4"][si] == "B"]
            r_aaaa_pb = [r["re_mean"][si] for r in r_aaaa if r["prev_p4"][si] == "B"]
            if aaaa_2_pa and r_aaaa_pa:
                mh_prev_a.append(float(np.mean(aaaa_2_pa) - np.mean(r_aaaa_pa)))
            if aaaa_2_pb and r_aaaa_pb:
                mh_prev_b.append(float(np.mean(aaaa_2_pb) - np.mean(r_aaaa_pb)))

            # Strict odd->even and cross-epoch population sign CV
            odd_ep1 = np.mean([r["re_neurons"][si] for r in ep1_recs[::2]], axis=0)
            odd_ep2 = np.mean([r["re_neurons"][si] for r in ep2_recs[::2]], axis=0)
            ev_ep1 = np.mean([r["re_neurons"][si] for r in ep1_recs[1::2]], axis=0)
            ev_ep2 = np.mean([r["re_neurons"][si] for r in ep2_recs[1::2]], axis=0)
            sgn_odd = np.sign(odd_ep2 - odd_ep1)
            cv_even_pop.append(float(np.mean(sgn_odd * (ev_ep2 - ev_ep1))))

            # Cross-epoch: train sign on ep1 AAAB vs ep2 AAAA, test on ep3 AAAA vs AAAB (or vice-versa)
            tr_diff = np.mean([r["re_neurons"][si] for r in aaaa_2], axis=0) - np.mean([r["re_neurons"][si] for r in aaab_1], axis=0)
            te_diff = np.mean([r["re_neurons"][si] for r in r_aaaa], axis=0) - np.mean([r["re_neurons"][si] for r in r_aaab], axis=0)
            cv_cross_pop.append(float(np.mean(np.sign(tr_diff) * te_diff)))

        return (
            {
                "mean_rate_hz": _mean_sem([float(np.mean(all_mean[si])) for si in range(S)]),
                "per_neuron_rate_sd_hz": _mean_sem(per_neu_sd),
                "trial_to_trial_var_hz2": _mean_sem(tr_var),
                "mean_pairwise_cov_hz2": _mean_sem(pw_cov),
                "matched_history_hz": _seed_inference(mh_hz),
                "matched_history_sd": _seed_inference(mh_sd),
                "one_trial_back_prevA_AAAA": _seed_inference(mh_prev_a) if len(mh_prev_a) == S else _mean_sem(mh_prev_a),
                "one_trial_back_prevB_AAAA": _seed_inference(mh_prev_b) if len(mh_prev_b) == S else _mean_sem(mh_prev_b),
                "strict_even_pop_sign_cv": _seed_inference(cv_even_pop),
                "cross_epoch_pop_sign_cv": _seed_inference(cv_cross_pop),
            },
            jnp.asarray(w_ie_accum / 240.0, dtype=jnp.float32),
            trial_recs,
        )

    m2_res, W_m2_mean, m2_trials = _run_rnn_arm(W_rec_ie_init, plastic=True)
    m3_res, _, _ = _run_rnn_arm(W_rec_ie_init, plastic=False)

    # Calibrate M3c scalar static RNN to match M2 mean rate
    target_r = m2_res["mean_rate_hz"]["mean"]
    best_sc, best_diff, m3c_res, m3c_trials = 1.0, 1e9, None, None
    for sc in (0.45, 0.55, 0.60, 0.65):
        r_try, _, t_try = _run_rnn_arm(W_rec_ie_init * jnp.float32(sc), plastic=False)
        d = abs(r_try["mean_rate_hz"]["mean"] - target_r)
        if d < best_diff:
            best_diff, best_sc, m3c_res, m3c_trials = d, sc, r_try, t_try
    assert m3c_res is not None and m3c_trials is not None
    m3c_res["calibrated_scalar_multiplier"] = best_sc

    print(
        f"  De-confounded M2: rate={m2_res['mean_rate_hz']['mean']:.2f} Hz (neu_SD={m2_res['per_neuron_rate_sd_hz']['mean']:.2f}, tr_var={m2_res['trial_to_trial_var_hz2']['mean']:.2f}), "
        f"mh={m2_res['matched_history_hz']['mean']:+.2f} Hz ({m2_res['matched_history_sd']['mean']:+.2f} SD, p={m2_res['matched_history_hz']['exact_sign_flip_p_two_sided']:.4f}); "
        f"M3c={m3c_res['mean_rate_hz']['mean']:.2f} Hz, mh={m3c_res['matched_history_hz']['mean']:+.2f} Hz",
        flush=True,
    )

    rnn_contrasts = {
        "M2_minus_M3c_matched_history_hz": _seed_inference([
            a - b for a, b in zip(m2_res["matched_history_hz"]["per_seed_deltas"], m3c_res["matched_history_hz"]["per_seed_deltas"])
        ]),
        "M2_minus_M3c_matched_history_sd": _seed_inference([
            a - b for a, b in zip(m2_res["matched_history_sd"]["per_seed_deltas"], m3c_res["matched_history_sd"]["per_seed_deltas"])
        ]),
        "M2_minus_M3c_cross_epoch_cv": _seed_inference([
            a - b for a, b in zip(m2_res["cross_epoch_pop_sign_cv"]["per_seed_deltas"], m3c_res["cross_epoch_pop_sign_cv"]["per_seed_deltas"])
        ]),
    }

    # --- PART 1: De-confounded 7-arm causal pulse-4 disturbance dose-response ---
    print("[Part 1] Running 7-arm causal pulse-4 dose-response (p4=14..30)...", flush=True)
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    runner = JitLifRunner(build_dev100())
    af, as1 = DT_S / 0.020, DT_S / 0.100

    # Build causal online readout signals for U1 (ideal observer), U2 (M2 RNN), U3a (within-epoch shuffle M2), U3b (M3c static RNN), U3c (constant carrier)
    u1_sig = np.zeros((240, S), dtype=np.float64)
    u2_sig = np.zeros((240, S), dtype=np.float64)
    u3a_sig = np.zeros((240, S), dtype=np.float64)
    u3b_sig = np.zeros((240, S), dtype=np.float64)
    u3c_sig = np.zeros((240, S), dtype=np.float64)

    def _causal_online_readout(trials_list: list[dict[str, Any]], si: int, *, constant_one: bool = False) -> np.ndarray:
        sig = np.zeros(240, dtype=np.float64)
        d3_m = np.ones(240, dtype=np.float64) if constant_one else np.array([float(np.mean(r["d3_re_neurons"][si])) for r in trials_list], dtype=np.float64)
        raw = d3_m if constant_one else (d3_m - float(np.mean(d3_m[:10])))
        s_est = 0.0
        for ti in range(240):
            if ti >= 10:
                sig[ti] = float(np.tanh(0.35 * math.copysign(1.0, s_est) * raw[ti])) if abs(s_est) > 1e-6 else 0.0
            p4_dir = 1.0 if streams_per_seed[si][ti][3] == "B" else -1.0
            s_est = 0.92 * s_est + 0.08 * (p4_dir * raw[ti])
        return sig

    for si in range(S):
        m_ctx_b = np.array([0.5, 0.5], dtype=np.float64)
        for ti in range(240):
            u1_sig[ti, si] = m_ctx_b[0] - m_ctx_b[1]
            is_alt = 1.0 if streams_per_seed[si][ti][3] == "B" else 0.0
            m_ctx_b[0] = 0.85 * m_ctx_b[0] + 0.15 * is_alt
            m_ctx_b[1] = 0.85 * m_ctx_b[1] + 0.15 * (1.0 - is_alt)
        u2_sig[:, si] = _causal_online_readout(m2_trials, si, constant_one=False)
        u3b_sig[:, si] = _causal_online_readout(m3c_trials, si, constant_one=False)
        u3c_sig[:, si] = _causal_online_readout(m2_trials, si, constant_one=True)

    rms_u1 = float(np.sqrt(np.mean(u1_sig ** 2)))
    for arr_s in (u2_sig, u3b_sig, u3c_sig):
        rms_a = max(float(np.sqrt(np.mean(arr_s ** 2))), 1e-6)
        arr_s *= (rms_u1 / rms_a)

    # Within-epoch shuffle (permutes trials strictly within ep1, ep2, ep3 separately)
    rng_sh = np.random.default_rng(2025 + 5555)
    for si in range(S):
        for ep_lbl in ("ep1", "ep2", "ep3"):
            idx_ep = [ti for ti in range(240) if epoch_labels_per_seed[si][ti] == ep_lbl]
            u3a_sig[idx_ep, si] = u2_sig[rng_sh.permutation(idx_ep), si]

    _vmap_p_step0 = jax.jit(jax.vmap(lambda d: runner._jit_fn(d, None)))
    _vmap_p_stepn = jax.jit(jax.vmap(lambda d, st: runner._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))
    _nonmotor_idx_p = np.arange(20, 80)

    def _eval_pulse_arm(arm_name: str, ctx_mat: np.ndarray | None, p4_amp: float, *, inject_spiking_pool: bool = False) -> dict[str, Any]:
        per_s = []
        for si, s_val in enumerate(DEV_SEEDS_8):
            rng_m = np.random.default_rng(s_val + 7700)
            B_tr = 240
            p = np.zeros((B_tr, 2), dtype=np.float64)
            v = np.zeros((B_tr, 2), dtype=np.float64)
            p_buf = [p.copy(), p.copy(), p.copy()]
            lst_b = None
            ff = np.zeros((B_tr, 4), dtype=np.float64)
            fs1 = np.zeros((B_tr, 4), dtype=np.float64)
            ctx_vec = np.zeros(B_tr, dtype=np.float64) if ctx_mat is None else ctx_mat[:, si]
            p4_dirs = np.array([-1.0 if streams_per_seed[si][ti][3] == "B" else 1.0 for ti in range(B_tr)], dtype=np.float64)
            r_post_max = np.zeros(B_tr, dtype=np.float64)
            hold_ok = np.ones(B_tr, dtype=bool)
            noises = rng_m.normal(0.0, 0.25, size=(45, B_tr, 2))

            for st in range(45):
                p_obs = p_buf[0]
                x, y = p_obs[:, 0], p_obs[:, 1]
                arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
                up_now = arr / (arr + 1.0)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                motor_amps = CALIBRATED_G_D * (psi @ W_t2.T)
                if inject_spiking_pool and (5 <= st < 12):
                    motor_amps[:, 0] += 0.45 * ctx_vec
                    motor_amps[:, 1] -= 0.45 * ctx_vec
                drv = np.zeros((B_tr, 100), dtype=np.float32)
                e_dist = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv[:, _nonmotor_idx_p] = (CALIBRATED_G_D * e_dist / (e_dist + 1.0))[:, None]
                for m_idx, pool in enumerate(MOTOR_POOLS):
                    drv[:, pool] = np.maximum(0.0, motor_amps[:, m_idx : m_idx + 1] + RECRUIT_OFFSETS[None, :])
                out_b = _vmap_p_step0(jnp.asarray(drv)) if lst_b is None else _vmap_p_stepn(jnp.asarray(drv), lst_b)
                spk_b = np.asarray(out_b["spikes"], dtype=np.float64)
                lst_b = out_b["lif_state"]
                rts = np.stack([np.sum(spk_b[:, :, pool], axis=(1, 2)) / (5.0 * DT_S) for pool in MOTOR_POOLS], axis=1)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
                if (not inject_spiking_pool) and (5 <= st < 12):
                    act[:, 0] = np.clip(act[:, 0] + 3.5 * ctx_vec, -6.0, 6.0)
                pulse = np.zeros((B_tr, 2), dtype=np.float64)
                if 10 <= st < 15:
                    pulse[:, 0] = p4_amp * p4_dirs
                a_p = (act + pulse + noises[st] - 0.10 * v) / 1.0
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
                v = v + DT_S * a_p
                p_buf.append(p.copy())
                p_buf.pop(0)
                rn = np.hypot(p[:, 0], p[:, 1])
                if st >= 10:
                    r_post_max = np.maximum(r_post_max, rn)
                    hold_ok &= (rn <= ACQ_RADIUS)

            ep_mask = np.array([epoch_labels_per_seed[si][ti] in ("ep1", "ep2") for ti in range(B_tr)], dtype=bool)
            odd_mask = np.array([
                (epoch_labels_per_seed[si][ti] == "ep1" and streams_per_seed[si][ti] == ("A", "A", "A", "A"))
                or (epoch_labels_per_seed[si][ti] == "ep2" and streams_per_seed[si][ti] == ("A", "A", "A", "B"))
                for ti in range(B_tr)
            ], dtype=bool)
            std_mask = ep_mask & (~odd_mask)
            std_excs = r_post_max[std_mask]
            odd_excs = r_post_max[odd_mask]
            per_s.append({
                "valid_rate": float(np.mean(hold_ok[ep_mask])),
                "std_peak_mean": float(np.mean(std_excs)),
                "std_peak_median": float(np.median(std_excs)),
                "std_peak_q75_q25": float(np.percentile(std_excs, 75) - np.percentile(std_excs, 25)),
                "std_peak_p90": float(np.percentile(std_excs, 90)),
                "odd_peak_mean": float(np.mean(odd_excs)),
            })
        return {
            "valid_rate": _mean_sem([x["valid_rate"] for x in per_s]),
            "std_peak_mean": _mean_sem([x["std_peak_mean"] for x in per_s]),
            "std_peak_median": _mean_sem([x["std_peak_median"] for x in per_s]),
            "std_peak_iqr": _mean_sem([x["std_peak_q75_q25"] for x in per_s]),
            "std_peak_p90": _mean_sem([x["std_peak_p90"] for x in per_s]),
            "odd_peak_mean": _mean_sem([x["odd_peak_mean"] for x in per_s]),
            "per_seed": per_s,
        }

    pulse_amps = [14.0, 18.0, 20.0, 22.0, 25.0, 30.0]
    dose_response: dict[str, Any] = {}
    arm_specs = [
        ("U0_Reactive_Only", None, False),
        ("U1_IdealObserver_Bound", u1_sig, False),
        ("U2_Plastic_RNN_PostDecoder", u2_sig, False),
        ("U2s_Plastic_RNN_SpikingPool", u2_sig, True),
        ("U3a_WithinEpoch_Shuffled_M2", u3a_sig, False),
        ("U3b_Static_RNN_M3c_SameReadout", u3b_sig, False),
        ("U3c_Constant_Carrier_SameReadout", u3c_sig, False),
    ]
    for amp in pulse_amps:
        akey = f"p4_{int(amp)}"
        dose_response[akey] = {"arms": {}}
        for aname, cmat, inj in arm_specs:
            dose_response[akey]["arms"][aname] = _eval_pulse_arm(aname, cmat, amp, inject_spiking_pool=inj)
        ar = dose_response[akey]["arms"]
        print(
            f"  [p4={amp:.0f}] U0={ar['U0_Reactive_Only']['valid_rate']['mean']*100:.1f}%, "
            f"U1={ar['U1_IdealObserver_Bound']['valid_rate']['mean']*100:.1f}%, "
            f"U2={ar['U2_Plastic_RNN_PostDecoder']['valid_rate']['mean']*100:.1f}%, "
            f"U2s={ar['U2s_Plastic_RNN_SpikingPool']['valid_rate']['mean']*100:.1f}%, "
            f"U3a(shuf)={ar['U3a_WithinEpoch_Shuffled_M2']['valid_rate']['mean']*100:.1f}%, "
            f"U3b(M3c)={ar['U3b_Static_RNN_M3c_SameReadout']['valid_rate']['mean']*100:.1f}%, "
            f"U3c(const)={ar['U3c_Constant_Carrier_SameReadout']['valid_rate']['mean']*100:.1f}%",
            flush=True,
        )

    # Exact paired contrasts at p4=22.0
    a22 = dose_response["p4_22"]["arms"]
    contrasts_p4_22 = {
        "U2_minus_U3a_valid_rate": _seed_inference([a["valid_rate"] - b["valid_rate"] for a, b in zip(a22["U2_Plastic_RNN_PostDecoder"]["per_seed"], a22["U3a_WithinEpoch_Shuffled_M2"]["per_seed"])]),
        "U2_minus_U3b_valid_rate": _seed_inference([a["valid_rate"] - b["valid_rate"] for a, b in zip(a22["U2_Plastic_RNN_PostDecoder"]["per_seed"], a22["U3b_Static_RNN_M3c_SameReadout"]["per_seed"])]),
        "U2_minus_U3c_valid_rate": _seed_inference([a["valid_rate"] - b["valid_rate"] for a, b in zip(a22["U2_Plastic_RNN_PostDecoder"]["per_seed"], a22["U3c_Constant_Carrier_SameReadout"]["per_seed"])]),
        "U2s_minus_U3a_valid_rate": _seed_inference([a["valid_rate"] - b["valid_rate"] for a, b in zip(a22["U2s_Plastic_RNN_SpikingPool"]["per_seed"], a22["U3a_WithinEpoch_Shuffled_M2"]["per_seed"])]),
        "U2s_minus_U3b_valid_rate": _seed_inference([a["valid_rate"] - b["valid_rate"] for a, b in zip(a22["U2s_Plastic_RNN_SpikingPool"]["per_seed"], a22["U3b_Static_RNN_M3c_SameReadout"]["per_seed"])]),
        "U2s_minus_U0_std_exc_red": _seed_inference([b["std_peak_mean"] - a["std_peak_mean"] for a, b in zip(a22["U2s_Plastic_RNN_SpikingPool"]["per_seed"], a22["U0_Reactive_Only"]["per_seed"])]),
        "U2_minus_U3b_std_exc_red": _seed_inference([b["std_peak_mean"] - a["std_peak_mean"] for a, b in zip(a22["U2_Plastic_RNN_PostDecoder"]["per_seed"], a22["U3b_Static_RNN_M3c_SameReadout"]["per_seed"])]),
    }
    return (
        {"dose_response": dose_response, "contrasts_p4_22_8seed": contrasts_p4_22},
        {"M2": m2_res, "M3": m3_res, "M3c": m3c_res, "contrasts_8seed": rnn_contrasts},
    )


def main() -> None:
    t0 = time.perf_counter()
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    causal_res, rnn_res = _run_parts_1_and_4_rnn(p4)
    df_res, ladder_cons, unified_960r = _run_parts_2_and_3_motor(p4)

    out = {
        "schema_version": "fixation_glo_phase7_fable_p0_v1",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_locked": True,
        "omissions_excluded": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "part1_causal_pulse4_dose_response": causal_res,
        "part2_measured_describing_function": df_res,
        "part3_ladder_and_consolidation_8x200": ladder_cons,
        "part4_deconfounded_rnn_8x8": rnn_res,
        "part4_unified_plastic_960r_session": unified_960r,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
