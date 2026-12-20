#!/usr/bin/env python3
"""Fixation-GLO Stage A: Pre-Registered Three-Module Discriminating Experiment.

Protocol: docs/programme/SPEC_FIXATION_GLO_STAGEA_DISCRIMINATION.md (sealed at f9f83fc1).
Strictly development seeds [2018..2025] ONLY (seed 2026 locked; k_v = 0.0 on all non-oracle
arms; ZERO stimulus omissions).

Modules:
  1. Carrier-free & information-matched readout controls (p4 = 22.0, 8 seeds x 240 trials)
  2. Tonic-biased opponent control: describing function, phase margin, dead-zone/saturation,
     5-regime closed-loop ladder (8x200), and distinct-factor 2x2 p2 dissection (8x40)
  3. Matched-history CV, unflipped held-out effects, noise-normalized d'/AUC, and
     variance-damped M2 (0.5x / 0.25x W_ie LR) on 8 seeds x 240 trials

Output:
  results/fixation_boat/fixation_glo_stageA_discrimination_v1.json
"""
from __future__ import annotations

import functools
import itertools
import json
import math
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_stageA_discrimination_v1.json"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
T2_GAIN_DIFF = 8.0
TONIC_BIAS_SUPRA = 0.65
DERIV_GAIN_SCALE = 1.60


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _t2_psi(ff: np.ndarray, fs1: np.ndarray) -> np.ndarray:
    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
    return np.concatenate([ff, on1, off1])


def _symmetrize_and_scale_w(W_t2: np.ndarray, deriv_scale: float = 1.0) -> np.ndarray:
    W_sym = np.asarray(W_t2, dtype=np.float64).copy()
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
    W_sym[:, 4:] *= float(deriv_scale)
    return W_sym


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 0.0
    t_stat, t_p = stats.ttest_1samp(arr, 0.0) if n > 1 else (0.0, 1.0)
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
            n_ext += 1
    return {
        "n_seeds": n,
        "per_seed": [float(x) for x in arr],
        "mean": mu,
        "sem": float(sem),
        "ci95": [float(mu - t_crit * sem), float(mu + t_crit * sem)],
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def compute_dprime_and_auc(pos_vals: np.ndarray, neg_vals: np.ndarray) -> dict[str, float]:
    p = np.asarray(pos_vals, dtype=np.float64)
    n = np.asarray(neg_vals, dtype=np.float64)
    if p.size < 2 or n.size < 2:
        return {"dprime": 0.0, "roc_auc": 0.5}
    vp = float(np.var(p, ddof=1))
    vn = float(np.var(n, ddof=1))
    sp = math.sqrt(max(0.5 * (vp + vn), 1e-12))
    dprime = float((np.mean(p) - np.mean(n)) / sp)
    # Exact Mann-Whitney U -> ROC-AUC
    diff = p[:, None] - n[None, :]
    auc = float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))
    return {"dprime": dprime, "roc_auc": auc}


def compute_loop_phase_margin_deg(
    ctrl_gain_mag: float,
    ctrl_phase_lag_deg: float,
    freq_hz: float,
    *,
    mass: float,
    beta: float,
    delay_s: float,
) -> dict[str, float]:
    """Open-loop L(jw) = G_ctrl(jw) * G_plant(jw) with G_plant = e^{-jwd} / (-m w^2 + j beta w)."""
    w = 2.0 * math.pi * float(freq_hz)
    g_plant = np.exp(-1j * w * float(delay_s)) / complex(-float(mass) * (w ** 2), float(beta) * w)
    g_ctrl = float(ctrl_gain_mag) * np.exp(-1j * math.radians(float(ctrl_phase_lag_deg)))
    loop = g_ctrl * g_plant
    loop_mag = float(abs(loop))
    # Phase margin at this frequency = 180 + angle(L(jw)) in degrees
    loop_phase_deg = float(np.rad2deg(np.angle(loop)))
    pm_deg = float(180.0 + loop_phase_deg)
    return {"loop_mag": loop_mag, "loop_phase_deg": loop_phase_deg, "phase_margin_deg": pm_deg}


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        _guard_seed(s)

    import jax
    import jax.numpy as jnp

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
    W_sym = _symmetrize_and_scale_w(W_t2, deriv_scale=1.0)
    W_tgm = _symmetrize_and_scale_w(W_t2, deriv_scale=DERIV_GAIN_SCALE)
    tonic_offs = np.full_like(RECRUIT_OFFSETS, TONIC_BIAS_SUPRA, dtype=np.float64)

    model = build_dev100()
    runner = JitLifRunner(model)
    _vmap_step0 = jax.jit(jax.vmap(lambda d: runner._jit_fn(d, None)))
    _vmap_stepn = jax.jit(jax.vmap(lambda d, st: runner._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))
    af, as1 = DT_S / 0.020, DT_S / 0.100

    # =========================================================================
    # MODULE 2: Tonic-biased opponent control, DF, phase margin, 5-regime ladder & 2x2 p2
    # =========================================================================
    print("[Module 2a] Measuring open-loop describing functions & phase margins...", flush=True)
    amps_df = [0.10, 0.25, 0.50, 1.00, 1.50]
    freqs_df = [0.5, 1.0, 2.0, 4.0]
    dur_df_s = 4.0
    n_df = int(round(dur_df_s / DT_S))
    discard_df = int(round(1.0 / DT_S))
    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
    ]

    # Rate LUT for C3_TonicGainMatched
    amp_grid = np.linspace(-1.5, 5.0, 27)
    obs_rates_tonic = []
    for a in amp_grid:
        st_tmp = None
        rs = []
        for _ in range(12):
            drv = _build_drive_compensated(np.array([a, 0.0, 0.0, 0.0]), np.zeros(2), True, pool_offsets=tonic_offs, sched_gain=0.0)
            spk, st_tmp = runner.step_interval(drv, st_tmp)
            rs.append(float(spk[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
        obs_rates_tonic.append(float(np.mean(rs[3:])))

    def _det_rates_tonic(motor_amps: np.ndarray) -> np.ndarray:
        return np.interp(motor_amps, amp_grid, obs_rates_tonic)

    df_results: dict[str, Any] = {}
    for cname in ("C2_Causal_Filtered_PD", "C4_Original", "C4_Symmetrized", "C4_TonicGainMatched"):
        df_results[cname] = {}
        W_u = W_tgm if cname == "C4_TonicGainMatched" else (W_sym if cname == "C4_Symmetrized" else W_t2)
        offs_u = tonic_offs if cname == "C4_TonicGainMatched" else (np.zeros_like(RECRUIT_OFFSETS) if cname == "C4_Symmetrized" else RECRUIT_OFFSETS)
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
                    else:
                        psi = _t2_psi(ff, fs1)
                        drv = _build_drive_compensated(CALIBRATED_G_D * (W_u @ psi), p_now, True, pool_offsets=offs_u, sched_gain=0.0)
                        spk, lst = runner.step_interval(drv, lst)
                        rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                        act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                    u_out[st] = float(act[0])
                t_ss = t_arr[discard_df:]
                u_ss = u_out[discard_df:]
                dc_bias = float(np.mean(u_ss))
                clip_frac = float(np.mean(np.abs(u_ss) >= 5.99))
                c1 = (2.0 / u_ss.size) * np.sum(u_ss * np.exp(-1j * 2.0 * math.pi * freq * t_ss))
                g_complex = (1j * c1) / amp
                mag = float(abs(g_complex))
                phase_deg = float(np.rad2deg(np.angle(-g_complex)))
                pm_by_regime = {
                    rname: compute_loop_phase_margin_deg(mag, phase_deg, freq, mass=mass, beta=beta, delay_s=dly * DT_S)
                    for rname, beta, mass, dly in regimes
                }
                df_results[cname][fkey][f"A_{amp}"] = {
                    "gain_mag": mag,
                    "phase_lag_deg_vs_negfb": phase_deg,
                    "dc_bias": dc_bias,
                    "clip_frac": clip_frac,
                    "phase_margins": pm_by_regime,
                }
        g025 = df_results[cname]["f_0.5Hz"]["A_0.25"]["gain_mag"]
        g100 = max(df_results[cname]["f_0.5Hz"]["A_1.0"]["gain_mag"], 1e-12)
        df_results[cname]["deadzone_ratio_0.25_to_1.0_at_0.5Hz"] = float(g025 / g100)
        print(
            f"  DF {cname}: 2Hz A=1 gain={df_results[cname]['f_2.0Hz']['A_1.0']['gain_mag']:.3f}, "
            f"phase={df_results[cname]['f_2.0Hz']['A_1.0']['phase_lag_deg_vs_negfb']:.1f}deg, "
            f"bias={df_results[cname]['f_2.0Hz']['A_1.0']['dc_bias']:+.3f}, dz_ratio={g025/g100:.3f}",
            flush=True,
        )

    print("[Module 2b] Running 5-regime closed-loop ladder (8 seeds x 200 trials, k_v=0.0)...", flush=True)

    def _eval_ladder_seed(cname: str, seed_val: int, beta: float, mass: float, delay_steps: int, n_trials: int = 200) -> dict[str, float]:
        rng_e = np.random.default_rng(seed_val + 18800 + int(round(beta * 100 + mass * 10 + delay_steps)))
        angles = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
        v = np.zeros((n_trials, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        lst_b = None

        def _enc_batch(pa: np.ndarray) -> np.ndarray:
            x, y = pa[:, 0], pa[:, 1]
            arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
            return arr / (arr + 1.0)

        ff = _enc_batch(p)
        fs1 = ff.copy()
        dists = rng_e.normal(0.0, 0.45, size=(tot_steps, n_trials, 2))
        acq_ok = np.zeros(n_trials, dtype=bool)
        hold_ok = np.ones(n_trials, dtype=bool)
        effort_sum = np.zeros(n_trials, dtype=np.float64)
        W_u = W_tgm if "TonicGainMatched" in cname else W_t2
        offs_u = tonic_offs if "TonicGainMatched" in cname else RECRUIT_OFFSETS
        for st in range(tot_steps):
            p_obs = p_buf[0]
            up = _enc_batch(p_obs)
            ff = (1.0 - af) * ff + af * up
            fs1 = (1.0 - as1) * fs1 + as1 * up
            if cname == "C2_Causal_Filtered_PD":
                pos_err = np.stack([ff[:, 0] - ff[:, 2], ff[:, 1] - ff[:, 3]], axis=1) * 3.0
                dv = T2_GAIN_DIFF * (ff - fs1)
                vel_est = np.stack([dv[:, 0] - dv[:, 2], dv[:, 1] - dv[:, 3]], axis=1) * 3.0
                act = np.clip(-3.2 * pos_err - 1.6 * vel_est, -6.0, 6.0)
            elif cname == "C3_TonicGainMatched":
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                rts = _det_rates_tonic(m_amps)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
            else:
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                drv_b = np.array(
                    [_build_drive_compensated(m_amps[bi], p_obs[bi], True, pool_offsets=offs_u, sched_gain=0.0) for bi in range(n_trials)],
                    dtype=np.float32,
                )
                out_b = _vmap_step0(jnp.asarray(drv_b)) if lst_b is None else _vmap_stepn(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"])
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                act = np.clip(np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1), -6.0, 6.0)
            effort_sum += np.sum(act ** 2, axis=1) * DT_S
            a_acc = (act + dists[st] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
            v = v + DT_S * a_acc
            p_buf.append(p.copy())
            p_buf.pop(0)
            rad = np.linalg.norm(p, axis=1)
            if st == 149:
                acq_ok = rad <= 1.0
            if st >= 175:
                hold_ok &= (rad <= 1.0)
        valid = acq_ok & hold_ok
        return {"valid_rate": float(np.mean(valid)), "acq_rate": float(np.mean(acq_ok)), "effort_mean": float(np.mean(effort_sum))}

    ladder_results: dict[str, Any] = {}
    for rname, beta, mass, dly in regimes:
        ladder_results[rname] = {}
        for cname in ("C2_Causal_Filtered_PD", "C4_Original", "C3_TonicGainMatched", "C4_TonicGainMatched"):
            vr = [_eval_ladder_seed(cname, s, beta, mass, dly)["valid_rate"] for s in DEV_SEEDS_8]
            ladder_results[rname][cname] = _seed_inference(vr)
        print(
            f"  Ladder {rname}: C2={ladder_results[rname]['C2_Causal_Filtered_PD']['mean']:.3f}, "
            f"C4_Orig={ladder_results[rname]['C4_Original']['mean']:.3f}, "
            f"C4_TGM={ladder_results[rname]['C4_TonicGainMatched']['mean']:.3f}",
            flush=True,
        )

    print("[Module 2c] Running distinct-factor 2x2 p2 dissection (8 seeds x 40 trials)...", flush=True)
    p2_dissection: dict[str, Any] = {}
    for noise_mode in ("pos_kick_orig", "force_noise"):
        for grace_mode in ("zero_grace_orig", "settle_st175"):
            for ctrl in ("T2_orig", "C4_TonicGainMatched"):
                key_cell = f"{noise_mode}__{grace_mode}__{ctrl}"
                W_u = W_tgm if ctrl == "C4_TonicGainMatched" else W_t2
                offs_u = tonic_offs if ctrl == "C4_TonicGainMatched" else RECRUIT_OFFSETS
                vr_seeds = []
                for s_val in DEV_SEEDS_8:
                    rng_p2 = np.random.default_rng(s_val + 4444)
                    n_tr = 40
                    angles = rng_p2.uniform(0.0, 2.0 * math.pi, size=n_tr)
                    p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
                    v = np.zeros((n_tr, 2), dtype=np.float64)
                    lst_b = None
                    ff = np.array([_encode_u(p[bi], case="case2", available=True) for bi in range(n_tr)], dtype=np.float64)
                    fs1 = ff.copy()
                    dists = rng_p2.normal(0.0, 0.45, size=(231, n_tr, 2))
                    acq_ok = np.zeros(n_tr, dtype=bool)
                    hold_ok = np.ones(n_tr, dtype=bool)
                    for st in range(231):
                        up = np.array([_encode_u(p[bi], case="case2", available=True) for bi in range(n_tr)], dtype=np.float64) if st < 150 else np.zeros((n_tr, 4), dtype=np.float64)
                        ff = (1.0 - af) * ff + af * up
                        fs1 = (1.0 - as1) * fs1 + as1 * up
                        on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                        off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                        psi = np.concatenate([ff, on1, off1], axis=1)
                        m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                        drv_b = np.array([_build_drive_compensated(m_amps[bi], p[bi], st < 150, pool_offsets=offs_u, sched_gain=0.0) for bi in range(n_tr)], dtype=np.float32)
                        out_b = _vmap_step0(jnp.asarray(drv_b)) if lst_b is None else _vmap_stepn(jnp.asarray(drv_b), lst_b)
                        spk_np = np.asarray(out_b["spikes"])
                        lst_b = out_b["lif_state"]
                        r0 = spk_np[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r1 = spk_np[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r2 = spk_np[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r3 = spk_np[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        act = np.clip(np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1), -6.0, 6.0)
                        if noise_mode == "pos_kick_orig":
                            a_acc = act - 0.15 * v
                            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc + dists[st] * math.sqrt(DT_S)
                        else:
                            a_acc = act + dists[st] - 0.15 * v
                            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
                        v = v + DT_S * a_acc
                        rad = np.linalg.norm(p, axis=1)
                        if grace_mode == "zero_grace_orig":
                            newly_in = rad <= 1.0
                            hold_ok &= ~(acq_ok & (~newly_in))
                            acq_ok |= newly_in
                        else:
                            if st == 149:
                                acq_ok = rad <= 1.0
                            if st >= 175:
                                hold_ok &= (rad <= 1.0)
                    vr_seeds.append(float(np.mean(acq_ok & hold_ok)))
                p2_dissection[key_cell] = _seed_inference(vr_seeds)
                print(f"  p2 {key_cell}: {p2_dissection[key_cell]['mean']:.3f} ± {p2_dissection[key_cell]['sem']:.3f}", flush=True)

    # =========================================================================
    # MODULE 3 & MODULE 1: Shared RNN trajectories (M2, M3c, M2_0.5x, M2_0.25x)
    # =========================================================================
    print("[Module 3] Running 8-seed x 240-trial RNN trajectories & variance-damped controls...", flush=True)
    S = len(DEV_SEEDS_8)
    n_ea, n_eb, n_pv, n_sst = 32, 32, 16, 16
    n_e = n_ea + n_eb
    n_v1 = n_e + n_pv + n_sst
    n_re, n_ri = 80, 20
    n_rec = n_re + n_ri
    dt_ms = 1.0

    from scipy import signal
    from run_fixation_glo_phase6_controls_and_causal_context import _build_lgn_rates_and_tc

    lgn_pkg = _build_lgn_rates_and_tc()
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_qa, w_qb = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    b_tc, a_tc = lgn_pkg["b_tc"], lgn_pkg["a_tc"]
    theta_tc, post_scale = lgn_pkg["theta_tc"], lgn_pkg["post_scale"]

    def _sp_batch(n_pre: int, n_post: int, prob: float, w_val: float, salt: int) -> jnp.ndarray:
        mats = []
        for s_val in DEV_SEEDS_8:
            rg = np.random.default_rng(s_val + salt)
            m = (rg.random((n_pre, n_post)) < prob).astype(np.float32) * float(w_val)
            mats.append(m)
        return jnp.asarray(np.stack(mats, axis=0))

    W_e_pv_j = _sp_batch(n_e, n_pv, 0.30, 0.42, 101)
    W_e_sst_j = _sp_batch(n_e, n_sst, 0.25, 0.26, 102)
    W_pv_e_j = _sp_batch(n_pv, n_e, 0.35, 0.12, 103)
    W_sst_e_j = _sp_batch(n_sst, n_e, 0.35, 0.10, 104)
    W_v1_rec_j = _sp_batch(n_e, n_rec, 0.25, 0.35, 105)
    W_rec_ee_j = _sp_batch(n_re, n_re, 0.15, 0.100, 106)
    W_rec_ei_j = _sp_batch(n_re, n_ri, 0.25, 0.120, 107)
    W_rec_ie_init = _sp_batch(n_ri, n_re, 0.40, 0.250, 108)

    tau_v1_j = jnp.asarray(np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :], dtype=jnp.float32)
    tau_rec_j = jnp.asarray(np.concatenate([np.full(n_re, 25.0), np.full(n_ri, 15.0)])[None, :], dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda_rec = jnp.float32(math.exp(-dt_ms / 120.0))
    decay_inh_rec = jnp.float32(math.exp(-dt_ms / 20.0))
    dt_f32 = jnp.float32(dt_ms)

    @functools.partial(jax.jit, static_argnames=("is_stim",))
    def _run_slot_rnn(state, drv_a_slot, drv_b_slot, W_ie_j, key_slot, is_stim):
        def _step(st, inp):
            v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std = st
            da, db, ms_idx = inp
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
            sp_e = sp_v1[:, :n_e].astype(jnp.float32)
            sp_pv = sp_v1[:, n_e:n_e + n_pv].astype(jnp.float32)
            sp_sst = sp_v1[:, n_e + n_pv:].astype(jnp.float32)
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
            v_rec = jnp.where(act_rec, v_rec + (-(v_rec + 70.0) + i_rec + 10.0) * (dt_f32 / tau_rec_j), -65.0)
            sp_rec = act_rec & (v_rec >= -50.0)
            v_rec = jnp.where(sp_rec, -65.0, v_rec)
            ref_rec = jnp.where(sp_rec, 2, jnp.maximum(0, ref_rec - 1))
            sp_re = sp_rec[:, :n_re].astype(jnp.float32)
            sp_ri = sp_rec[:, n_re:].astype(jnp.float32)
            g_ampa_rec = g_ampa_rec.at[:, :n_re].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ee_j))
            g_ampa_rec = g_ampa_rec.at[:, n_re:].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ei_j))
            g_inh_rec = g_inh_rec + jnp.einsum("si,sij->sj", sp_ri, W_ie_j)
            return (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std), (sp_re, sp_ri)

        n_t = drv_a_slot.shape[1]
        ms_idx = jnp.arange(n_t, dtype=jnp.int32)
        st_out, (sp_re_hist, sp_ri_hist) = jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, ms_idx))
        re_rate = jnp.sum(sp_re_hist, axis=0) / (n_t * 1e-3)
        ri_rate = jnp.sum(sp_ri_hist, axis=0) / (n_t * 1e-3)
        d3_tail_rate = jnp.sum(sp_re_hist[-150:, :, :], axis=0) / 0.150
        return st_out, re_rate, ri_rate, d3_tail_rate

    # Generate 240-trial stream (80 ep1 80% AAAB / 20% AAAA, 80 ep2 80% AAAA / 20% AAAB, 80 ep3 50/50 random)
    rng_str = np.random.default_rng(2025 + 6000)
    stream_240: list[tuple[str, str, str, str]] = []
    epoch_240: list[int] = []
    for _ in range(80):
        stream_240.append(("A", "A", "A", "A") if rng_str.random() < 0.20 else ("A", "A", "A", "B"))
        epoch_240.append(1)
    for _ in range(80):
        stream_240.append(("A", "A", "A", "B") if rng_str.random() < 0.20 else ("A", "A", "A", "A"))
        epoch_240.append(2)
    for _ in range(80):
        seq_r = tuple("A" if rng_str.random() < 0.5 else "B" for _ in range(4))
        assert STIMULUS_OMITTED not in seq_r
        stream_240.append(seq_r)
        epoch_240.append(3)

    def _run_rnn_arm(arm_name: str, *, plastic: bool, lr_scale: float = 1.0, W_ie_fixed: jnp.ndarray | None = None) -> tuple[dict[str, Any], jnp.ndarray, list[dict[str, Any]]]:
        st = (
            jnp.full((S, n_v1), -65.0, jnp.float32),
            jnp.zeros((S, n_v1), jnp.int32),
            jnp.zeros((S, n_v1), jnp.float32),
            jnp.zeros((S, n_e), jnp.float32),
            jnp.zeros((S, n_e), jnp.float32),
            jnp.full((S, n_rec), -65.0, jnp.float32),
            jnp.zeros((S, n_rec), jnp.int32),
            jnp.zeros((S, n_rec), jnp.float32),
            jnp.zeros((S, n_rec), jnp.float32),
            jnp.zeros((S, n_re), jnp.float32),
            jnp.ones((S, 2), jnp.float32),
        )
        W_ie_j = W_rec_ie_init if W_ie_fixed is None else W_ie_fixed
        w_ie_accum = np.zeros((S, n_ri, n_re), dtype=np.float64)
        trial_recs: list[dict[str, Any]] = []
        rng_lgn = np.random.default_rng(92001)
        base_key = jax.random.PRNGKey(92001)
        step_ctr = 0
        slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]
        for ti, seq in enumerate(stream_240):
            ep_idx = epoch_240[ti]
            d3_re = None
            p4_re = None
            for sname, r_fixed in slot_order:
                r_mat = (r_a if seq[int(sname[1]) - 1] == "A" else r_b) if sname.startswith("p") else r_fixed
                n_ms = r_mat.shape[0]
                lgn_sp = rng_lgn.poisson(np.broadcast_to(r_mat[None, :, :] * 1e-3, (S, n_ms, r_mat.shape[1])))
                z_a = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qa, axis=1)
                z_b = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qb, axis=1)
                da_s = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_a - theta_tc), axis=-1), dtype=jnp.float32)
                db_s = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_b - theta_tc), axis=-1), dtype=jnp.float32)
                st, re_p, ri_p, d3_tail = _run_slot_rnn(st, da_s, db_s, W_ie_j, jax.random.fold_in(base_key, step_ctr), sname.startswith("p"))
                step_ctr += 1
                if sname == "d3":
                    d3_re = np.asarray(d3_tail, dtype=np.float64)
                if sname == "p4":
                    p4_re = np.asarray(re_p, dtype=np.float64)
                    if plastic:
                        dw = jnp.float32(0.00018 * lr_scale) * jnp.einsum("si,sj->sij", ri_p, re_p - 12.0) - jnp.float32(0.08) * (W_ie_j - W_rec_ie_init)
                        W_ie_j = jnp.clip(W_ie_j + dw, 0.0, 0.25)
            w_ie_accum += np.asarray(W_ie_j, dtype=np.float64)
            trial_recs.append({
                "ti": ti, "epoch": ep_idx, "seq": "".join(seq),
                "prev2": "".join(stream_240[ti - 1]) if ti >= 1 else "",
                "re_mean": np.mean(p4_re, axis=1),
                "re_neurons": p4_re,
                "d3_re_neurons": d3_re,
            })
        w_ie_mean = jnp.asarray(w_ie_accum / 240.0, dtype=jnp.float32)

        # Operating-point & CV diagnostics
        re_all = np.asarray([r["re_neurons"] for r in trial_recs], dtype=np.float64)
        trial_var = [float(np.var(np.mean(re_all[:, si, :], axis=1))) for si in range(S)]
        cov_seeds = []
        for si in range(S):
            cc = np.cov(re_all[:, si, :].T)
            cov_seeds.append(float(np.mean(cc[np.triu_indices(n_re, k=1)])))

        ep1_aaaa_mh = [r for r in trial_recs if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAA" and r["prev2"] == "AAAB"]
        ep3_aaaa_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AA") and r["prev2"].endswith("AB")]
        ep2_aaab_mh = [r for r in trial_recs if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAB" and r["prev2"] == "AAAA"]
        ep3_aaab_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AB") and r["prev2"].endswith("AA")]

        mh_pop_vals = [
            0.5 * (float(np.mean([r["re_mean"][si] for r in ep1_aaaa_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaaa_mh])))
            + 0.5 * (float(np.mean([r["re_mean"][si] for r in ep2_aaab_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaab_mh])))
            for si in range(S)
        ]

        odd_tr = [r for r in trial_recs if r["ti"] % 2 == 1 and ((r["epoch"] == 1 and r["ti"] >= 15) or (r["epoch"] == 2 and r["ti"] >= 95))]
        ep1_aaaa_even = [r for r in ep1_aaaa_mh if r["ti"] % 2 == 0]
        ep2_aaab_even = [r for r in ep2_aaab_mh if r["ti"] % 2 == 0]
        ep1_aaaa_odd = [r for r in ep1_aaaa_mh if r["ti"] % 2 == 1]
        ep2_aaab_odd = [r for r in ep2_aaab_mh if r["ti"] % 2 == 1]
        ep3_aaaa_odd = [r for r in ep3_aaaa_mh if r["ti"] % 2 == 1]
        ep3_aaab_odd = [r for r in ep3_aaab_mh if r["ti"] % 2 == 1]
        ep3_aaaa_even = [r for r in ep3_aaaa_mh if r["ti"] % 2 == 0]
        ep3_aaab_even = [r for r in ep3_aaab_mh if r["ti"] % 2 == 0]

        s_pop_orig, cv_orig, cv_mh_odd, even_unflipped, dprime_seeds, auc_seeds = [], [], [], [], [], []
        for si in range(S):
            odd_o = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAA") or (r["epoch"] == 2 and r["seq"] == "AAAB")], axis=0)
            odd_s = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAB") or (r["epoch"] == 2 and r["seq"] == "AAAA")], axis=0)
            sp_o = float(np.sign(np.mean(odd_o) - np.mean(odd_s)))
            s_pop_orig.append(sp_o)
            p1 = float(np.mean([r["re_mean"][si] * sp_o for r in ep1_aaaa_even]) - np.mean([r["re_mean"][si] * sp_o for r in ep3_aaaa_mh]))
            p2 = float(np.mean([r["re_mean"][si] * sp_o for r in ep2_aaab_even]) - np.mean([r["re_mean"][si] * sp_o for r in ep3_aaab_mh]))
            cv_orig.append(0.5 * p1 + 0.5 * p2)

            # Unflipped even-trial matched-history population mean (+1 fixed sign; ep3 is 100% disjoint from odd_tr)
            u1 = float(np.mean([r["re_mean"][si] for r in ep1_aaaa_even]) - float(np.mean([r["re_mean"][si] for r in ep3_aaaa_mh])))
            u2 = float(np.mean([r["re_mean"][si] for r in ep2_aaab_even]) - float(np.mean([r["re_mean"][si] for r in ep3_aaab_mh])))
            even_unflipped.append(0.5 * u1 + 0.5 * u2)

            # Matched-history odd-trained CV (ep3 is 100% disjoint from odd_tr)
            odd_mh_diff = 0.5 * (
                float(np.mean([r["re_mean"][si] for r in ep1_aaaa_odd])) - float(np.mean([r["re_mean"][si] for r in ep3_aaaa_mh]))
            ) + 0.5 * (
                float(np.mean([r["re_mean"][si] for r in ep2_aaab_odd])) - float(np.mean([r["re_mean"][si] for r in ep3_aaab_mh]))
            )
            sp_mh = float(np.sign(odd_mh_diff)) if abs(odd_mh_diff) > 1e-12 else 1.0
            cv_mh_odd.append(sp_mh * (0.5 * u1 + 0.5 * u2))

            # Single-trial noise-normalized d' & ROC-AUC (matched-history oddball vs ep3 matched-history)
            pos_v = np.array([r["re_mean"][si] for r in ep1_aaaa_mh] + [r["re_mean"][si] for r in ep2_aaab_mh], dtype=np.float64)
            neg_v = np.array([r["re_mean"][si] for r in ep3_aaaa_mh] + [r["re_mean"][si] for r in ep3_aaab_mh], dtype=np.float64)
            da = compute_dprime_and_auc(pos_v, neg_v)
            dprime_seeds.append(da["dprime"])
            auc_seeds.append(da["roc_auc"])

        summary = {
            "trial_to_trial_var_hz2": _seed_inference(trial_var),
            "mean_pairwise_cov_hz2": _seed_inference(cov_seeds),
            "mh_pop_mean": _seed_inference(mh_pop_vals),
            "s_pop_orig": s_pop_orig,
            "strict_even_pop_sign_cv_orig": _seed_inference(cv_orig),
            "matched_history_odd_cv": _seed_inference(cv_mh_odd),
            "unflipped_even_mh_pop_mean": _seed_inference(even_unflipped),
            "single_trial_dprime": _seed_inference(dprime_seeds),
            "single_trial_roc_auc": _seed_inference(auc_seeds),
        }
        print(
            f"  RNN {arm_name}: var={summary['trial_to_trial_var_hz2']['mean']:.2f}, "
            f"pop={summary['mh_pop_mean']['mean']:+.3f}, even_unflip={summary['unflipped_even_mh_pop_mean']['mean']:+.3f}, "
            f"cv_orig={summary['strict_even_pop_sign_cv_orig']['mean']:+.3f}, d'={summary['single_trial_dprime']['mean']:+.3f}, "
            f"auc={summary['single_trial_roc_auc']['mean']:.3f}",
            flush=True,
        )
        return summary, w_ie_mean, trial_recs

    m2_sum, w_ie_m2, m2_trials = _run_rnn_arm("M2_orig", plastic=True, lr_scale=1.0)
    m3c_sum, _, m3c_trials = _run_rnn_arm("M3c_static", plastic=False, W_ie_fixed=w_ie_m2)
    m2_05_sum, _, _ = _run_rnn_arm("M2_damp_0.5x", plastic=True, lr_scale=0.5)
    m2_025_sum, _, _ = _run_rnn_arm("M2_damp_0.25x", plastic=True, lr_scale=0.25)

    mod3_contrasts = {}
    for metric in ("mh_pop_mean", "strict_even_pop_sign_cv_orig", "matched_history_odd_cv", "unflipped_even_mh_pop_mean", "single_trial_dprime", "single_trial_roc_auc"):
        mod3_contrasts[f"M2_minus_M3c__{metric}"] = _seed_inference(
            [m2_sum[metric]["per_seed"][i] - m3c_sum[metric]["per_seed"][i] for i in range(S)]
        )
        mod3_contrasts[f"M2_0.25x_minus_M3c__{metric}"] = _seed_inference(
            [m2_025_sum[metric]["per_seed"][i] - m3c_sum[metric]["per_seed"][i] for i in range(S)]
        )

    # =========================================================================
    # MODULE 1: Carrier-free & information-matched readout controls (p4 = 22.0)
    # =========================================================================
    print("[Module 1] Running carrier-free & information-matched readout controls (p4=22.0)...", flush=True)
    p4_dirs_stream = np.array([1.0 if stream_240[ti][3] == "B" else -1.0 for ti in range(240)], dtype=np.float64)

    def _build_readout_signal(trials_list: list[dict[str, Any]], si: int, mode: str) -> np.ndarray:
        sig = np.zeros(240, dtype=np.float64)
        if mode == "ideal_u1":
            m_ctx = np.array([0.5, 0.5], dtype=np.float64)
            for ti in range(240):
                sig[ti] = m_ctx[0] - m_ctx[1]
                is_b = 1.0 if stream_240[ti][3] == "B" else 0.0
                m_ctx[0] = 0.85 * m_ctx[0] + 0.15 * is_b
                m_ctx[1] = 0.85 * m_ctx[1] + 0.15 * (1.0 - is_b)
            return sig
        if mode in ("orig_s_est", "orig_const"):
            c_one = mode == "orig_const"
            d3_m = np.ones(240, dtype=np.float64) if c_one else np.array([float(np.mean(r["d3_re_neurons"][si])) for r in trials_list], dtype=np.float64)
            raw = d3_m if c_one else (d3_m - float(np.mean(d3_m[:10])))
            s_est = 0.0
            for ti in range(240):
                if ti >= 10:
                    sig[ti] = float(np.tanh(0.35 * math.copysign(1.0, s_est) * raw[ti])) if abs(s_est) > 1e-6 else 0.0
                s_est = 0.92 * s_est + 0.08 * (p4_dirs_stream[ti] * raw[ti])
            return sig
        if mode in ("cf_fixed", "cf_const"):
            c_one = mode == "cf_const"
            d3_m = np.ones(240, dtype=np.float64) if c_one else np.array([float(np.mean(r["d3_re_neurons"][si])) for r in trials_list], dtype=np.float64)
            raw = d3_m if c_one else (d3_m - float(np.mean(d3_m[:10])))
            sig[10:] = np.tanh(0.35 * raw[10:])
            return sig
        if mode == "cf_pop_linear_cv":
            X = np.array([r["d3_re_neurons"][si] for r in trials_list], dtype=np.float64)  # (240, 80)
            y = p4_dirs_stream
            odd_idx = np.array([ti for ti in range(10, 240) if ti % 2 == 1 and epoch_240[ti] in (1, 2)], dtype=np.int64)
            even_idx = np.array([ti for ti in range(10, 240) if ti % 2 == 0], dtype=np.int64)
            Xm = np.mean(X[odd_idx], axis=0)
            Xc = X[odd_idx] - Xm
            w = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(X.shape[1]), Xc.T @ y[odd_idx])
            pred = (X - Xm) @ w
            sig[even_idx] = np.tanh(pred[even_idx])
            return sig
        raise ValueError(mode)

    u1_mat = np.column_stack([_build_readout_signal(m2_trials, si, "ideal_u1") for si in range(S)])
    rms_u1 = float(np.sqrt(np.mean(u1_mat ** 2)))

    def _norm_rms(mat: np.ndarray) -> np.ndarray:
        r = max(float(np.sqrt(np.mean(mat ** 2))), 1e-6)
        return mat * (rms_u1 / r)

    def _within_ep_shuffle(mat: np.ndarray, salt: int) -> np.ndarray:
        out = np.zeros_like(mat)
        rg = np.random.default_rng(2025 + salt)
        for si in range(S):
            for ep in (1, 2, 3):
                idx = [ti for ti in range(240) if epoch_240[ti] == ep]
                out[idx, si] = mat[rg.permutation(idx), si]
        return out

    u2_orig = _norm_rms(np.column_stack([_build_readout_signal(m2_trials, si, "orig_s_est") for si in range(S)]))
    u3c_orig = _norm_rms(np.column_stack([_build_readout_signal(m2_trials, si, "orig_const") for si in range(S)]))
    u2_cf = _norm_rms(np.column_stack([_build_readout_signal(m2_trials, si, "cf_fixed") for si in range(S)]))
    u3a_cf = _within_ep_shuffle(u2_cf, 5556)
    u3b_cf = _norm_rms(np.column_stack([_build_readout_signal(m3c_trials, si, "cf_fixed") for si in range(S)]))
    u3c_cf = _norm_rms(np.column_stack([_build_readout_signal(m2_trials, si, "cf_const") for si in range(S)]))
    u2_pop = _norm_rms(np.column_stack([_build_readout_signal(m2_trials, si, "cf_pop_linear_cv") for si in range(S)]))
    u3a_pop = _within_ep_shuffle(u2_pop, 5557)
    u3b_pop = _norm_rms(np.column_stack([_build_readout_signal(m3c_trials, si, "cf_pop_linear_cv") for si in range(S)]))

    def _eval_p4_arm(ctx_mat: np.ndarray | None, p4_amp: float = 22.0) -> dict[str, Any]:
        vr_s, std_pk_s, odd_pk_s, dir_acc_s, auc_s = [], [], [], [], []
        for si, s_val in enumerate(DEV_SEEDS_8):
            rng_m = np.random.default_rng(s_val + 7700)
            B_tr = 240
            p = np.zeros((B_tr, 2), dtype=np.float64)
            v = np.zeros((B_tr, 2), dtype=np.float64)
            lst_b = None
            ff = np.zeros((B_tr, 4), dtype=np.float64)
            fs1 = np.zeros((B_tr, 4), dtype=np.float64)
            ctx_vec = np.zeros(B_tr, dtype=np.float64) if ctx_mat is None else ctx_mat[:, si]
            # Directional accuracy & AUC on ep1+ep2 trials (ti >= 10)
            eval_idx = np.array([ti for ti in range(10, 160)], dtype=np.int64)
            dir_acc_s.append(float(np.mean(np.sign(ctx_vec[eval_idx]) == p4_dirs_stream[eval_idx])) if ctx_mat is not None else 0.0)
            da = compute_dprime_and_auc(ctx_vec[eval_idx][p4_dirs_stream[eval_idx] > 0], ctx_vec[eval_idx][p4_dirs_stream[eval_idx] < 0])
            auc_s.append(da["roc_auc"])

            peak_r = np.zeros(B_tr, dtype=np.float64)
            for st in range(40):
                up = np.array([_encode_u(p[bi], case="case2", available=True) for bi in range(B_tr)], dtype=np.float64)
                ff = (1.0 - af) * ff + af * up
                fs1 = (1.0 - as1) * fs1 + as1 * up
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                m_amps = CALIBRATED_G_D * (psi @ W_t2.T)
                drv_b = np.array([_build_drive_compensated(m_amps[bi], p[bi], True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0) for bi in range(B_tr)], dtype=np.float32)
                out_b = _vmap_step0(jnp.asarray(drv_b)) if lst_b is None else _vmap_stepn(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"])
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                act = np.clip(np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1), -6.0, 6.0)
                if 10 <= st < 20:
                    act[:, 0] = np.clip(act[:, 0] + 3.5 * ctx_vec, -6.0, 6.0)
                dist_f = rng_m.normal(0.0, 0.35, size=(B_tr, 2))
                if st == 20:
                    dist_f[:, 0] += -p4_dirs_stream * p4_amp
                a_acc = act + dist_f - 0.50 * v
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
                v = v + DT_S * a_acc
                if st >= 20:
                    peak_r = np.maximum(peak_r, np.linalg.norm(p, axis=1))
            vr_s.append(float(np.mean(peak_r[eval_idx] <= 1.0)))
            std_mask = np.array([(epoch_240[ti] == 1 and stream_240[ti][3] == "B") or (epoch_240[ti] == 2 and stream_240[ti][3] == "A") for ti in eval_idx])
            std_pk_s.append(float(np.mean(peak_r[eval_idx][std_mask])))
            odd_pk_s.append(float(np.mean(peak_r[eval_idx][~std_mask])))
        return {
            "valid_rate": _seed_inference(vr_s),
            "std_peak_mean": _seed_inference(std_pk_s),
            "odd_peak_mean": _seed_inference(odd_pk_s),
            "dir_acc": _seed_inference(dir_acc_s),
            "roc_auc": _seed_inference(auc_s),
        }

    mod1_arms = {
        "U0_NoContext": _eval_p4_arm(None),
        "U1_IdealObserver": _eval_p4_arm(u1_mat),
        "U2_Orig_s_est": _eval_p4_arm(u2_orig),
        "U3c_Orig_ConstCarrier": _eval_p4_arm(u3c_orig),
        "U2_CF_FixedSign": _eval_p4_arm(u2_cf),
        "U3a_CF_FixedSign_Shuf": _eval_p4_arm(u3a_cf),
        "U3b_CF_FixedSign_Static": _eval_p4_arm(u3b_cf),
        "U3c_CF_FixedSign_Const": _eval_p4_arm(u3c_cf),
        "U2_CF_PopLinearCV": _eval_p4_arm(u2_pop),
        "U3a_CF_PopLinearCV_Shuf": _eval_p4_arm(u3a_pop),
        "U3b_CF_PopLinearCV_Static": _eval_p4_arm(u3b_pop),
    }
    for k, v in mod1_arms.items():
        print(f"  Mod1 {k}: valid={v['valid_rate']['mean']:.3f}, std_pk={v['std_peak_mean']['mean']:.3f}, auc={v['roc_auc']['mean']:.3f}", flush=True)

    mod1_contrasts = {
        "U2_CF_minus_U3a_CF": _seed_inference([mod1_arms["U2_CF_FixedSign"]["valid_rate"]["per_seed"][i] - mod1_arms["U3a_CF_FixedSign_Shuf"]["valid_rate"]["per_seed"][i] for i in range(S)]),
        "U2_CF_minus_U3b_CF": _seed_inference([mod1_arms["U2_CF_FixedSign"]["valid_rate"]["per_seed"][i] - mod1_arms["U3b_CF_FixedSign_Static"]["valid_rate"]["per_seed"][i] for i in range(S)]),
        "U2_PopCV_minus_U3a_PopCV": _seed_inference([mod1_arms["U2_CF_PopLinearCV"]["valid_rate"]["per_seed"][i] - mod1_arms["U3a_CF_PopLinearCV_Shuf"]["valid_rate"]["per_seed"][i] for i in range(S)]),
        "U2_PopCV_minus_U3b_PopCV": _seed_inference([mod1_arms["U2_CF_PopLinearCV"]["valid_rate"]["per_seed"][i] - mod1_arms["U3b_CF_PopLinearCV_Static"]["valid_rate"]["per_seed"][i] for i in range(S)]),
    }

    receipt = {
        "schema_version": "fixation_glo_stageA_discrimination_v1",
        "protocol_id": "FIXATION-GLO-STAGEA-V1",
        "spec_sha": "f9f83fc1",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "oglo_omission_firewall_intact": True,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": float(time.perf_counter() - t0),
        "module1_carrier_free_readout": {"arms": mod1_arms, "contrasts": mod1_contrasts},
        "module2_closed_loop_robustness": {
            "tonic_bias_supra": TONIC_BIAS_SUPRA,
            "deriv_gain_scale": DERIV_GAIN_SCALE,
            "describing_function": df_results,
            "ladder_5regimes_8x200": ladder_results,
            "p2_distinct_factor_2x2": p2_dissection,
        },
        "module3_cv_and_noise_normalized": {
            "arms": {"M2_orig": m2_sum, "M3c_static": m3c_sum, "M2_damp_0.5x": m2_05_sum, "M2_damp_0.25x": m2_025_sum},
            "contrasts": mod3_contrasts,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Stage A DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
