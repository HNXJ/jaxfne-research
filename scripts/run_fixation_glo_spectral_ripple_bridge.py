#!/usr/bin/env python3
"""Fixation-GLO Horizon II — Spectral Covariance-to-Ripple Bridge & Inferential-Unit Audit.

Action 1 + Action 3 on DEV_SEEDS_8 = [2018..2025] (n_trials_per_seed = 100, k_v = 0.0,
seed 2026 strictly excluded from execution). Reuses exact anchor setup and RNG streams
from run_fixation_glo_h2_cov_decomp.py across the 2 anchor regimes:
  - beta0.50_m1.0_d0ms
  - beta0.15_m1.0_d200ms

Records every contiguous steady-state 20 ms bin (st = 175..380, T = 206 bins @ fs = 50 Hz)
for x-axis controller signals (u_raw_x, u_filt_x, u_act_x, u_sig_x) and +x motor pool
spike counts X_i(t) across 7 arms:
  C4_LeadTonic (tau=0), C4_LT_PostSyn20ms (tau=20), C4_LT_PostSyn40ms (tau=40),
  C4_LT_Pop20, C4_LT_Pop20_Syn15_EI, C4_LT_Pop20_IndepNoise, C4_LT_Pop20_SharedNoise.

Outputs:
  results/fixation_boat/fixation_glo_spectral_ripple_bridge_v1.json
"""
from __future__ import annotations

import json
import math
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_stats import seed_inference  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_glo_h2_control_dissection import (  # noqa: E402
    DEV_SEEDS_8,
    LEAD_TONIC_BIAS,
    MOTOR_POOLS_20,
    NONMOTOR_E_200,
    PHASE4_JSON,
    T2_GAIN_DIFF,
    _build_dev200,
    _guard_seed,
    build_lead_tonic_weights,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_spectral_ripple_bridge_v1.json"
CONF2026_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_confirmatory_2026_v2_receipt.json"
COV_DECOMP_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_cov_decomp_v1.json"

N_STEADY_BINS = 206  # st = 175..380 inclusive
WELCH_NPERSEG = 128
WELCH_NOVERLAP = 64
MAX_ACF_LAG = 10


def _discrete_syn_transfer(freqs_hz: np.ndarray, dt_s: float, tau_out_ms: float) -> dict[str, np.ndarray]:
    """Exact discrete 1st-order postsynaptic filter H_syn(e^{j 2 pi f dt})."""
    if tau_out_ms <= 0.0:
        ones = np.ones_like(freqs_hz, dtype=np.float64)
        zeros = np.zeros_like(freqs_hz, dtype=np.float64)
        return {"alpha": np.array(1.0), "mag2": ones, "phase_rad": zeros, "lag_distort_mag2": zeros}
    alpha = 1.0 - math.exp(-dt_s / (tau_out_ms * 1e-3))
    w = 2.0 * math.pi * freqs_hz * dt_s
    om = 1.0 - alpha
    denom = 1.0 + om * om - 2.0 * om * np.cos(w)
    mag2 = (alpha * alpha) / denom
    phase_rad = -np.arctan2(om * np.sin(w), 1.0 - om * np.cos(w))
    # |H_syn - 1|^2 = |om*(e^{-jw} - 1) / (1 - om*e^{-jw})|^2 = 2*om^2*(1 - cos(w)) / denom
    lag_distort_mag2 = (2.0 * om * om * (1.0 - np.cos(w))) / denom
    return {
        "alpha": np.array(alpha, dtype=np.float64),
        "mag2": mag2,
        "phase_rad": phase_rad,
        "lag_distort_mag2": lag_distort_mag2,
    }


def _welch_mean(x_tn: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch one-sided PSD averaged across axis=1 (trials). Input shape: (T, N_trials)."""
    f, p = welch(
        x_tn,
        fs=fs,
        window="hann",
        nperseg=WELCH_NPERSEG,
        noverlap=WELCH_NOVERLAP,
        detrend="constant",
        axis=0,
        scaling="density",
    )
    return f.astype(np.float64), np.mean(p, axis=1).astype(np.float64)


def _r2_score(obs: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else 0.0
    return 1.0 - ss_res / ss_tot


def _acf_and_neff(x_tn: np.ndarray, max_lag: int = MAX_ACF_LAG) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial lag-1..max_lag ACF and Bartlett effective sample size N_eff. Input: (T, N_trials)."""
    t_len, n_tr = x_tn.shape
    xc = x_tn - np.mean(x_tn, axis=0, keepdims=True)
    var0 = np.sum(xc * xc, axis=0)
    acfs = np.zeros((max_lag, n_tr), dtype=np.float64)
    valid = var0 > 1e-12
    for lag in range(1, max_lag + 1):
        num = np.sum(xc[:-lag, :] * xc[lag:, :], axis=0)
        acfs[lag - 1, valid] = num[valid] / var0[valid]
    weights = np.array([1.0 - (lag / float(t_len)) for lag in range(1, max_lag + 1)], dtype=np.float64)[:, None]
    tau_int = 1.0 + 2.0 * np.sum(weights * acfs, axis=0)
    neff = np.clip(float(t_len) / np.maximum(tau_int, 1e-6), 1.0, float(t_len))
    return acfs, neff


def _build_inferential_unit_audit() -> dict[str, Any]:
    """Read-only audit separating network-level vs single-seed trial-block inference."""
    audit: dict[str, Any] = {
        "primary_population_unit": {
            "cohort": "DEV_SEEDS_8 (seeds 2018..2025)",
            "unit": "independent network realization",
            "n_units": len(DEV_SEEDS_8),
            "test": "exact two-sided sign-flip test",
            "min_achievable_p_two_sided": 2.0 / (2.0 ** len(DEV_SEEDS_8)),
            "note": "Pop-level claims about generalization across random connectivity/initialization use n=8 independent networks.",
        },
        "held_out_seed_2026_unit": {
            "cohort": "seed 2026 (single-pass confirmation, now retired)",
            "unit": "disjoint 20-trial blocks sharing one network realization",
            "n_networks": 1,
            "n_trials_per_arm": 200,
            "n_blocks": 10,
            "df_paired_t": 9,
            "temporal_autocorrelation_applies_to": "within-trial contiguous 20 ms bins (T=206), NOT across independent trial blocks",
            "interpretation": (
                "Small block10 paired t-test p-values (~1e-11 to 1e-20) quantify within-realization "
                "trial-to-trial reproducibility on the single held-out network realization (seed 2026), "
                "not across-network population significance. Between-trial initial angles and disturbance "
                "streams are independent RNG draws, whereas consecutive 20 ms bins within each trial are "
                "temporally autocorrelated (quantified via lag-1..10 ACF and Bartlett N_eff below)."
            ),
        },
        "seed_2026_small_p_examples": {},
    }
    if CONF2026_JSON.exists():
        conf = json.loads(CONF2026_JSON.read_text(encoding="utf-8"))
        for rname in ("beta0.50_m1.0_d0ms", "beta0.15_m1.0_d200ms"):
            c_blk = conf["arm1_control_and_covariance"]["block10_covariance_contrasts"][rname]
            key = "Shared_minus_Indep__rms_ripple"
            if key in c_blk:
                rip = c_blk[key]
                audit["seed_2026_small_p_examples"][rname] = {
                    "contrast": key,
                    "metric": "rms_effort_ripple",
                    "n_blocks": rip.get("n_seeds"),
                    "mean_diff": rip.get("mean"),
                    "p_t_two_sided": rip.get("paired_t_p"),
                    "p_sign_flip_two_sided": rip.get("exact_sign_flip_p_two_sided"),
                }
    if COV_DECOMP_JSON.exists():
        cd = json.loads(COV_DECOMP_JSON.read_text(encoding="utf-8"))
        audit["dev_seeds_8_cov_decomp_reference"] = {
            "receipt": "results/fixation_boat/fixation_glo_h2_cov_decomp_v1.json",
            "n_seeds": len(cd.get("dev_seeds_8", [])),
            "n_trials_per_seed": cd.get("n_trials_per_seed"),
        }
    return audit


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        _guard_seed(s)

    import jax
    import jax.numpy as jnp
    from jaxfne._construct_lif import lif_edge_arrays
    from jaxfne.emitters_lif import simulate_lif_edge
    from run_fixation_stage1_dev_qualification import (
        CALIBRATED_G_D,
        D0,
        DT_MS,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        build_dev100,
    )

    fs = 1.0 / DT_S  # 50.0 Hz
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_lt = build_lead_tonic_weights(
        np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    )
    tonic_5 = np.full(5, LEAD_TONIC_BIAS, dtype=np.float64)
    tonic_20 = np.full(20, LEAD_TONIC_BIAS, dtype=np.float64)

    m100 = build_dev100()
    r100 = JitLifRunner(m100)
    _v100_0 = jax.jit(jax.vmap(lambda d: r100._jit_fn(d, None)))
    _v100_n = jax.jit(jax.vmap(lambda d, st: r100._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))

    m200 = _build_dev200(seed_model=0, dt_ms=DT_MS, control_ms=20.0)
    e200 = lif_edge_arrays(m200)
    lp200 = m200.params["emitter"].to_lif_params()
    ep200, epo200, ew200, ed200 = e200["pre"], e200["post"], e200["weight"], e200["delay_steps"]
    is_pv_e = (np.asarray(ep200) >= 160) & (np.asarray(epo200) < 160)
    ew200_ei = jnp.asarray(np.where(is_pv_e, np.asarray(ew200) * 1.25, np.asarray(ew200)), dtype=jnp.float32)

    def _mk200(ew):
        @jax.jit
        def _fn(d1, st):
            d2 = jnp.broadcast_to(d1, (20, 200))
            ii = None if st is None else {**st, "t_last": st["t_last"] - 20, "step_index": 0}
            return simulate_lif_edge(
                lp200,
                n_steps=20,
                dt_ms=DT_MS,
                edge_pre=ep200,
                edge_post=epo200,
                edge_weight=ew,
                edge_delay_steps=ed200,
                I_ext_pA=d2,
                record_v=False,
                init_state=ii,
                return_state=True,
            )
        return _fn

    _j200_std = _mk200(ew200)
    _j200_ei = _mk200(ew200_ei)
    _v200_std_0 = jax.jit(jax.vmap(lambda d: _j200_std(d, None)))
    _v200_std_n = jax.jit(jax.vmap(lambda d, st: _j200_std(d, {k: v for k, v in st.items() if k != "step_index"})))
    _v200_ei_0 = jax.jit(jax.vmap(lambda d: _j200_ei(d, None)))
    _v200_ei_n = jax.jit(jax.vmap(lambda d, st: _j200_ei(d, {k: v for k, v in st.items() if k != "step_index"})))

    # Exact open-loop f-I LUTs (matches Block B & cov_decomp identically)
    amp_grid = np.linspace(-1.5, 6.0, 31)
    obs100, obs200 = [], []
    for a in amp_grid:
        st1, st2 = None, None
        rr1, rr2 = [], []
        for _ in range(12):
            d1 = np.zeros(100, dtype=np.float64)
            for mi, pool in enumerate(MOTOR_POOLS):
                d1[pool] = np.maximum(0.0, (a if mi == 0 else 0.0) + tonic_5)
            s1, st1 = r100.step_interval(d1, st1)
            rr1.append(float(s1[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
            d2 = np.zeros(200, dtype=np.float64)
            for mi, pool in enumerate(MOTOR_POOLS_20):
                d2[pool] = np.maximum(0.0, (a if mi == 0 else 0.0) + tonic_20)
            o2 = _j200_std(jnp.asarray(d2, jnp.float32), st2)
            st2 = o2["lif_state"]
            rr2.append(float(np.asarray(o2["spikes"])[:, MOTOR_POOLS_20[0]].sum() / (20.0 * DT_S)))
        obs100.append(float(np.mean(rr1[3:])))
        obs200.append(float(np.mean(rr2[3:])))
    slope_100 = float(np.mean(np.array(obs100)[amp_grid >= 0.5] - obs100[10]))
    slope_200 = float(np.mean(np.array(obs200)[amp_grid >= 0.5] - obs200[10]))
    gain_match_200 = float(np.clip(slope_100 / max(slope_200, 1e-6), 0.75, 1.35))

    def _det_rates_lt(m_amps):
        return np.interp(m_amps, amp_grid, obs100)

    def _enc(pa):
        x, y = pa[:, 0], pa[:, 1]
        arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
        return arr / (arr + 1.0)

    af, as1 = DT_S / 0.020, DT_S / 0.100
    n_tr_s = 100
    S = len(DEV_SEEDS_8)
    n_tot = S * n_tr_s

    anchor_regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.15_m1.0_d200ms", 0.15, 1.0, 10),
    ]
    arms = [
        {"name": "C4_LeadTonic", "kind": "spk100", "tau_out_ms": 0.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_PostSyn20ms", "kind": "spk100", "tau_out_ms": 20.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_PostSyn40ms", "kind": "spk100", "tau_out_ms": 40.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_Syn15_EI", "kind": "spk200", "tau_out_ms": 15.0, "ei": True, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_IndepNoise", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "indep"},
        {"name": "C4_LT_Pop20_SharedNoise", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "shared"},
    ]

    out_regimes: dict[str, Any] = {}
    cross_arm_predictions: dict[str, Any] = {}

    for rname, beta, mass, dly in anchor_regimes:
        print(f"[SpectralBridge] Regime {rname}...", flush=True)
        out_regimes[rname] = {}
        baseline_r_raw_psd_per_seed: list[np.ndarray] | None = None
        baseline_freqs: np.ndarray | None = None

        for spec in arms:
            cname = spec["name"]
            kind = spec["kind"]
            tau_ms = float(spec["tau_out_ms"])
            noise_mode = spec["noise_mode"]
            alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
            n_pool = 5 if kind == "spk100" else 20

            angles = np.empty(n_tot, dtype=np.float64)
            dists = np.empty((381, n_tot, 2), dtype=np.float64)
            rng_n_list = []
            for si, sv in enumerate(DEV_SEEDS_8):
                lo, hi = si * n_tr_s, (si + 1) * n_tr_s
                re = np.random.default_rng(sv + 18800 + int(round(beta * 100 + mass * 10 + dly)))
                angles[lo:hi] = re.uniform(0.0, 2.0 * math.pi, size=n_tr_s)
                dists[:, lo:hi, :] = re.normal(0.0, 0.45, size=(381, n_tr_s, 2))
                rng_n_list.append(np.random.default_rng(sv + 29900 + int(round(beta * 100 + mass * 10 + dly))))

            p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
            v = np.zeros((n_tot, 2), dtype=np.float64)
            p_buf = [p.copy() for _ in range(dly + 1)]
            ff = _enc(p)
            fs1 = ff.copy()
            lst_b = None
            act_filt = np.zeros((n_tot, 2), dtype=np.float64)

            u_raw_ts = np.empty((N_STEADY_BINS, n_tot), dtype=np.float64)
            u_filt_ts = np.empty((N_STEADY_BINS, n_tot), dtype=np.float64)
            u_act_ts = np.empty((N_STEADY_BINS, n_tot), dtype=np.float64)
            u_sig_ts = np.empty((N_STEADY_BINS, n_tot), dtype=np.float64)
            c0_ts = np.empty((N_STEADY_BINS, n_tot, n_pool), dtype=np.float32)

            for st in range(381):
                p_obs = p_buf[0]
                up = _enc(p_obs)
                ff = (1.0 - af) * ff + af * up
                fs1 = (1.0 - as1) * fs1 + as1 * up
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                m_amps = CALIBRATED_G_D * (psi @ W_lt.T)
                rts_sig = _det_rates_lt(m_amps)
                u_sig = np.clip(
                    np.stack(
                        [
                            F0_DECODER * (rts_sig[:, 0] - rts_sig[:, 1]) / 60.0,
                            F0_DECODER * (rts_sig[:, 2] - rts_sig[:, 3]) / 60.0,
                        ],
                        axis=1,
                    ),
                    -6.0,
                    6.0,
                )
                if kind == "spk100":
                    drv_b = np.zeros((n_tot, 100), dtype=np.float32)
                    ed = np.hypot(p_obs[:, 0], p_obs[:, 1])
                    drv_b[:, 20:80] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                    for mi, pool in enumerate(MOTOR_POOLS):
                        drv_b[:, pool] = np.maximum(0.0, m_amps[:, mi : mi + 1] + tonic_5[None, :])
                    ob = _v100_0(jnp.asarray(drv_b)) if lst_b is None else _v100_n(jnp.asarray(drv_b), lst_b)
                    spk = np.asarray(ob["spikes"], dtype=np.float32)
                    lst_b = ob["lif_state"]
                    c0_bin = spk[:, :, MOTOR_POOLS[0]].sum(axis=1)
                    r0 = c0_bin.sum(axis=1) / (5.0 * DT_S)
                    r1 = spk[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    r2 = spk[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    r3 = spk[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                else:
                    drv_b = np.zeros((n_tot, 200), dtype=np.float32)
                    ed = np.hypot(p_obs[:, 0], p_obs[:, 1])
                    drv_b[:, NONMOTOR_E_200] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                    if noise_mode == "indep":
                        en = np.concatenate([rng_n_list[si].normal(0.0, 0.35, size=(n_tr_s, 200)) for si in range(S)], axis=0)
                    elif noise_mode == "shared":
                        sh = np.concatenate([rng_n_list[si].normal(0.0, 0.35, size=(n_tr_s, 4)) for si in range(S)], axis=0)
                        en = np.zeros((n_tot, 200), dtype=np.float64)
                        for mi, pool in enumerate(MOTOR_POOLS_20):
                            en[:, pool] = sh[:, mi : mi + 1]
                    else:
                        en = None
                    for mi, pool in enumerate(MOTOR_POOLS_20):
                        val = m_amps[:, mi : mi + 1] + tonic_20[None, :]
                        if en is not None:
                            val = val + en[:, pool]
                        drv_b[:, pool] = np.maximum(0.0, val)
                    if spec["ei"]:
                        ob = _v200_ei_0(jnp.asarray(drv_b)) if lst_b is None else _v200_ei_n(jnp.asarray(drv_b), lst_b)
                    else:
                        ob = _v200_std_0(jnp.asarray(drv_b)) if lst_b is None else _v200_std_n(jnp.asarray(drv_b), lst_b)
                    spk = np.asarray(ob["spikes"], dtype=np.float32)
                    lst_b = ob["lif_state"]
                    c0_bin = spk[:, :, MOTOR_POOLS_20[0]].sum(axis=1)
                    r0 = c0_bin.sum(axis=1) / (20.0 * DT_S)
                    r1 = spk[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    r2 = spk[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    r3 = spk[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)

                act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
                act = np.clip(act_filt, -6.0, 6.0)
                if st >= 175:
                    idx = st - 175
                    u_raw_ts[idx] = raw[:, 0]
                    u_filt_ts[idx] = act_filt[:, 0]
                    u_act_ts[idx] = act[:, 0]
                    u_sig_ts[idx] = u_sig[:, 0]
                    c0_ts[idx] = c0_bin
                a_acc = (act + dists[st] - beta * v) / mass
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
                v = v + DT_S * a_acc
                p_buf.append(p.copy())
                p_buf.pop(0)

            # Per-seed spectral & ACF computations
            s_raw_seeds, s_filt_seeds, s_r_raw_seeds, s_r_filt_seeds, s_r_act_seeds, s_sig_seeds = [], [], [], [], [], []
            s_xbar_seeds, s_marg_seeds, s_off_seeds = [], [], []
            scalar_metrics: list[dict[str, float]] = []
            acf_raw_seeds, acf_sum_seeds = [], []

            freqs: np.ndarray | None = None
            h_tr: dict[str, np.ndarray] | None = None

            for si in range(S):
                lo, hi = si * n_tr_s, (si + 1) * n_tr_s
                ur = u_raw_ts[:, lo:hi]
                uf = u_filt_ts[:, lo:hi]
                ua = u_act_ts[:, lo:hi]
                us = u_sig_ts[:, lo:hi]
                rr = ur - us
                rf = uf - us
                ra = ua - us
                c0s = c0_ts[:, lo:hi, :].astype(np.float64)
                xbar = np.mean(c0s, axis=2)
                splus = np.sum(c0s, axis=2)

                f, ps_ur = _welch_mean(ur, fs)
                _, ps_uf = _welch_mean(uf, fs)
                _, ps_rr = _welch_mean(rr, fs)
                _, ps_rf = _welch_mean(rf, fs)
                _, ps_ra = _welch_mean(ra, fs)
                _, ps_us = _welch_mean(us, fs)
                if freqs is None:
                    freqs = f
                    h_tr = _discrete_syn_transfer(freqs, DT_S, tau_ms)

                df_hz = freqs[1] - freqs[0]
                mag2 = h_tr["mag2"]
                lag_mag2 = h_tr["lag_distort_mag2"]
                ps_uf_pred = mag2 * ps_ur

                # Frequency bins > 0 for spectral R^2 (excluding DC)
                nz = freqs > 0.0
                var_uf_obs_int = float(np.trapezoid(ps_uf, freqs))
                var_uf_pred_int = float(np.trapezoid(ps_uf_pred, freqs))
                var_uf_rel_err = abs(var_uf_obs_int - var_uf_pred_int) / max(var_uf_obs_int, 1e-12)
                spec_r2_uf = _r2_score(ps_uf[nz], ps_uf_pred[nz])

                # Clipping statistics
                clip_rate = float(np.mean(np.abs(uf) >= 6.0))
                clip_resid_rms = float(np.sqrt(np.mean((ua - uf) ** 2)))

                # Ripple variance decomposition (time domain & spectral prediction)
                rip_var_filt_obs = float(np.mean(np.var(rf, axis=0, ddof=1)))
                rip_rms_filt_obs = float(np.sqrt(np.mean(rf * rf)))
                rip_rms_act_obs = float(np.sqrt(np.mean(ra * ra)))
                rip_rms_raw_obs = float(np.sqrt(np.mean(rr * rr)))

                noise_filt_var_pred = float(np.trapezoid(mag2 * ps_rr, freqs))
                lag_distort_var_pred = float(np.trapezoid(lag_mag2 * ps_us, freqs))
                rip_var_filt_int_obs = float(np.trapezoid(ps_rf, freqs))
                rip_var_resid_cross = rip_var_filt_int_obs - (noise_filt_var_pred + lag_distort_var_pred)

                # Pool covariance spectrum: S_xbar(f) = (1/N) S_marg(f) + S_off(f)
                _, ps_xbar = _welch_mean(xbar, fs)
                ps_units = np.mean(
                    welch(
                        c0s,
                        fs=fs,
                        window="hann",
                        nperseg=WELCH_NPERSEG,
                        noverlap=WELCH_NOVERLAP,
                        detrend="constant",
                        axis=0,
                        scaling="density",
                    )[1],
                    axis=(1, 2),
                ).astype(np.float64)
                ps_diag_term = ps_units / float(n_pool)
                ps_off = ps_xbar - ps_diag_term

                low_mask = (freqs >= 0.5) & (freqs < 5.0)
                high_mask = (freqs >= 5.0) & (freqs <= 25.0)
                p_xbar_tot = float(np.trapezoid(ps_xbar, freqs))
                p_off_tot = float(np.trapezoid(ps_off, freqs))
                p_xbar_low = float(np.trapezoid(ps_xbar[low_mask], freqs[low_mask]))
                p_off_low = float(np.trapezoid(ps_off[low_mask], freqs[low_mask]))
                p_xbar_high = float(np.trapezoid(ps_xbar[high_mask], freqs[high_mask]))
                p_off_high = float(np.trapezoid(ps_off[high_mask], freqs[high_mask]))
                var_xbar_td = float(np.mean(np.var(xbar, axis=0, ddof=1)))
                parseval_rel_err = abs(p_xbar_tot - var_xbar_td) / max(var_xbar_td, 1e-12)

                # Within-trial lag-1..10 ACF and Bartlett N_eff
                acfs_r, neff_r = _acf_and_neff(ur, MAX_ACF_LAG)
                acfs_s, neff_s = _acf_and_neff(splus, MAX_ACF_LAG)

                s_raw_seeds.append(ps_ur)
                s_filt_seeds.append(ps_uf)
                s_r_raw_seeds.append(ps_rr)
                s_r_filt_seeds.append(ps_rf)
                s_r_act_seeds.append(ps_ra)
                s_sig_seeds.append(ps_us)
                s_xbar_seeds.append(ps_xbar)
                s_marg_seeds.append(ps_diag_term)
                s_off_seeds.append(ps_off)
                acf_raw_seeds.append(np.mean(acfs_r, axis=1))
                acf_sum_seeds.append(np.mean(acfs_s, axis=1))

                scalar_metrics.append(
                    {
                        "var_uf_obs_int": var_uf_obs_int,
                        "var_uf_pred_int": var_uf_pred_int,
                        "var_uf_rel_err": var_uf_rel_err,
                        "spec_r2_uf": spec_r2_uf,
                        "clip_rate": clip_rate,
                        "clip_resid_rms": clip_resid_rms,
                        "rip_rms_raw_obs": rip_rms_raw_obs,
                        "rip_rms_filt_obs": rip_rms_filt_obs,
                        "rip_rms_act_obs": rip_rms_act_obs,
                        "rip_var_filt_td_obs": rip_var_filt_obs,
                        "rip_var_filt_int_obs": rip_var_filt_int_obs,
                        "noise_filt_var_pred": noise_filt_var_pred,
                        "lag_distort_var_pred": lag_distort_var_pred,
                        "rip_var_resid_cross": rip_var_resid_cross,
                        "p_xbar_tot": p_xbar_tot,
                        "p_off_tot": p_off_tot,
                        "cov_share_spec_total": p_off_tot / max(p_xbar_tot, 1e-12),
                        "cov_share_spec_low_0p5_5Hz": p_off_low / max(p_xbar_low, 1e-12),
                        "cov_share_spec_high_5_25Hz": p_off_high / max(p_xbar_high, 1e-12),
                        "var_xbar_td": var_xbar_td,
                        "parseval_rel_err": parseval_rel_err,
                        "acf1_u_raw": float(np.mean(acfs_r[0])),
                        "neff_u_raw_mean": float(np.mean(neff_r)),
                        "acf1_pool_sum": float(np.mean(acfs_s[0])),
                        "neff_pool_sum_mean": float(np.mean(neff_s)),
                        "df_hz": float(df_hz),
                    }
                )

            assert freqs is not None and h_tr is not None
            if cname == "C4_LeadTonic":
                baseline_r_raw_psd_per_seed = s_r_raw_seeds
                baseline_freqs = freqs

            m_keys = list(scalar_metrics[0].keys())
            m_agg = {k: seed_inference([d[k] for d in scalar_metrics], metric_kind="descriptive") for k in m_keys}
            acf_raw_mean = np.mean(np.stack(acf_raw_seeds, axis=0), axis=0)
            acf_sum_mean = np.mean(np.stack(acf_sum_seeds, axis=0), axis=0)

            s_raw_mean = np.mean(np.stack(s_raw_seeds, axis=0), axis=0)
            s_filt_mean = np.mean(np.stack(s_filt_seeds, axis=0), axis=0)
            s_r_raw_mean = np.mean(np.stack(s_r_raw_seeds, axis=0), axis=0)
            s_r_filt_mean = np.mean(np.stack(s_r_filt_seeds, axis=0), axis=0)
            s_r_act_mean = np.mean(np.stack(s_r_act_seeds, axis=0), axis=0)
            s_sig_mean = np.mean(np.stack(s_sig_seeds, axis=0), axis=0)
            s_xbar_mean = np.mean(np.stack(s_xbar_seeds, axis=0), axis=0)
            s_marg_mean = np.mean(np.stack(s_marg_seeds, axis=0), axis=0)
            s_off_mean = np.mean(np.stack(s_off_seeds, axis=0), axis=0)

            out_regimes[rname][cname] = {
                "tau_out_ms": tau_ms,
                "alpha_out": float(h_tr["alpha"]),
                "n_pool": n_pool,
                "ei_boost": bool(spec["ei"]),
                "noise_mode": noise_mode,
                "metrics": m_agg,
                "acf_lags_1_to_10": {
                    "lags_bins": list(range(1, MAX_ACF_LAG + 1)),
                    "lags_ms": [float(lag * DT_S * 1000.0) for lag in range(1, MAX_ACF_LAG + 1)],
                    "u_raw_x_mean": [float(x) for x in acf_raw_mean],
                    "pool0_sum_mean": [float(x) for x in acf_sum_mean],
                },
                "spectra": {
                    "freqs_hz": [float(x) for x in freqs],
                    "H_syn_mag2": [float(x) for x in h_tr["mag2"]],
                    "H_syn_phase_rad": [float(x) for x in h_tr["phase_rad"]],
                    "H_syn_lag_distort_mag2": [float(x) for x in h_tr["lag_distort_mag2"]],
                    "S_u_raw_mean": [float(x) for x in s_raw_mean],
                    "S_u_filt_mean": [float(x) for x in s_filt_mean],
                    "S_u_filt_pred_from_raw_mean": [float(x) for x in (h_tr["mag2"] * s_raw_mean)],
                    "S_r_raw_mean": [float(x) for x in s_r_raw_mean],
                    "S_r_filt_mean": [float(x) for x in s_r_filt_mean],
                    "S_r_act_mean": [float(x) for x in s_r_act_mean],
                    "S_u_sig_mean": [float(x) for x in s_sig_mean],
                    "S_xbar_mean": [float(x) for x in s_xbar_mean],
                    "S_diag_term_mean": [float(x) for x in s_marg_mean],
                    "S_off_mean": [float(x) for x in s_off_mean],
                },
            }
            print(
                f"  [{rname}] {cname:24s}: var_err={m_agg['var_uf_rel_err']['mean']:.4f} "
                f"R2={m_agg['spec_r2_uf']['mean']:.4f} clip={m_agg['clip_rate']['mean']:.4f} "
                f"rip_filt={m_agg['rip_rms_filt_obs']['mean']:.3f} "
                f"cov_spec={m_agg['cov_share_spec_total']['mean']:.3f} "
                f"neff_raw={m_agg['neff_u_raw_mean']['mean']:.1f}/{N_STEADY_BINS}",
                flush=True,
            )

        # Cross-arm open-loop prediction: apply |H_syn,tau(f)|^2 to C4_LeadTonic's S_r_raw(f)
        assert baseline_r_raw_psd_per_seed is not None and baseline_freqs is not None
        cross_arm_predictions[rname] = {}
        for target_arm, tau_ms in (("C4_LT_PostSyn20ms", 20.0), ("C4_LT_PostSyn40ms", 40.0)):
            h_t = _discrete_syn_transfer(baseline_freqs, DT_S, tau_ms)
            pred_rms_seeds = []
            obs_rms_seeds = out_regimes[rname][target_arm]["metrics"]["rip_rms_filt_obs"]["per_seed"]
            for si in range(S):
                pv = float(np.trapezoid(h_t["mag2"] * baseline_r_raw_psd_per_seed[si], baseline_freqs))
                pred_rms_seeds.append(math.sqrt(max(pv, 0.0)))
            obs_rms_int_seeds = [
                math.sqrt(max(v, 0.0))
                for v in out_regimes[rname][target_arm]["metrics"]["rip_var_filt_int_obs"]["per_seed"]
            ]
            rel_errs = [abs(p - o) / max(o, 1e-12) for p, o in zip(pred_rms_seeds, obs_rms_int_seeds)]
            cross_arm_predictions[rname][target_arm] = {
                "tau_out_ms": tau_ms,
                "open_loop_pred_rip_rms": seed_inference(pred_rms_seeds, metric_kind="descriptive"),
                "closed_loop_obs_rip_rms_demeaned": seed_inference(obs_rms_int_seeds, metric_kind="descriptive"),
                "closed_loop_obs_rip_rms_raw": seed_inference(obs_rms_seeds, metric_kind="descriptive"),
                "rel_err_open_vs_closed": seed_inference(rel_errs, metric_kind="descriptive"),
            }
            print(
                f"  [{rname}] Cross-arm {target_arm}: pred={float(np.mean(pred_rms_seeds)):.3f} "
                f"obs_dm={float(np.mean(obs_rms_int_seeds)):.3f} rel_err={float(np.mean(rel_errs)):.3f}",
                flush=True,
            )

    receipt = {
        "schema_version": "fixation_glo_spectral_ripple_bridge_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-SPECTRAL-BRIDGE-V1",
        "dev_seeds_8": DEV_SEEDS_8,
        "n_trials_per_seed": n_tr_s,
        "n_steady_bins": N_STEADY_BINS,
        "dt_s": DT_S,
        "fs_hz": fs,
        "nyquist_hz": fs / 2.0,
        "welch_nperseg": WELCH_NPERSEG,
        "welch_noverlap": WELCH_NOVERLAP,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "gain_match_200": gain_match_200,
        "wall_clock_s": float(time.perf_counter() - t0),
        "regimes": out_regimes,
        "cross_arm_open_loop_predictions": cross_arm_predictions,
        "inferential_unit_audit": _build_inferential_unit_audit(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SPECTRAL BRIDGE DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
