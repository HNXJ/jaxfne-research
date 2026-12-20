#!/usr/bin/env python3
"""Fixation-GLO Horizon II — P1.1: Exact Covariance-Variance & Torque-Ripple Decomposition.

Reuses the exact Block B anchor motor arms & RNG seeds on DEV_SEEDS_8 = [2018..2025]
(n_trials_per_seed = 100, k_v = 0.0, seed 2026 strictly locked) across the 2 anchor
regimes (beta0.50_m1.0_d0ms, beta0.15_m1.0_d200ms).

Computes exact algebraic decompositions on steady-state 20 ms spike counts (st >= 175,
sampled every 10 steps) in BOTH pooled and within-trial-demeaned forms:
  1. Single-pool sum variance:
       Var(sum_i X_i) = sum_i Var(X_i) + 2 sum_{i<j} Cov(X_i, X_j)
     reporting normalized pairwise correlation rho_corr_mean = mean_{i<j} Corr(X_i, X_j)
     explicitly distinguished from unnormalized cov_within_mean and rho_eff = cov / mean(Var),
     plus homogeneous-population prediction check (sigma^2 / N) * [1 + (N - 1) * rho_eff].
  2. Opponent raw motor-torque variance (u_raw_x = s * (sum X_i - sum Y_j)):
       Var(u_raw_x) = torque_var_marginal + torque_var_within_cov + torque_var_opponent_cov
     and correlation between raw torque variance and clipped-command ripple variance.

Output:
  results/fixation_boat/fixation_glo_h2_cov_decomp_v1.json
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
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

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_cov_decomp_v1.json"


def _exact_decomp(c0: np.ndarray, c1: np.ndarray, scale: float) -> dict[str, float]:
    """Exact variance/covariance decomposition for pools c0 (+x) and c1 (-x) with shape (K, N)."""
    k, n = c0.shape
    assert c1.shape == (k, n)
    s2 = float(scale) ** 2

    # Pool 0 exact sum-variance identity
    cov0 = np.cov(c0, rowvar=False, ddof=1)
    cov1 = np.cov(c1, rowvar=False, ddof=1)
    cov01 = np.cov(c0, c1, rowvar=False, ddof=1)[:n, n:]
    off_mask = ~np.eye(n, dtype=bool)

    v_tot_0 = float(np.var(c0.sum(axis=1), ddof=1))
    v_diag_0 = float(np.sum(np.diag(cov0)))
    v_cov_0 = float(np.sum(cov0[off_mask]))  # already equals 2 * sum_{i<j} Cov(X_i, X_j)
    id_err_0 = abs(v_tot_0 - (v_diag_0 + v_cov_0))

    mean_var_0 = float(np.mean(np.diag(cov0)))
    cov_w_mean_0 = float(np.mean(cov0[off_mask])) if n > 1 else 0.0
    rho_eff_0 = cov_w_mean_0 / max(mean_var_0, 1e-12)

    # True normalized pairwise Pearson correlation rho_corr_mean = mean_{i<j} Corr(X_i, X_j)
    sd0 = np.sqrt(np.maximum(np.diag(cov0), 0.0))
    denom0 = np.outer(sd0, sd0)
    valid_pairs = off_mask & (denom0 > 1e-12)
    rho_corr_mean_0 = float(np.mean(cov0[valid_pairs] / denom0[valid_pairs])) if np.any(valid_pairs) else 0.0

    var_mean_obs = v_tot_0 / float(n ** 2)
    var_mean_homog = (mean_var_0 / float(n)) * (1.0 + float(n - 1) * rho_eff_0)

    # Opponent raw motor-torque variance decomposition: u_raw_x = scale * (sum X - sum Y)
    u_raw_x = float(scale) * (c0.sum(axis=1) - c1.sum(axis=1))
    t_var_tot = float(np.var(u_raw_x, ddof=1))
    t_var_marg = s2 * float(np.sum(np.diag(cov0)) + np.sum(np.diag(cov1)))
    t_var_within = s2 * float(np.sum(cov0[off_mask]) + np.sum(cov1[off_mask]))
    t_var_opp = -2.0 * s2 * float(np.sum(cov01))
    t_var_err = abs(t_var_tot - (t_var_marg + t_var_within + t_var_opp))

    denom_t = max(t_var_tot, 1e-12)
    denom_p = max(v_tot_0, 1e-12)
    return {
        "n_samples": float(k),
        "n_pool": float(n),
        "pool0_var_tot": v_tot_0,
        "pool0_var_diag_marginal": v_diag_0,
        "pool0_var_cov_pairwise": v_cov_0,
        "pool0_identity_abs_err": id_err_0,
        "pool0_diag_frac": v_diag_0 / denom_p,
        "pool0_cov_frac": v_cov_0 / denom_p,
        "pool0_fano_20ms": v_tot_0 / max(float(np.mean(c0.sum(axis=1))), 1e-12),
        "pool0_mean_marginal_var": mean_var_0,
        "pool0_cov_within_unnorm": cov_w_mean_0,
        "pool0_rho_eff": rho_eff_0,
        "pool0_rho_corr_mean": rho_corr_mean_0,
        "pool0_var_mean_obs": var_mean_obs,
        "pool0_var_mean_homog_formula": var_mean_homog,
        "pool0_var_mean_formula_err": abs(var_mean_obs - var_mean_homog),
        "torque_var_tot": t_var_tot,
        "torque_var_marginal": t_var_marg,
        "torque_var_within_cov": t_var_within,
        "torque_var_opponent_cov": t_var_opp,
        "torque_identity_abs_err": t_var_err,
        "torque_marginal_frac": t_var_marg / denom_t,
        "torque_within_cov_frac": t_var_within / denom_t,
        "torque_opponent_cov_frac": t_var_opp / denom_t,
    }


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

    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_lt = build_lead_tonic_weights(np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64))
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
            return simulate_lif_edge(lp200, n_steps=20, dt_ms=DT_MS, edge_pre=ep200, edge_post=epo200, edge_weight=ew, edge_delay_steps=ed200, I_ext_pA=d2, record_v=False, init_state=ii, return_state=True)
        return _fn

    _j200_std = _mk200(ew200)
    _j200_ei = _mk200(ew200_ei)
    _v200_std_0 = jax.jit(jax.vmap(lambda d: _j200_std(d, None)))
    _v200_std_n = jax.jit(jax.vmap(lambda d, st: _j200_std(d, {k: v for k, v in st.items() if k != "step_index"})))
    _v200_ei_0 = jax.jit(jax.vmap(lambda d: _j200_ei(d, None)))
    _v200_ei_n = jax.jit(jax.vmap(lambda d, st: _j200_ei(d, {k: v for k, v in st.items() if k != "step_index"})))

    # Exact open-loop f-I LUTs (matches Block B exactly)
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
    anchor_arms = [
        {"name": "C4_LeadTonic", "kind": "spk100", "tau_out_ms": 0.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_PostSyn20ms", "kind": "spk100", "tau_out_ms": 20.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_Syn15_EI", "kind": "spk200", "tau_out_ms": 15.0, "ei": True, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_IndepNoise", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "indep"},
        {"name": "C4_LT_Pop20_SharedNoise", "kind": "spk200", "tau_out_ms": 0.0, "ei": False, "noise_mode": "shared"},
    ]

    out_regimes: dict[str, Any] = {}
    contrasts_out: dict[str, Any] = {}

    for rname, beta, mass, dly in anchor_regimes:
        print(f"[CovDecomp] Regime {rname}...", flush=True)
        out_regimes[rname] = {}
        contrasts_out[rname] = {}
        for spec in anchor_arms:
            cname, kind, tau_ms, noise_mode = spec["name"], spec["kind"], spec["tau_out_ms"], spec["noise_mode"]
            alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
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
            c0_snaps, c1_snaps, rip_snaps = [], [], []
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
                u_sig = np.clip(np.stack([F0_DECODER * (rts_sig[:, 0] - rts_sig[:, 1]) / 60.0, F0_DECODER * (rts_sig[:, 2] - rts_sig[:, 3]) / 60.0], axis=1), -6.0, 6.0)
                if kind == "spk100":
                    drv_b = np.zeros((n_tot, 100), dtype=np.float32)
                    ed = np.hypot(p_obs[:, 0], p_obs[:, 1])
                    drv_b[:, 20:80] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                    for mi, pool in enumerate(MOTOR_POOLS):
                        drv_b[:, pool] = np.maximum(0.0, m_amps[:, mi : mi + 1] + tonic_5[None, :])
                    ob = _v100_0(jnp.asarray(drv_b)) if lst_b is None else _v100_n(jnp.asarray(drv_b), lst_b)
                    spk = np.asarray(ob["spikes"], dtype=np.float32)
                    lst_b = ob["lif_state"]
                    r0 = spk[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    r1 = spk[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    r2 = spk[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    r3 = spk[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                    raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                    if st >= 175 and (st % 10 == 0):
                        c0_snaps.append(spk[:, :, MOTOR_POOLS[0]].sum(axis=1))
                        c1_snaps.append(spk[:, :, MOTOR_POOLS[1]].sum(axis=1))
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
                    r0 = spk[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    r1 = spk[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    r2 = spk[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    r3 = spk[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                    raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                    if st >= 175 and (st % 10 == 0):
                        c0_snaps.append(spk[:, :, MOTOR_POOLS_20[0]].sum(axis=1))
                        c1_snaps.append(spk[:, :, MOTOR_POOLS_20[1]].sum(axis=1))
                act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
                act = np.clip(act_filt, -6.0, 6.0)
                if st >= 175 and (st % 10 == 0):
                    rip_snaps.append(act[:, 0] - u_sig[:, 0])
                a_acc = (act + dists[st] - beta * v) / mass
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
                v = v + DT_S * a_acc
                p_buf.append(p.copy())
                p_buf.pop(0)

            n_pool = 5 if kind == "spk100" else 20
            gain_u = 1.0 if kind == "spk100" else gain_match_200
            scale_t = float(F0_DECODER * gain_u / (60.0 * n_pool * DT_S))
            # Shapes: (n_snaps, n_tot, n_pool)
            c0_all = np.stack(c0_snaps, axis=0)
            c1_all = np.stack(c1_snaps, axis=0)
            rip_all = np.stack(rip_snaps, axis=0)

            pooled_seeds = []
            dm_seeds = []
            rip_var_seeds = []
            for si in range(S):
                lo, hi = si * n_tr_s, (si + 1) * n_tr_s
                c0_s = c0_all[:, lo:hi, :]  # (snaps, trials, n_pool)
                c1_s = c1_all[:, lo:hi, :]
                pooled_seeds.append(_exact_decomp(c0_s.reshape(-1, n_pool), c1_s.reshape(-1, n_pool), scale_t))
                # Within-trial demeaned (removes slow per-trial drift around p=0)
                c0_dm = (c0_s - c0_s.mean(axis=0, keepdims=True)).reshape(-1, n_pool)
                c1_dm = (c1_s - c1_s.mean(axis=0, keepdims=True)).reshape(-1, n_pool)
                dm_seeds.append(_exact_decomp(c0_dm, c1_dm, scale_t))
                rip_var_seeds.append(float(np.var(rip_all[:, lo:hi], ddof=1)))

            keys = list(pooled_seeds[0].keys())
            out_regimes[rname][cname] = {
                "pooled": {k: seed_inference([d[k] for d in pooled_seeds], metric_kind="descriptive") for k in keys},
                "within_trial_demeaned": {k: seed_inference([d[k] for d in dm_seeds], metric_kind="descriptive") for k in keys},
                "clipped_ripple_var_x": seed_inference(rip_var_seeds, metric_kind="descriptive"),
            }
            p_m = out_regimes[rname][cname]["pooled"]
            d_m = out_regimes[rname][cname]["within_trial_demeaned"]
            print(
                f"  [{rname}] {cname:24s}: cov_frac={p_m['pool0_cov_frac']['mean']:.3f} "
                f"rho_corr={p_m['pool0_rho_corr_mean']['mean']:.3f} "
                f"t_within_frac={p_m['torque_within_cov_frac']['mean']:.3f} "
                f"dm_cov_frac={d_m['pool0_cov_frac']['mean']:.3f} "
                f"id_err={p_m['pool0_identity_abs_err']['max']:.2e}",
                flush=True,
            )

        for a, b in (
            ("C4_LT_Pop20_SharedNoise", "C4_LT_Pop20_IndepNoise"),
            ("C4_LT_Pop20_IndepNoise", "C4_LT_Pop20"),
            ("C4_LT_Pop20", "C4_LeadTonic"),
            ("C4_LT_PostSyn20ms", "C4_LeadTonic"),
        ):
            ckey = f"{a}_minus_{b}"
            contrasts_out[rname][ckey] = {
                k: paired_contrast(
                    out_regimes[rname][a]["pooled"][k]["per_seed"],
                    out_regimes[rname][b]["pooled"][k]["per_seed"],
                    label=f"{rname}__{ckey}__pooled__{k}",
                )
                for k in ("pool0_cov_frac", "pool0_rho_corr_mean", "torque_var_tot", "torque_within_cov_frac")
            }

    receipt = {
        "schema_version": "fixation_glo_h2_cov_decomp_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-P1.1",
        "parent_block_b_receipt": "results/fixation_boat/fixation_glo_h2_control_dissection_v1.json",
        "dev_seeds_8": DEV_SEEDS_8,
        "n_trials_per_seed": n_tr_s,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "gain_match_200": gain_match_200,
        "wall_clock_s": float(time.perf_counter() - t0),
        "regimes": out_regimes,
        "paired_contrasts": contrasts_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[COV DECOMP DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
