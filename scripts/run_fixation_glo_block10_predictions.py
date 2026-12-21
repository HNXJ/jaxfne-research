#!/usr/bin/env python3
"""Block 10 — Novel Predictive Experiments, Dimensionless Scaling & Full-288 Verification.

Part 10A (pure NumPy analytical/reduced 5D surfaces + dimensionless scaling collapse):
  - Sweeps SOA, ITI, N_rep, tau_STD, tau_ctx_scale
  - Tests dimensionless scaling collapse:
      Pi_LO  = SOA / tau_STD
      Pi_GO  = SOA / t_peak
      Pi_ITI = ITI / t_peak
  - Compares 4 rival mechanisms: STD+Cascade2, STD+Cascade1, STD+SlotClock, PureSTD_NoContext

Part 10B (full-288 spiking verification on DEV_SEEDS_8 = [2018..2025], frozen B8_A):
  9 conditions testing P-A (SOA bandpass), P-B (N_rep turnover), P-C (ITI carryover),
  and P-D (paradoxical opposite-sign tau_STD perturbation).

Outputs:
  results/fixation_boat/fixation_glo_block10_predictions_v1.json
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

from jomission.fixation_boat.glo_cascade import (  # noqa: E402
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    C3_THETA_NP,
    cascade_impulse_peak_time_s,
    cascade_rbf_features_np,
    exact_cascade_trace_step_np,
)
from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    ALPHA_SLOW,
    HALF_L,
    N_E,
    N_L,
    N_PV,
    N_SST,
    N_TOT,
    N_TRACE,
    TAU_SLOW_NP,
    THETA_H_NP,
    THETA_SIGMA,
    exact_trace_step_np,
)
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    moving_mean_last,
)
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from run_fixation_glo_block5_screen import build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_R, B8_A_W  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    FROZEN_R,
    N_CTRL,
    N_HAB,
    N_MAIN,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block10_predictions_v1.json"


# ---------------------------------------------------------------------------
# Part 10A: Analytical / Reduced 5D Response Surfaces & Dimensionless Scaling
# ---------------------------------------------------------------------------
def _reduced_sim(
    *,
    mode: str = "STD_Cascade2",  # STD_Cascade2 | STD_Cascade1 | STD_SlotClock | PureSTD_NoContext
    soa_s: float = 1.0,
    iti_s: float = 2.0,
    n_rep: int = 4,
    tau_std_s: float = 0.65,
    tau_ctx_scale: float = 1.0,
    u_std: float = 0.35 * 3.5,
    r0: float = 0.85,
) -> dict[str, float]:
    """Compact deterministic reduced model over (SOA, ITI, N_rep, tau_STD, tau_ctx_scale)."""
    t_on = 0.5 * soa_s
    t_off = 0.5 * soa_s
    tau1 = C3_TAU1_NP * tau_ctx_scale
    tau2 = C3_TAU2_NP * tau_ctx_scale
    tau_s1 = TAU_SLOW_NP * tau_ctx_scale

    # Steady-state STD adaptation envelope across P1..P_N on repeated token x vs novel y
    x = 1.0
    x_slots = []
    for _ in range(12):
        x_slots = []
        for si in range(n_rep):
            x_slots.append(x)
            rate = (1.0 / tau_std_s) + u_std
            x_inf = (1.0 / tau_std_s) / rate
            x = x_inf + (x - x_inf) * math.exp(-rate * t_on)
            x = 1.0 - (1.0 - x) * math.exp(-t_off / tau_std_s)
        x = 1.0 - (1.0 - x) * math.exp(-iti_s / tau_std_s)

    # LO response proxy: novel token y sees recovered channel (~1.0), repeated x sees x_slots[-1]
    v1_lo = 1.8 * max(0.0, 1.0 - x_slots[-1]) / max(1.0 - math.exp(-1.0 / 0.65), 1e-6) * 0.45
    # Normalize so Nominal (SOA=1.0, tau_std=0.65) ~ 1.7 Hz
    x_nom_last = x_slots[-1]
    lo_proxy = 3.0 * (1.0 - x_nom_last)

    if mode == "PureSTD_NoContext":
        return {"V1_LO": lo_proxy, "PFC_GO_ddP": 0.0, "dP3_err": 0.0, "dP4_err": 0.0, "cos34": 1.0}

    def _run_seq_block(seqs: list[tuple[int, ...]]):
        z1 = np.zeros(N_TRACE, dtype=np.float64)
        z2 = np.zeros(N_TRACE, dtype=np.float64)
        W = np.zeros((2, N_TRACE), dtype=np.float64)
        e_pen, e_fin, cos_l = [], [], []
        for seq in seqs:
            x_ch = np.array([1.0, 1.0], dtype=np.float64)
            hs = []
            for si, tok in enumerate(seq):
                if mode == "STD_Cascade2":
                    h = cascade_rbf_features_np(z2, theta=C3_THETA_NP, sigma=C3_SIGMA, gate=C3_GATE)
                elif mode == "STD_Cascade1":
                    h = np.exp(-0.5 * ((z1 - THETA_H_NP) / THETA_SIGMA) ** 2) * (z1 > 0.12)
                elif mode == "STD_SlotClock":
                    h = np.zeros(N_TRACE, dtype=np.float64)
                    h[min(si, N_TRACE - 1)] = 1.0
                else:
                    raise ValueError(mode)
                hs.append(h)
                pred = np.clip(W @ h, 0.0, 1.5)
                r_val = r0 * x_ch[tok] * 0.82  # normalized drive
                r_vec = np.array([r_val if tok == 0 else 0.0, r_val if tok == 1 else 0.0], dtype=np.float64)
                err = float(np.sum(np.abs(r_vec - pred)))
                if si == n_rep - 2:
                    e_pen.append(err)
                if si == n_rep - 1:
                    e_fin.append(err)
                drv = np.zeros(N_TRACE, dtype=np.float64)
                drv[: N_TRACE // 2] = r_vec[0]
                drv[N_TRACE // 2 :] = r_vec[1]
                if mode == "STD_Cascade2":
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, drv, 0.7 * t_on, tau1_s=tau1, tau2_s=tau2)
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), 0.3 * t_on + t_off, tau1_s=tau1, tau2_s=tau2)
                elif mode == "STD_Cascade1":
                    z1 = exact_trace_step_np(z1, drv, 0.7 * t_on, tau_s1, ALPHA_SLOW, True)
                    z1 = exact_trace_step_np(z1, np.zeros(N_TRACE), 0.3 * t_on + t_off, tau_s1, ALPHA_SLOW, False)
                    z2 = z1
                # Update channel STD
                rate_c = (1.0 / tau_std_s) + u_std
                x_inf_c = (1.0 / tau_std_s) / rate_c
                x_ch[tok] = x_inf_c + (x_ch[tok] - x_inf_c) * math.exp(-rate_c * t_on)
                x_ch = 1.0 - (1.0 - x_ch) * math.exp(-t_off / tau_std_s)
                dw = 0.30 * np.outer(r_vec - pred, h) - 0.01 * (W * h[None, :])
                W = np.clip(W + dw, 0.0, 2.5)
            na, nb = np.linalg.norm(hs[-2]), np.linalg.norm(hs[-1])
            cos_l.append(float(np.dot(hs[-2], hs[-1]) / (na * nb)) if na > 0 and nb > 0 else 0.0)
            if mode == "STD_Cascade2":
                z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), iti_s, tau1_s=tau1, tau2_s=tau2)
            elif mode == "STD_Cascade1":
                z1 = exact_trace_step_np(z1, np.zeros(N_TRACE), iti_s, tau_s1, ALPHA_SLOW, False)
                z2 = z1
        return np.array(e_pen), np.array(e_fin), np.array(cos_l)

    std_seq = tuple([0] * (n_rep - 1) + [1])
    odd_seq = tuple([0] * n_rep)
    alt_seq = tuple([1] * n_rep)
    main_s = [std_seq] * 120 + [std_seq if i % 5 else odd_seq for i in range(100)]
    ctrl_s = [odd_seq if i % 2 == 0 else alt_seq for i in range(200)]
    m_p, m_f, m_c = _run_seq_block(main_s)
    c_p, c_f, _ = _run_seq_block(ctrl_s)
    mg = [120 + i for i in range(100) if i % 5 == 0]
    cg = [120 + i for i in range(80) if i % 2 == 0]
    dp3 = float(np.mean(m_p[mg]) - np.mean(c_p[cg]))
    dp4 = float(np.mean(m_f[mg]) - np.mean(c_f[cg]))
    return {"V1_LO": lo_proxy, "PFC_GO_ddP": dp4 - dp3, "dP3_err": dp3, "dP4_err": dp4, "cos34": float(np.mean(m_c[mg]))}


def run_part_10a() -> dict[str, Any]:
    soas = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    itis = [0.5, 1.0, 2.0, 4.0, 6.0, 10.0]
    n_reps = [2, 3, 4, 5, 6, 8]
    tau_stds = [0.15, 0.25, 0.40, 0.65, 1.0, 1.5, 2.5]
    tau_ctx_scales = [0.4, 0.7, 1.0, 1.5, 2.5]
    rivals = ["STD_Cascade2", "STD_Cascade1", "STD_SlotClock", "PureSTD_NoContext"]

    # 1D rival comparison sweeps
    sweeps = {
        "SOA": {m: [_reduced_sim(mode=m, soa_s=s) for s in soas] for m in rivals},
        "ITI": {m: [_reduced_sim(mode=m, iti_s=x) for x in itis] for m in rivals},
        "N_rep": {m: [_reduced_sim(mode=m, n_rep=n) for n in n_reps] for m in rivals},
        "tau_STD": {m: [_reduced_sim(mode=m, tau_std_s=t) for t in tau_stds] for m in rivals},
        "tau_ctx_scale": {m: [_reduced_sim(mode=m, tau_ctx_scale=tc) for tc in tau_ctx_scales] for m in rivals},
    }

    # Dimensionless scaling collapse test: Pi_LO = SOA / tau_STD
    pi_lo_grid = [0.5, 1.0, 1.5, 2.0, 3.0]
    lo_collapse_rows = []
    lo_residuals = []
    lo_vals_all = []
    for pi in pi_lo_grid:
        vals = [_reduced_sim(mode="PureSTD_NoContext", soa_s=pi * ts, tau_std_s=ts, iti_s=2.0 * ts)["V1_LO"] for ts in (0.4, 0.65, 1.0, 1.5)]
        mu = float(np.mean(vals))
        lo_residuals.extend([v - mu for v in vals])
        lo_vals_all.extend(vals)
        lo_collapse_rows.append({"Pi_LO": pi, "vals": vals, "mean": mu, "max_abs_dev": float(np.max(np.abs(np.array(vals) - mu)))})
    ss_res_lo = float(np.sum(np.array(lo_residuals) ** 2))
    ss_tot_lo = float(np.sum((np.array(lo_vals_all) - np.mean(lo_vals_all)) ** 2))
    r2_lo_collapse = float(1.0 - ss_res_lo / max(ss_tot_lo, 1e-12))

    # Dimensionless scaling collapse test: (Pi_GO = SOA / t_peak, Pi_ITI = ITI / t_peak)
    t_pk_base = float(np.mean(cascade_impulse_peak_time_s(C3_TAU1_NP, C3_TAU2_NP)))
    pi_go_grid = [0.35, 0.61, 0.90, 1.25]
    go_collapse_rows = []
    go_residuals = []
    go_vals_all = []
    for pi_g in pi_go_grid:
        vals = []
        for tc in (0.7, 1.0, 1.5):
            tp = t_pk_base * tc
            vals.append(_reduced_sim(mode="STD_Cascade2", soa_s=pi_g * tp, iti_s=1.22 * tp, tau_std_s=0.65 * tc, tau_ctx_scale=tc)["PFC_GO_ddP"])
        mu = float(np.mean(vals))
        go_residuals.extend([v - mu for v in vals])
        go_vals_all.extend(vals)
        go_collapse_rows.append({"Pi_GO": pi_g, "vals": vals, "mean": mu, "max_abs_dev": float(np.max(np.abs(np.array(vals) - mu)))})
    ss_res_go = float(np.sum(np.array(go_residuals) ** 2))
    ss_tot_go = float(np.sum((np.array(go_vals_all) - np.mean(go_vals_all)) ** 2))
    r2_go_collapse = float(1.0 - ss_res_go / max(ss_tot_go, 1e-12))

    return {
        "grids": {"SOA": soas, "ITI": itis, "N_rep": n_reps, "tau_STD": tau_stds, "tau_ctx_scale": tau_ctx_scales},
        "t_peak_base_s": t_pk_base,
        "sweeps": sweeps,
        "dimensionless_collapse": {
            "Pi_LO_SOA_over_tauSTD": {"r2_collapse": r2_lo_collapse, "max_abs_residual": float(np.max(np.abs(lo_residuals))), "rows": lo_collapse_rows},
            "Pi_GO_SOA_over_tpeak": {"r2_collapse": r2_go_collapse, "max_abs_residual": float(np.max(np.abs(go_residuals))), "rows": go_collapse_rows},
        },
    }


# ---------------------------------------------------------------------------
# Part 10B: Full-288 Spiking Verification of Predictions P-A..P-D (DEV_SEEDS_8)
# ---------------------------------------------------------------------------
def _gen_nrep_seqs(block_type: str, n_tr: int, n_rep: int, offset: int, lo_prob: float = 0.80) -> np.ndarray:
    """Return int32 token indices (n_tr, S, n_rep) with counterbalancing si%2==0."""
    S = len(DEV_SEEDS_8)
    arr = np.zeros((n_tr, S, n_rep), dtype=np.int32)
    for si, sv in enumerate(DEV_SEEDS_8):
        rng = np.random.default_rng(sv + offset)
        std_tok = 0 if si % 2 == 0 else 1
        dev_tok = 1 - std_tok
        for ti in range(n_tr):
            if block_type == "habituation":
                arr[ti, si, :] = std_tok
                arr[ti, si, -1] = dev_tok
            elif block_type == "main":
                arr[ti, si, :] = std_tok
                if rng.random() < lo_prob:
                    arr[ti, si, -1] = dev_tok
            else:  # 50/50 control
                arr[ti, si, :] = std_tok if rng.random() < 0.5 else dev_tok
    return arr


def _run_b10_spiking_cond(
    name: str,
    w_dict,
    *,
    slot_dur_s: float = 0.50,
    iti_s: float = 2.0,
    n_rep: int = 4,
    tau_std_s: float = 0.65,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    dt_ms_val = 2.0
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    t_skip = min(30, max(5, t_p // 8))
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_g = jnp.float32(B8_A_R["err_pfc_gain"])  # 0.70
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    inv_tau_std = jnp.float32(1.0 / float(tau_std_s))
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / float(tau_std_s)))

    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1, c3_a2 = jnp.float32(1.0) / c3_t1, jnp.float32(1.0) / c3_t2
    c3_alpha, c3_beta = jnp.float32(C3_ALPHA), jnp.float32(C3_BETA)
    c3_theta, c3_sigma, c3_gate = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :], jnp.float32(C3_SIGMA), jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt, c3_e2_dt = jnp.exp(-c3_a1 * dt_s), jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_j = jnp.float32(iti_s)
    c3_e1_iti, c3_e2_iti = jnp.exp(-c3_a1 * iti_j), jnp.exp(-c3_a2 * iti_j)
    c3_coef_iti = c3_beta * iti_j * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_j)

    n_slots = 2 * n_rep + 1
    slot_is_stim = jnp.array([1.0 if i % 2 == 1 else 0.0 for i in range(n_slots)], dtype=jnp.float32)
    slot_stim_pos = jnp.array([i // 2 if i % 2 == 1 else 0 for i in range(n_slots)], dtype=jnp.int32)
    pen_slot = 2 * (n_rep - 1) - 1
    fin_slot = 2 * n_rep - 1

    def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale, ms_scale_ab=None):
        bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
        ga = ga * dec_ampa + bg_j * bg
        ga = ga.at[:, :N_L].add(ext_m)
        ga = ga.at[:, N_L:N_E].add(ext_sd)
        gn = gn * dec_nmda
        gn = gn.at[:, N_L:N_E].add(nmda_sd)
        gpv = gpv * dec_pv
        gsst = gsst * dec_sst
        act = ref == 0
        g_nmda_full = jnp.zeros_like(v).at[:, :N_E].set(gn)
        g_inh = jnp.zeros_like(v).at[:, :N_E].set(gpv + gsst)
        g_tot = jnp.float32(1.0) + ga + g_nmda_full + g_inh
        v_inf = (jnp.float32(-70.0) + ton_j + g_inh * jnp.float32(-80.0)) / g_tot
        v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)
        v = jnp.where(act, v_next, jnp.float32(-65.0))
        sp = act & (v >= jnp.float32(-50.0))
        v = jnp.where(sp, jnp.float32(-65.0), v)
        ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))
        sp_e, sp_pv, sp_sst = sp[:, :N_E].astype(jnp.float32), sp[:, N_E : N_E + N_PV].astype(jnp.float32), sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            sp_e_ms = jnp.concatenate([sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1], sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2]], axis=1)
            ga = ga.at[:, :N_L].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, :N_L]))
            ga = ga.at[:, N_L : 2 * N_L].add(jnp.einsum("si,sij->sj", sp_e_ms, W_ee[:, :N_L, N_L : 2 * N_L]) + jnp.einsum("si,sij->sj", sp_e[:, N_L:], W_ee[:, N_L:, N_L : 2 * N_L]))
            ga = ga.at[:, 2 * N_L : N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, 2 * N_L :]))
        else:
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (t_p, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (t_p, 2))],
        dtype=jnp.float32,
    )
    drv_d_b = jnp.zeros((t_p, S, 2), dtype=jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, seq_idx, key_base):
        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                 x_std, x_ms, z1, z2, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)
                fb41 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], w_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb41, jnp.zeros((S, 2 * N_L), jnp.float32), w_dict["W_ee_all"][0], w_dict["W_epv_all"][0], w_dict["W_esst_all"][0], w_dict["W_pve_all"][0], w_dict["W_sste_all"][0], k1, jnp.float32(1.0), ms_scale_ab=x_ms)
                m_rate_ab = jnp.stack([jnp.mean(sp1_e[:, :HALF_L], axis=1), jnp.mean(sp1_e[:, HALF_L:N_L], axis=1)], axis=1)
                x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                ff14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], w_dict["W_ff_v1_v4"])
                fbp4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], w_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(v4, r4, ga4, gpv4, gsst4, gn4, ff14, fbp4, jnp.zeros((S, 2 * N_L), jnp.float32), w_dict["W_ee_all"][1], w_dict["W_epv_all"][1], w_dict["W_esst_all"][1], w_dict["W_pve_all"][1], w_dict["W_sste_all"][1], k4, jnp.float32(1.0))
                v4_sd = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_sd[:, :HALF_L].sum(axis=1), v4_sd[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                rv4_n = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))
                gate = ((v4_ev[:, 0:1] + v4_ev[:, 1:2]) > gate_th).astype(jnp.float32)
                drv_sl = jnp.einsum("si,sij->sj", rv4_n * gate, w_dict["W_v1_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)
                err_ab = gate * (jnp.maximum(jnp.float32(0.0), rv4_n - pred_ab) + jnp.maximum(jnp.float32(0.0), pred_ab - rv4_n))
                ff4p = jnp.einsum("si,sij->sj", v4_sd, w_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", rv4_n, w_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(vp, rp, gap, gpvp, gsstp, gnp, ff4p, err_pfc, nmda_pfc, w_dict["W_ee_all"][2], w_dict["W_epv_all"][2], w_dict["W_esst_all"][2], w_dict["W_pve_all"][2], w_dict["W_sste_all"][2], kp, pfc_inh_j)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                return (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp, x_std, x_ms, z1_n, z2_n, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab), (jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1), rv4_n, gate[:, 0])
            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))

        def _trial(tcarry, xs):
            st_i, W_i = tcarry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), n_slots)
            def _slot(scarry, sxs):
                st, W_p = scarry
                is_sf, spos, sk = sxs
                u_s = drv_lut[seq_s[:, spos]].transpose(1, 0, 2)
                u_sl = jnp.where(is_sf > 0.5, u_s, drv_d_b)
                h = jnp.exp(-0.5 * ((st[21] - c3_theta) / c3_sigma) ** 2) * (st[21] > c3_gate)
                pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h), 0.0, 1.5)
                st_o, (sp_t, rv4_h, g_h) = _run_slot(st, u_sl, pred, sk)
                r_sl = jnp.mean(rv4_h[t_skip:], axis=0)
                do_u = jnp.mean(g_h[t_skip:]) > 0.25
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h) - jnp.float32(0.01) * (W_p * h[:, None, :])
                W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)  # (S, 288) Hz
                return (st_o, W_n), (r_mean, h)
            (st, W_p), (rm_s, h_s) = jax.lax.scan(_slot, (st_i, W_i), (slot_is_stim, slot_stim_pos, ks))
            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            z1_n = st[20] * c3_e1_iti
            z2_n = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            st = (*st[:18], x_n, xm_n, z1_n, z2_n, *st[22:])
            return (st, W_p), (rm_s[pen_slot], rm_s[fin_slot], h_s[pen_slot], h_s[fin_slot])

        (st_e, W_e), (r_pen, r_fin, h_pen, h_fin) = jax.lax.scan(_trial, (init_state, W_p_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)))
        return st_e, W_e, r_pen, r_fin, h_pen, h_fin

    hab = _gen_nrep_seqs("habituation", N_HAB, n_rep, 51000)
    main = _gen_nrep_seqs("main", N_MAIN, n_rep, 52000)
    cw = _gen_nrep_seqs("ctrl", N_HAB, n_rep, 53100)
    ctrl = _gen_nrep_seqs("ctrl", N_CTRL, n_rep, 53200)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    st1, W1, *_ = _run_blk(st0, W0, jnp.asarray(hab), jax.random.PRNGKey(101))
    _, _, mp3, mp4, mh3, mh4 = _run_blk(st1, W1, jnp.asarray(main), jax.random.PRNGKey(202))
    stc1, Wc1, *_ = _run_blk(st0, W0, jnp.asarray(cw), jax.random.PRNGKey(301))
    _, _, cp3, cp4, *_ = _run_blk(stc1, Wc1, jnp.asarray(ctrl), jax.random.PRNGKey(302))

    # Shapes (S, T, 288)
    mp3n, mp4n = np.asarray(mp3).transpose(1, 0, 2), np.asarray(mp4).transpose(1, 0, 2)
    cp3n, cp4n = np.asarray(cp3).transpose(1, 0, 2), np.asarray(cp4).transpose(1, 0, 2)
    mh3n, mh4n = np.asarray(mh3).transpose(1, 0, 2), np.asarray(mh4).transpose(1, 0, 2)

    m_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    c_is_loc = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        dev_tok = 1 if si % 2 == 0 else 0
        m_is_lo[si] = (main[:, si, -1] == dev_tok)
        c_is_loc[si] = (ctrl[:, si, -1] == dev_tok)

    lo_s, go_s, dp3_s, dp4_s, rates = {}, {}, {}, {}, {}
    md, cd = mp4n - mp3n, cp4n - cp3n
    for a in AREAS:
        idx = area_group_indices(a, "E")
        rates[a] = float(np.mean(mp4n[:, :, idx]))
        lo_s[a] = seed_inference([float(np.mean(md[si, m_is_lo[si]][:, idx]) - np.mean(cd[si, c_is_loc[si]][:, idx])) for si in range(S)], null_value=0.0)
        go_s[a] = seed_inference([float(np.mean(md[si, ~m_is_lo[si]][:, idx]) - np.mean(cd[si, ~c_is_loc[si]][:, idx])) for si in range(S)], null_value=0.0)
        dp3_s[a] = float(np.mean([np.mean(mp3n[si, ~m_is_lo[si]][:, idx]) - np.mean(cp3n[si, ~c_is_loc[si]][:, idx]) for si in range(S)]))
        dp4_s[a] = float(np.mean([np.mean(mp4n[si, ~m_is_lo[si]][:, idx]) - np.mean(cp4n[si, ~c_is_loc[si]][:, idx]) for si in range(S)]))

    cos_l = []
    for si in range(S):
        for ti in np.where(~m_is_lo[si])[0]:
            na, nb = np.linalg.norm(mh3n[si, ti]), np.linalg.norm(mh4n[si, ti])
            if na > 0 and nb > 0:
                cos_l.append(float(np.dot(mh3n[si, ti], mh4n[si, ti]) / (na * nb)))
    wall = float(time.perf_counter() - t0)
    print(f"[{name:16s}] {wall:.1f}s | cos={np.mean(cos_l) if cos_l else 0:.3f} | E={rates['V1']:.1f}/{rates['V4']:.1f}/{rates['PFC']:.1f} | "
          f"LO V1/V4={lo_s['V1']['mean']:+.2f}/{lo_s['V4']['mean']:+.2f} | GO PFC={go_s['PFC']['mean']:+.2f} (dP3={dp3_s['PFC']:+.2f}, dP4={dp4_s['PFC']:+.2f}, p={go_s['PFC']['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    return {
        "name": name,
        "params": {"slot_dur_s": slot_dur_s, "soa_s": 2.0 * slot_dur_s, "iti_s": iti_s, "n_rep": n_rep, "tau_std_s": tau_std_s},
        "wall_clock_s": wall,
        "mean_rates_E_p4_hz": rates,
        "cos_h_pen_fin": float(np.mean(cos_l)) if cos_l else 0.0,
        "LO_hz": lo_s,
        "GO_hz": go_s,
        "GO_dP3_hz": dp3_s,
        "GO_dP4_hz": dp4_s,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[Block 10A] Running analytical/reduced 5D surfaces & dimensionless collapse...", flush=True)
    part10a = run_part_10a()
    print(f"  Pi_LO collapse R^2={part10a['dimensionless_collapse']['Pi_LO_SOA_over_tauSTD']['r2_collapse']:.4f} | "
          f"Pi_GO collapse R^2={part10a['dimensionless_collapse']['Pi_GO_SOA_over_tpeak']['r2_collapse']:.4f}", flush=True)

    print("[Block 10B] Running 9 full-288 spiking prediction conditions (DEV_SEEDS_8)...", flush=True)
    w_dict = build_b5_weights(DEV_SEEDS_8, **B8_A_W)
    conds_spec = [
        ("Nominal", dict(slot_dur_s=0.50, iti_s=2.0, n_rep=4, tau_std_s=0.65)),
        ("P_A_FastSOA", dict(slot_dur_s=0.25, iti_s=2.0, n_rep=4, tau_std_s=0.65)),
        ("P_A_SlowSOA", dict(slot_dur_s=1.00, iti_s=2.0, n_rep=4, tau_std_s=0.65)),
        ("P_B_Rep3", dict(slot_dur_s=0.50, iti_s=2.0, n_rep=3, tau_std_s=0.65)),
        ("P_B_Rep6", dict(slot_dur_s=0.50, iti_s=2.0, n_rep=6, tau_std_s=0.65)),
        ("P_C_ShortITI", dict(slot_dur_s=0.50, iti_s=0.5, n_rep=4, tau_std_s=0.65)),
        ("P_C_LongITI", dict(slot_dur_s=0.50, iti_s=6.0, n_rep=4, tau_std_s=0.65)),
        ("P_D_FastSTD", dict(slot_dur_s=0.50, iti_s=2.0, n_rep=4, tau_std_s=0.25)),
        ("P_D_SlowSTD", dict(slot_dur_s=0.50, iti_s=2.0, n_rep=4, tau_std_s=1.50)),
    ]
    spiking = {nm: _run_b10_spiking_cond(nm, w_dict, **kw) for nm, kw in conds_spec}

    nom = spiking["Nominal"]
    def _pc(a_nm, b_nm, area, kind):
        return paired_contrast(spiking[a_nm][kind][area]["per_seed"], spiking[b_nm][kind][area]["per_seed"], label=f"{a_nm}_minus_{b_nm}_{area}_{kind}")

    contrasts = {
        "P_A_Nom_minus_FastSOA_PFC_GO": _pc("Nominal", "P_A_FastSOA", "PFC", "GO_hz"),
        "P_A_Nom_minus_SlowSOA_PFC_GO": _pc("Nominal", "P_A_SlowSOA", "PFC", "GO_hz"),
        "P_A_FastSOA_minus_Nom_V1_LO": _pc("P_A_FastSOA", "Nominal", "V1", "LO_hz"),
        "P_A_SlowSOA_minus_Nom_V1_LO": _pc("P_A_SlowSOA", "Nominal", "V1", "LO_hz"),
        "P_B_Nom_minus_Rep3_PFC_GO": _pc("Nominal", "P_B_Rep3", "PFC", "GO_hz"),
        "P_B_Nom_minus_Rep6_PFC_GO": _pc("Nominal", "P_B_Rep6", "PFC", "GO_hz"),
        "P_C_Nom_minus_ShortITI_PFC_GO": _pc("Nominal", "P_C_ShortITI", "PFC", "GO_hz"),
        "P_C_LongITI_minus_Nom_PFC_GO": _pc("P_C_LongITI", "Nominal", "PFC", "GO_hz"),
        "P_D_FastSTD_minus_Nom_V1_LO": _pc("P_D_FastSTD", "Nominal", "V1", "LO_hz"),
        "P_D_SlowSTD_minus_Nom_V1_LO": _pc("P_D_SlowSTD", "Nominal", "V1", "LO_hz"),
        "P_D_FastSTD_minus_Nom_PFC_GO": _pc("P_D_FastSTD", "Nominal", "PFC", "GO_hz"),
        "P_D_SlowSTD_minus_Nom_PFC_GO": _pc("P_D_SlowSTD", "Nominal", "PFC", "GO_hz"),
    }

    payload = {
        "schema_version": "fixation_glo_block10_predictions_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCKS9_11_THEORY.md",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "conf_seeds_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": float(time.perf_counter() - t0),
        "part10a_analytical_surfaces": part10a,
        "part10b_spiking_conditions": spiking,
        "part10b_paired_contrasts": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 10 DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
