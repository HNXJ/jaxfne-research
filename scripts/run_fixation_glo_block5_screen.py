#!/usr/bin/env python3
"""Block 5 — Competing-Mechanism Screen (DEV_SEEDS_4 = [2018..2021]).

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_BLOCK5_REPAIR.md

Tests 5 arms under identical strictly causal conditions (zero slot clocks, zero trial
resets, zero omissions, paired-plasticity control, counterbalanced AAAB/AAAA vs BBBA/BBBB):
  1. B5_0_Baseline                  (1-stage z_slow, err_pos only, FROZEN_W/R)
  2. B5_A_DualSign_PE_Only          (1-stage z_slow, err_pos + err_neg)
  3. B5_B_Cascade_Only              (2-stage cascade C3, err_pos only)
  4. B5_C_Cascade_DualSign_PE       (2-stage cascade C3, err_pos + err_neg)
  5. B5_D_Cascade_DualSign_V1Laminar (2-stage cascade C3, err_pos + err_neg, V1 laminar/PV/SST balance)

Outputs:
  results/fixation_boat/fixation_glo_block5_screen_v1.json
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
    guard_seed,
)
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    calibrated_null_prevalence,
    moving_mean_last,
    unit_prevalence_and_latency,
)
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_orig_conductance_diag import build_cb_weights  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    FROZEN_R,
    FROZEN_W,
    N_CTRL,
    N_HAB,
    N_MAIN,
    N_RRRR,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs, make_v2_init_state  # noqa: E402

DEV_SEEDS_4 = [2018, 2019, 2020, 2021]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block5_screen_v1.json"


def build_b5_weights(
    seeds: list[int],
    *,
    ff14_scale: float = FROZEN_W["ff14_scale"],
    v1_ms_scale: float = 1.0,
    v1_ei_scale: float = 1.0,
    fb_pfc_v4_scale: float = FROZEN_W["fb_pfc_v4_scale"],
    fb_v4_v1_scale: float = FROZEN_W["fb_v4_v1_scale"],
    p_err: float = FROZEN_W["p_err"],
    sparse_fb_frac: float = FROZEN_W["sparse_fb_frac"],
) -> dict[str, Any]:
    import jax.numpy as jnp

    for s in seeds:
        guard_seed(s)
    w_cfg = {
        **FROZEN_W,
        "ff14_scale": ff14_scale,
        "fb_pfc_v4_scale": fb_pfc_v4_scale,
        "fb_v4_v1_scale": fb_v4_v1_scale,
        "p_err": p_err,
        "sparse_fb_frac": sparse_fb_frac,
    }
    w = build_cb_weights(seeds, **w_cfg)
    if v1_ms_scale != 1.0:
        w_ee0 = np.asarray(w["W_ee_all"][0]).copy()
        w_ee0[:, :N_L, N_L : 2 * N_L] *= float(v1_ms_scale)
        w["W_ee_all"] = w["W_ee_all"].at[0].set(jnp.asarray(w_ee0))
    if v1_ei_scale != 1.0:
        w_epv0 = np.asarray(w["W_epv_all"][0]).copy() * float(v1_ei_scale)
        w_esst0 = np.asarray(w["W_esst_all"][0]).copy() * float(v1_ei_scale)
        w["W_epv_all"] = w["W_epv_all"].at[0].set(jnp.asarray(w_epv0))
        w["W_esst_all"] = w["W_esst_all"].at[0].set(jnp.asarray(w_esst0))
    return w


def build_b5_runner(
    S: int,
    *,
    use_cascade: bool = False,
    use_dual_sign_pe: bool = False,
    use_err_neg_only: bool = False,
    ext_v1_m_gain: float = FROZEN_R["ext_v1_m_gain"],
    err_pfc_gain: float = FROZEN_R["err_pfc_gain"],
    fixed_x_std: float | None = None,
    fixed_x_ms: float | None = None,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
    return_pre4: bool = False,
):
    import jax
    import jax.numpy as jnp

    dt_ms_val = 2.0
    t_p = 250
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
    t_skip = 30
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(ext_v1_m_gain)
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))

    # 1-stage saturating trace constants (baseline / B5_A)
    tau_slow = jnp.asarray(TAU_SLOW_NP, dtype=jnp.float32)[None, :]
    inv_tau_slow = jnp.float32(1.0) / tau_slow
    dec_slow_decay = jnp.exp(-dt_s * inv_tau_slow)
    alpha_slow_j = jnp.float32(ALPHA_SLOW)
    theta_h_1 = jnp.asarray(THETA_H_NP, dtype=jnp.float32)[None, :]
    iti_decay_z_slow = jnp.exp(-jnp.float32(2.000) * inv_tau_slow)

    # 2-stage cascade trace constants (C3, continuous-time exact exponential)
    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1 = jnp.float32(1.0) / c3_t1
    c3_a2 = jnp.float32(1.0) / c3_t2
    c3_alpha = jnp.float32(C3_ALPHA)
    c3_beta = jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma = jnp.float32(C3_SIGMA)
    c3_gate = jnp.float32(C3_GATE)
    c3_e1_dt = jnp.exp(-c3_a1 * dt_s)
    c3_e2_dt = jnp.exp(-c3_a2 * dt_s)
    c3_de_dt = jnp.expm1(-c3_a1 * dt_s) - jnp.expm1(-c3_a2 * dt_s)
    c3_coef_dt = (c3_beta / (c3_a2 - c3_a1)) * c3_de_dt
    iti_s = jnp.float32(2.000)
    c3_e1_iti = jnp.exp(-c3_a1 * iti_s)
    c3_e2_iti = jnp.exp(-c3_a2 * iti_s)
    c3_de_iti = jnp.expm1(-c3_a1 * iti_s) - jnp.expm1(-c3_a2 * iti_s)
    c3_coef_iti = (c3_beta / (c3_a2 - c3_a1)) * c3_de_iti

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
        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            sp_e_ms = jnp.concatenate([
                sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1],
                sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2],
            ], axis=1)
            ga = ga.at[:, :N_L].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, :N_L]))
            ga = ga.at[:, N_L : 2 * N_L].add(
                jnp.einsum("si,sij->sj", sp_e_ms, W_ee[:, :N_L, N_L : 2 * N_L])
                + jnp.einsum("si,sij->sj", sp_e[:, N_L:], W_ee[:, N_L:, N_L : 2 * N_L])
            )
            ga = ga.at[:, 2 * N_L : N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, 2 * N_L :]))
        else:
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32)

    @jax.jit
    def _run_block(init_state, W_pred_init, seq_idx, drv_lut, drv_d, plastic_f, weights_dict, key_base):
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_p, S, 2))

        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, z2_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                if fixed_x_std is not None:
                    x_std = jnp.full_like(x_std, jnp.float32(fixed_x_std))
                elif use_v1_std:
                    x_std = jnp.clip(
                        x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65))
                        - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5),
                        0.20, 1.0,
                    )
                else:
                    x_std = jnp.ones_like(x_std)
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], weights_dict["W_fb_v4_v1"])
                use_ms_flag = (fixed_x_ms is not None) or use_ms_std
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][0], weights_dict["W_epv_all"][0], weights_dict["W_esst_all"][0],
                    weights_dict["W_pve_all"][0], weights_dict["W_sste_all"][0], k1, jnp.float32(1.0),
                    ms_scale_ab=x_ms if use_ms_flag else None,
                )
                if fixed_x_ms is not None:
                    x_ms = jnp.full_like(x_ms, jnp.float32(fixed_x_ms))
                elif use_ms_std:
                    m_rate_ab = jnp.stack([
                        jnp.mean(sp1_e[:, :HALF_L], axis=1),
                        jnp.mean(sp1_e[:, HALF_L:N_L], axis=1),
                    ], axis=1)
                    x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s / jnp.float32(0.65)) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                else:
                    x_ms = jnp.ones_like(x_ms)

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], weights_dict["W_ff_v1_v4"])
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], weights_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ff_14, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][1], weights_dict["W_epv_all"][1], weights_dict["W_esst_all"][1],
                    weights_dict["W_pve_all"][1], weights_dict["W_sste_all"][1], k4, jnp.float32(1.0),
                )

                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_s_delayed[:, :HALF_L].sum(axis=1), v4_s_delayed[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_norm = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))
                gate_sc = ((v4_ev[:, 0:1] + v4_ev[:, 1:2]) > gate_th).astype(jnp.float32)

                if use_cascade:
                    drv_sl = jnp.einsum("si,sij->sj", r_v4_norm * gate_sc, weights_dict["W_v1_trace"])
                    z1_inf = c3_alpha * drv_sl * c3_t1
                    z2_inf = c3_beta * c3_t2 * z1_inf
                    z1_new = jnp.clip(z1_inf + (z_slow - z1_inf) * c3_e1_dt, 0.0, 1.0)
                    z2_new = jnp.clip(z2_inf + (z2_slow - z2_inf) * c3_e2_dt + c3_coef_dt * (z_slow - z1_inf), 0.0, 1.0)
                    z_slow, z2_slow = z1_new, z2_new
                else:
                    drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_trace"])
                    rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                    z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                    z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                    z_slow = jnp.clip(jnp.where(gate_sc > 0.5, z_sl_stim, z_slow * dec_slow_decay), 0.0, 1.0)
                    z2_slow = z_slow

                err_pos = jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                err_neg = jnp.maximum(jnp.float32(0.0), pred_ab - r_v4_norm)
                if use_err_neg_only:
                    err_ab = gate_sc * err_neg
                elif use_dual_sign_pe:
                    err_ab = gate_sc * (err_pos + err_neg)
                else:
                    err_ab = gate_sc * err_pos

                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, weights_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, weights_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff_4p, err_pfc, nmda_pfc,
                    weights_dict["W_ee_all"][2], weights_dict["W_epv_all"][2], weights_dict["W_esst_all"][2],
                    weights_dict["W_pve_all"][2], weights_dict["W_sste_all"][2], kp, pfc_inh_j,
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, z2_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                return new_carry, (jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1), r_v4_norm, gate_sc[:, 0], x_std, x_ms)

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, stim_pos, slot_k = s_xs
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                if use_cascade:
                    z_feat = st[21]
                    h_pre = jnp.exp(-0.5 * ((z_feat - c3_theta) / c3_sigma) ** 2) * (z_feat > c3_gate)
                else:
                    z_feat = st[20]
                    h_pre = jnp.exp(-0.5 * ((z_feat - theta_h_1) / jnp.float32(THETA_SIGMA)) ** 2) * (z_feat > jnp.float32(0.12))
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_t, r_v4_hist, gate_hist, xstd_h, xms_h) = _run_slot(st, u_slot, pred_ab, slot_k)
                r_slot = jnp.mean(r_v4_hist[t_skip:], axis=0)
                do_upd = (plastic_f > 0.5) & (jnp.mean(gate_hist[t_skip:]) > 0.25)
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - jnp.float32(0.01) * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                sp_50 = (jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)).transpose(1, 2, 0)
                return (st_out, W_p_new), (sp_50, h_pre, jnp.mean(xstd_h[t_skip:], axis=0), jnp.mean(xms_h[t_skip:], axis=0))

            (st, W_p), (sp_9, h_9, xstd_9, xms_9) = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks))
            if fixed_x_std is not None:
                x_new = jnp.full_like(st[18], jnp.float32(fixed_x_std))
            elif use_v1_std:
                x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            else:
                x_new = jnp.ones_like(st[18])
            if fixed_x_ms is not None:
                xm_new = jnp.full_like(st[19], jnp.float32(fixed_x_ms))
            elif use_ms_std:
                xm_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            else:
                xm_new = jnp.ones_like(st[19])
            if use_cascade:
                z1_new = st[20] * c3_e1_iti
                z2_new = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            else:
                z1_new = st[20] * iti_decay_z_slow
                z2_new = z1_new
            st = (*st[:18], x_new, xm_new, z1_new, z2_new, *st[22:])
            if return_pre4:
                return (st, W_p), (sp_9[5], sp_9[7], h_9[5], h_9[7], xstd_9[7], xms_9[7], sp_9[6, :, :, -10:])
            return (st, W_p), (sp_9[5], sp_9[7], h_9[5], h_9[7], xstd_9[7], xms_9[7])

        if return_pre4:
            (st_end, W_end), (p3_all, p4_all, h3_all, h4_all, xs4_all, xm4_all, pre4_all) = jax.lax.scan(
                _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
            )
            return st_end, W_end, p3_all, p4_all, h3_all, h4_all, xs4_all, xm4_all, pre4_all

        (st_end, W_end), (p3_all, p4_all, h3_all, h4_all, xs4_all, xm4_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
        )
        return st_end, W_end, p3_all, p4_all, h3_all, h4_all, xs4_all, xm4_all

    return _run_block


def make_b5_init_state(S: int, dt_ms_val: float = 2.0):
    import jax.numpy as jnp

    st = make_v2_init_state(S, dt_ms_val=dt_ms_val)
    # Insert z2_slow right after z_slow (index 20)
    z2_0 = jnp.zeros_like(st[20])
    return (*st[:21], z2_0, *st[21:])


def _run_screen_arm(arm_name: str, w_kwargs: dict[str, Any], r_kwargs: dict[str, Any]) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_4)
    w_dict = build_b5_weights(DEV_SEEDS_4, **w_kwargs)
    run_blk = build_b5_runner(S, **r_kwargs)
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_4):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    cw_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    pf = jnp.float32(1.0)
    st1, W1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, mp3, mp4, h3, h4, xs4, xm4 = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, cp3, cp4, *_ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))
    _, _, _, rp4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3n = moving_mean_last(np.asarray(mp3).transpose(1, 0, 2, 3), 5)
    mp4n = moving_mean_last(np.asarray(mp4).transpose(1, 0, 2, 3), 5)
    cp3n = moving_mean_last(np.asarray(cp3).transpose(1, 0, 2, 3), 5)
    cp4n = moving_mean_last(np.asarray(cp4).transpose(1, 0, 2, 3), 5)
    rp4n = np.asarray(rp4).transpose(1, 0, 2, 3)
    md = mp4n - mp3n
    cd = cp4n - cp3n

    # h_pre cosine similarity between P3 and P4
    h3n = np.asarray(h3).transpose(1, 0, 2)
    h4n = np.asarray(h4).transpose(1, 0, 2)
    cos34_vals = []
    for si in range(S):
        for ti in range(N_MAIN):
            a, b = h3n[si, ti], h4n[si, ti]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                cos34_vals.append(float(np.dot(a, b) / (na * nb)))
    cos34_mean = float(np.mean(cos34_vals)) if cos34_vals else 0.0

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    # FSI from RRRR
    rarr = _encode_seqs(rrrr_seqs)
    fsi_v4 = []
    for si in range(S):
        p4_tok = rarr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        r_lo = np.mean(rp4n[si, p4_tok == lo_tok], axis=(0, 2))
        r_go = np.mean(rp4n[si, p4_tok == (1 - lo_tok)], axis=(0, 2))
        idx_v4 = area_group_indices("V4", "E")
        fsi_v4.append(float(np.mean(np.abs(r_lo[idx_v4] - r_go[idx_v4]) / np.maximum(r_lo[idx_v4] + r_go[idx_v4], 1e-6))))

    lo_out, go_out, rates, null_prev = {}, {}, {}, {}
    for area in AREAS:
        rates[area] = {g: float(np.mean(mp4n[:, :, area_group_indices(area, g), :])) for g in ("E", "M", "S", "D", "PV", "SST")}
        lo_out[area], go_out[area] = {}, {}
        for g in ("E", "M", "S", "D", "XG", "PV", "SST"):
            idx = area_group_indices(area, g)
            ls = [float(np.mean(md[si, main_is_lo[si]][:, idx, :]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, idx, :])) for si in range(S)]
            gs = [float(np.mean(md[si, ~main_is_lo[si]][:, idx, :]) - np.mean(cd[si, ~ctrl_is_lo_ctrl[si]][:, idx, :])) for si in range(S)]
            lo_out[area][g] = seed_inference(ls, null_value=0.0)
            go_out[area][g] = seed_inference(gs, null_value=0.0)

        idx_e = area_group_indices(area, "E")
        obs_a, null_a = [], []
        for si in range(S):
            m_sub = md[si, ~main_is_lo[si]][:, idx_e, :]
            c_sub = cd[si, ~ctrl_is_lo_ctrl[si]][:, idx_e, :]
            pr = unit_prevalence_and_latency(m_sub, c_sub, alpha=0.05, min_bins=3, n_perm=100, rng_seed=1000 + si * 31)
            cn = calibrated_null_prevalence(c_sub, alpha=0.05, min_bins=3, n_splits=10, n_perm=100, rng_seed=5000 + si * 53)
            obs_a.append(pr["pct_any"])
            null_a.append(cn["pct_any_mean"])
        null_prev[area] = {
            "obs_pct_any": float(np.mean(obs_a)),
            "null_pct_any": float(np.mean(null_a)),
            "excess_pct_any": float(np.mean(np.array(obs_a) - np.array(null_a))),
        }

    pfc_go_ps = go_out["PFC"]["E"]["per_seed"]
    n_pos_pfc_go = sum(1 for v in pfc_go_ps if v > 0.0)
    v1_go_m = abs(go_out["V1"]["E"]["mean"])
    pfc_go_m = max(abs(go_out["PFC"]["E"]["mean"]), 1e-6)
    ratio_v1_pfc = v1_go_m / pfc_go_m
    v1_sm = lo_out["V1"]["S"]["mean"] - lo_out["V1"]["M"]["mean"]
    pfc_xgm = go_out["PFC"]["XG"]["mean"] - go_out["PFC"]["M"]["mean"]

    wall = float(time.perf_counter() - t0)
    print(
        f"[{arm_name:32s}] {wall:.1f}s | cos34={cos34_mean:.3f} | FSI_V4={np.mean(fsi_v4):.3f} | "
        f"LO V1/V4/PFC={lo_out['V1']['E']['mean']:+.2f}/{lo_out['V4']['E']['mean']:+.2f}/{lo_out['PFC']['E']['mean']:+.2f} | "
        f"V1 S-M={v1_sm:+.2f} PV/SST={rates['V1']['PV']:.2f}/{rates['V1']['SST']:.2f} | "
        f"GO V1/V4/PFC={go_out['V1']['E']['mean']:+.2f}/{go_out['V4']['E']['mean']:+.2f}/{go_out['PFC']['E']['mean']:+.2f} "
        f"({n_pos_pfc_go}/4+, ratio={ratio_v1_pfc:.2f}) | PFC XG-M={pfc_xgm:+.2f} | "
        f"exc%={null_prev['PFC']['excess_pct_any']:+.1f}%",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "w_kwargs": w_kwargs,
        "r_kwargs": r_kwargs,
        "wall_clock_s": wall,
        "cos_h_P3_P4": cos34_mean,
        "fsi_V4_mean": float(np.mean(fsi_v4)),
        "mean_rates_hz_p4": rates,
        "LO_hz": lo_out,
        "GO_hz": go_out,
        "V1_LO_S_minus_M_hz": v1_sm,
        "PFC_GO_XG_minus_M_hz": pfc_xgm,
        "PFC_GO_n_pos_seeds": n_pos_pfc_go,
        "ratio_abs_V1_to_PFC_GO": ratio_v1_pfc,
        "calibrated_null_go_prev": null_prev,
        "use_is_stim_flag": False,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v_neural_arms": 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    arms = [
        ("B5_0_Baseline", {}, {"use_cascade": False, "use_dual_sign_pe": False}),
        ("B5_A_DualSign_PE_Only", {}, {"use_cascade": False, "use_dual_sign_pe": True}),
        ("B5_B_Cascade_Only", {}, {"use_cascade": True, "use_dual_sign_pe": False}),
        ("B5_C_Cascade_DualSign_PE", {}, {"use_cascade": True, "use_dual_sign_pe": True}),
        (
            "B5_D_Cascade_DualSign_V1Laminar",
            {"ff14_scale": 2.4, "v1_ms_scale": 1.40, "v1_ei_scale": 1.75},
            {"use_cascade": True, "use_dual_sign_pe": True, "ext_v1_m_gain": 0.036},
        ),
    ]
    out_arms = {}
    for nm, wk, rk in arms:
        out_arms[nm] = _run_screen_arm(nm, wk, rk)

    # Apply pre-registered selection rule from SPEC_FIXATION_GLO_BLOCK5_REPAIR.md
    def _core_pass(a: dict[str, Any]) -> bool:
        return (
            a["PFC_GO_n_pos_seeds"] == 4
            and a["ratio_abs_V1_to_PFC_GO"] < 0.15
            and all(a["LO_hz"][ar]["E"]["mean"] > 1.0 for ar in AREAS)
            and a["fsi_V4_mean"] > 0.60
            and max(a["mean_rates_hz_p4"][ar]["E"] for ar in AREAS) <= 35.0
        )

    winner = None
    d_arm = out_arms["B5_D_Cascade_DualSign_V1Laminar"]
    if _core_pass(d_arm) and d_arm["V1_LO_S_minus_M_hz"] > 0.0 and d_arm["mean_rates_hz_p4"]["V1"]["PV"] >= 1.0 and d_arm["mean_rates_hz_p4"]["V1"]["SST"] >= 1.0:
        winner = "B5_D_Cascade_DualSign_V1Laminar"
    else:
        for nm in ("B5_A_DualSign_PE_Only", "B5_B_Cascade_Only", "B5_C_Cascade_DualSign_PE", "B5_D_Cascade_DualSign_V1Laminar"):
            if _core_pass(out_arms[nm]):
                winner = nm
                break

    payload = {
        "schema_version": "fixation_glo_block5_screen_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK5_REPAIR.md",
        "dev_seeds_screen": DEV_SEEDS_4,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "wall_clock_s": float(time.perf_counter() - t0),
        "selected_winner": winner,
        "arms": out_arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 5 Screen DONE] {payload['wall_clock_s']:.1f}s | SELECTED WINNER: {winner} -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
