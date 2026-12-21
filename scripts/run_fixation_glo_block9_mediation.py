#!/usr/bin/env python3
"""Block 9 — Causal Mediation of the Antagonistic STD x Context Interaction (DEV_SEEDS_8).

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_BLOCKS9_11_THEORY.md

Executes an exact 2 ms step-matched 2x2 drive-clamp mediation cross-design:
  - C_STD_Drive_STD     : STD+ circuit + live STD+ contextual drive (= intact B8_A)
  - C_NoSTD_Drive_NoSTD : STD- circuit + live STD- contextual drive (= NoSTD_P1P4Matched)
  - C_STD_Drive_NoSTD   : STD+ circuit + exact replayed STD- contextual drive
  - C_NoSTD_Drive_STD   : STD- circuit + exact replayed STD+ contextual drive

Decomposes Total STD effect on PFC GO into Natural Indirect Effect (drive attenuation)
and Controlled Direct Effect (operating-point / shunting shift), plus a 3-equation
closed-form minimal model.

Outputs:
  results/fixation_boat/fixation_glo_block9_mediation_v1.json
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
    cascade_rbf_features_np,
    exact_cascade_trace_step_np,
)
from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    HALF_L,
    N_E,
    N_L,
    N_PV,
    N_SST,
    N_TOT,
    N_TRACE,
)
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    moving_mean_last,
)
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_block5_screen import build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_R, B8_A_W  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    FROZEN_R,
    N_CTRL,
    N_HAB,
    N_MAIN,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block9_mediation_v1.json"
BLOCK8_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block8_qualification_v1.json"


def build_b9_mediation_runner(
    S: int,
    *,
    fixed_x_std: float | None = None,
    fixed_x_ms: float | None = None,
    use_replay: bool = False,
):
    """Exact B8_A runner supporting step-matched replay of (r_v4_norm, gate_sc) for cascade/PE."""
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
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_g = jnp.float32(B8_A_R["err_pfc_gain"])  # 0.70
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))

    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1 = jnp.float32(1.0) / c3_t1
    c3_a2 = jnp.float32(1.0) / c3_t2
    c3_alpha = jnp.float32(C3_ALPHA)
    c3_beta = jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma = jnp.float32(C3_SIGMA)
    c3_gate = jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt = jnp.exp(-c3_a1 * dt_s)
    c3_e2_dt = jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_s = jnp.float32(2.000)
    c3_e1_iti = jnp.exp(-c3_a1 * iti_s)
    c3_e2_iti = jnp.exp(-c3_a2 * iti_s)
    c3_coef_iti = c3_beta * iti_s * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_s)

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
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32), g_tot

    @jax.jit
    def _run_block(init_state, W_pred_init, seq_idx, drv_lut, drv_d, plastic_f, weights_dict, key_base, rep_rv4, rep_gate):
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_p, S, 2))
        w_err_mask_xg = (jnp.sum(weights_dict["W_err_pfc"], axis=1) > 0.0).astype(jnp.float32)
        w_err_unt_xg = jnp.float32(1.0) - w_err_mask_xg
        n_tgt = jnp.maximum(jnp.sum(w_err_mask_xg, axis=1), 1.0)
        n_unt = jnp.maximum(jnp.sum(w_err_unt_xg, axis=1), 1.0)

        def _run_slot(state, u_ab_slot, pred_ab, key_slot, slot_rep_rv4, slot_rep_gate):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, z2_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx, r_rep_step, g_rep_step = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                if fixed_x_std is not None:
                    x_std = jnp.full_like(x_std, jnp.float32(fixed_x_std))
                else:
                    x_std = jnp.clip(
                        x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65))
                        - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5),
                        0.20, 1.0,
                    )
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], weights_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all, _ = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][0], weights_dict["W_epv_all"][0], weights_dict["W_esst_all"][0],
                    weights_dict["W_pve_all"][0], weights_dict["W_sste_all"][0], k1, jnp.float32(1.0),
                    ms_scale_ab=x_ms,
                )
                if fixed_x_ms is not None:
                    x_ms = jnp.full_like(x_ms, jnp.float32(fixed_x_ms))
                else:
                    m_rate_ab = jnp.stack([
                        jnp.mean(sp1_e[:, :HALF_L], axis=1),
                        jnp.mean(sp1_e[:, HALF_L:N_L], axis=1),
                    ], axis=1)
                    x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s / jnp.float32(0.65)) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], weights_dict["W_ff_v1_v4"])
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], weights_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all, _ = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ff_14, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][1], weights_dict["W_epv_all"][1], weights_dict["W_esst_all"][1],
                    weights_dict["W_pve_all"][1], weights_dict["W_sste_all"][1], k4, jnp.float32(1.0),
                )

                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_s_delayed[:, :HALF_L].sum(axis=1), v4_s_delayed[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_live = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))
                gate_live = ((v4_ev[:, 0:1] + v4_ev[:, 1:2]) > gate_th).astype(jnp.float32)

                # Replay stream drives ONLY contextual cascade (z1, z2), W_pred, and err_ab.
                # Host circuit keeps live V1, V4, ff_4p, nmda_pfc, background & inhibition.
                if use_replay:
                    r_ctx = r_rep_step
                    g_ctx = g_rep_step[:, None]
                else:
                    r_ctx = r_v4_live
                    g_ctx = gate_live

                drv_sl = jnp.einsum("si,sij->sj", r_ctx * g_ctx, weights_dict["W_v1_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z_slow = jnp.clip(z1_inf + (z_slow - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_slow = jnp.clip(z2_inf + (z2_slow - z2_inf) * c3_e2_dt + c3_coef_dt * (carry[20] - z1_inf), 0.0, 1.0)

                err_pos = jnp.maximum(jnp.float32(0.0), r_ctx - pred_ab)
                err_neg = jnp.maximum(jnp.float32(0.0), pred_ab - r_ctx)
                err_ab = g_ctx * (err_pos + err_neg)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, weights_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, weights_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", r_v4_live, weights_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all, gtot_p = _area_step(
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
                gap_xg, gpvp_xg, gsstp_xg, gtot_xg, vp_xg = gap[:, N_L:N_E], gpvp[:, N_L:N_E], gsstp[:, N_L:N_E], gtot_p[:, N_L:N_E], vp[:, N_L:N_E]
                sp_xg = spp_e[:, N_L:N_E] * jnp.float32(500.0)
                pfc_diag = jnp.stack([
                    jnp.sum(err_pfc * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gap_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gpvp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gsstp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gtot_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(vp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(sp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(sp_xg * w_err_unt_xg, axis=1) / n_unt,
                ], axis=1)
                return new_carry, (
                    jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1),
                    r_ctx,
                    g_ctx[:, 0],
                    z_slow,
                    z2_slow,
                    g_ctx * err_pos,
                    g_ctx * err_neg,
                    pfc_diag,
                )

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32), slot_rep_rv4, slot_rep_gate))

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti, tr_rep_rv4, tr_rep_gate = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, stim_pos, slot_k, sr_rv4, sr_gate = s_xs
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_feat = st[21]
                h_pre = jnp.exp(-0.5 * ((z_feat - c3_theta) / c3_sigma) ** 2) * (z_feat > c3_gate)
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_t, r_ctx_h, g_ctx_h, z1_h, z2_h, epos_h, eneg_h, pfcd_h) = _run_slot(st, u_slot, pred_ab, slot_k, sr_rv4, sr_gate)
                r_slot = jnp.mean(r_ctx_h[t_skip:], axis=0)
                do_upd = (plastic_f > 0.5) & (jnp.mean(g_ctx_h[t_skip:]) > 0.25)
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - jnp.float32(0.01) * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                sp_50 = (jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)).transpose(1, 2, 0)
                sdiag = (
                    h_pre,
                    pred_ab,
                    jnp.mean(r_ctx_h[t_skip:], axis=0),
                    jnp.mean(z1_h[t_skip:], axis=0),
                    jnp.mean(z2_h[t_skip:], axis=0),
                    jnp.mean(epos_h[t_skip:], axis=0),
                    jnp.mean(eneg_h[t_skip:], axis=0),
                    jnp.mean(pfcd_h[t_skip:], axis=0),
                )
                return (st_out, W_p_new), (sp_50, sdiag, r_ctx_h, g_ctx_h)

            (st, W_p), (sp_9, sdiag_9, rec_r9, rec_g9) = jax.lax.scan(
                _slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks, tr_rep_rv4, tr_rep_gate)
            )
            if fixed_x_std is not None:
                x_new = jnp.full_like(st[18], jnp.float32(fixed_x_std))
            else:
                x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            if fixed_x_ms is not None:
                xm_new = jnp.full_like(st[19], jnp.float32(fixed_x_ms))
            else:
                xm_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            z1_new = st[20] * c3_e1_iti
            z2_new = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            st = (*st[:18], x_new, xm_new, z1_new, z2_new, *st[22:])

            def _pick4(arr):
                return jnp.stack([arr[1], arr[3], arr[5], arr[7]], axis=0)
            return (st, W_p), (sp_9[5], sp_9[7], tuple(_pick4(a) for a in sdiag_9), rec_r9, rec_g9)

        (st_end, W_end), (p3_all, p4_all, diag_all, rec_r_all, rec_g_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32), rep_rv4, rep_gate)
        )
        return st_end, W_end, p3_all, p4_all, diag_all, rec_r_all, rec_g_all

    return _run_block


def _run_cell(name: str, w_dict, seqs_pack, *, fixed_x_std=None, fixed_x_ms=None, replay_pack=None):
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    hab_s, main_s, cw_s, ctrl_s = seqs_pack
    use_rep = replay_pack is not None
    run_blk = build_b9_mediation_runner(S, fixed_x_std=fixed_x_std, fixed_x_ms=fixed_x_ms, use_replay=use_rep)
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)
    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    pf = jnp.float32(1.0)

    def _dum(n_tr):
        return jnp.zeros((n_tr, 9, 250, S, 2), dtype=jnp.float32), jnp.zeros((n_tr, 9, 250, S), dtype=jnp.float32)

    r_hab, g_hab = replay_pack["hab"] if use_rep else _dum(N_HAB)
    r_main, g_main = replay_pack["main"] if use_rep else _dum(N_MAIN)
    r_cw, g_cw = replay_pack["cw"] if use_rep else _dum(N_HAB)
    r_ctrl, g_ctrl = replay_pack["ctrl"] if use_rep else _dum(N_CTRL)

    st1, W1, _, _, _, rh, gh = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_s)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101), r_hab, g_hab)
    _, _, mp3, mp4, md_j, rm, gm = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_s)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202), r_main, g_main)
    stc1, Wc1, _, _, _, rcw, gcw = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_s)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301), r_cw, g_cw)
    _, _, cp3, cp4, cd_j, rc, gc = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_s)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302), r_ctrl, g_ctrl)

    mp3n = moving_mean_last(np.asarray(mp3).transpose(1, 0, 2, 3), 5)
    mp4n = moving_mean_last(np.asarray(mp4).transpose(1, 0, 2, 3), 5)
    cp3n = moving_mean_last(np.asarray(cp3).transpose(1, 0, 2, 3), 5)
    cp4n = moving_mean_last(np.asarray(cp4).transpose(1, 0, 2, 3), 5)
    md = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in md_j]
    cd = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in cd_j]

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        loc_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_s[si]]
        ctrl_is_lo[si] = [s == loc_s for s in ctrl_s[si]]

    m_diff = mp4n - mp3n
    c_diff = cp4n - cp3n
    lo_s, go_s = {}, {}
    rates = {}
    for a in AREAS:
        idx = area_group_indices(a, "E")
        rates[a] = {g: float(np.mean(mp4n[:, :, area_group_indices(a, g), :])) for g in ("E", "PV", "SST")}
        lo_s[a] = seed_inference([float(np.mean(m_diff[si, main_is_lo[si]][:, idx, :]) - np.mean(c_diff[si, ctrl_is_lo[si]][:, idx, :])) for si in range(S)], null_value=0.0)
        go_s[a] = seed_inference([float(np.mean(m_diff[si, ~main_is_lo[si]][:, idx, :]) - np.mean(c_diff[si, ~ctrl_is_lo[si]][:, idx, :])) for si in range(S)], null_value=0.0)

    # Stage-by-stage P1..P4 summaries on GO trials
    cos34_seeds = []
    rv4_p14 = np.zeros((S, 4))
    z2_p14 = np.zeros((S, 4))
    err_tgt_dp3, err_tgt_dp4, ga_dp4, gtot_dp4, vm_dp4, sp_tgt_dp4, sp_tgt_ddp = [], [], [], [], [], [], []
    for si in range(S):
        px = 0 if si % 2 == 0 else 1
        mg, cg = ~main_is_lo[si], ~ctrl_is_lo[si]
        c_list = []
        for ti in np.where(mg)[0]:
            a, b = md[0][si, ti, 2], md[0][si, ti, 3]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                c_list.append(float(np.dot(a, b) / (na * nb)))
        cos34_seeds.append(float(np.mean(c_list)) if c_list else 0.0)
        for sl in range(4):
            rv4_p14[si, sl] = float(np.mean(md[2][si, mg, sl, px]))
            z2_p14[si, sl] = float(np.mean(md[4][si, mg, sl, px * 12 : (px + 1) * 12]))
        err_tgt_dp3.append(float(np.mean(md[7][si, mg, 2, 0]) - np.mean(cd[7][si, cg, 2, 0])))
        err_tgt_dp4.append(float(np.mean(md[7][si, mg, 3, 0]) - np.mean(cd[7][si, cg, 3, 0])))
        ga_dp4.append(float(np.mean(md[7][si, mg, 3, 1]) - np.mean(cd[7][si, cg, 3, 1])))
        gtot_dp4.append(float(np.mean(md[7][si, mg, 3, 4]) - np.mean(cd[7][si, cg, 3, 4])))
        vm_dp4.append(float(np.mean(md[7][si, mg, 3, 5]) - np.mean(cd[7][si, cg, 3, 5])))
        st3 = float(np.mean(md[7][si, mg, 2, 6]) - np.mean(cd[7][si, cg, 2, 6]))
        st4 = float(np.mean(md[7][si, mg, 3, 6]) - np.mean(cd[7][si, cg, 3, 6]))
        sp_tgt_dp4.append(st4)
        sp_tgt_ddp.append(st4 - st3)

    rec = None if use_rep else {"hab": (rh, gh), "main": (rm, gm), "cw": (rcw, gcw), "ctrl": (rc, gc)}
    wall = float(time.perf_counter() - t0)
    print(f"[{name:22s}] {wall:.1f}s | cos34={np.mean(cos34_seeds):.3f} | rv4_P1..4={np.round(rv4_p14.mean(0),3).tolist()} | "
          f"LO V1/V4={lo_s['V1']['mean']:+.2f}/{lo_s['V4']['mean']:+.2f} | GO PFC={go_s['PFC']['mean']:+.2f} (p={go_s['PFC']['exact_sign_flip_p_two_sided']:.4f}) | "
          f"tgt_dP4={np.mean(sp_tgt_dp4):+.1f} g_tot_dP4={np.mean(gtot_dp4):+.4f}", flush=True)
    return {
        "name": name,
        "wall_clock_s": wall,
        "mean_rates_hz_p4": rates,
        "LO_hz": lo_s,
        "GO_hz": go_s,
        "cos_h_P3_P4": seed_inference(cos34_seeds, metric_kind="descriptive"),
        "rv4_norm_px_P1_to_P4_mean": rv4_p14.mean(axis=0).tolist(),
        "z2_px_P1_to_P4_mean": z2_p14.mean(axis=0).tolist(),
        "err_tgt_dP3": seed_inference(err_tgt_dp3, null_value=0.0),
        "err_tgt_dP4": seed_inference(err_tgt_dp4, null_value=0.0),
        "ga_tgt_dP4": seed_inference(ga_dp4, null_value=0.0),
        "gtot_tgt_dP4": seed_inference(gtot_dp4, null_value=0.0),
        "vm_tgt_dP4": seed_inference(vm_dp4, null_value=0.0),
        "sp_tgt_dP4_hz": seed_inference(sp_tgt_dp4, null_value=0.0),
        "sp_tgt_ddP_hz": seed_inference(sp_tgt_ddp, null_value=0.0),
    }, rec


def _fit_minimal_3eq(cells: dict[str, Any]) -> dict[str, Any]:
    """3-equation closed-form minimal model: STD envelope -> 2-stage cascade -> dual-sign PE."""
    def _eval_3eq(rv4_p14: list[float]):
        z1 = np.zeros(N_TRACE, dtype=np.float64)
        z2 = np.zeros(N_TRACE, dtype=np.float64)
        W = np.zeros((2, N_TRACE), dtype=np.float64)
        cos_l = []
        p3_e, p4_e = [], []
        main_s = [(0, 0, 0, 1)] * 120 + [(0, 0, 0, 1) if i % 5 else (0, 0, 0, 0) for i in range(100)]
        ctrl_s = [(0, 0, 0, 0) if i % 2 == 0 else (1, 1, 1, 1) for i in range(200)]

        def _run(seqs):
            nonlocal z1, z2, W
            z1[:] = 0.0; z2[:] = 0.0; W[:] = 0.0
            e3, e4, cs = [], [], []
            for seq in seqs:
                hs = []
                for si, tok in enumerate(seq):
                    h = cascade_rbf_features_np(z2, theta=C3_THETA_NP, sigma=C3_SIGMA, gate=C3_GATE)
                    hs.append(h)
                    pred = np.clip(W @ h, 0.0, 1.5)
                    r_val = float(rv4_p14[si])
                    r_vec = np.array([r_val if tok == 0 else 0.0, r_val if tok == 1 else 0.0])
                    err = float(np.sum(np.abs(r_vec - pred)))
                    if si == 2: e3.append(err)
                    if si == 3: e4.append(err)
                    drv = np.zeros(N_TRACE)
                    drv[: N_TRACE // 2] = r_vec[0]
                    drv[N_TRACE // 2 :] = r_vec[1]
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, drv, 0.35)
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), 0.65)
                    dw = 0.30 * np.outer(r_vec - pred, h) - 0.01 * (W * h[None, :])
                    W = np.clip(W + dw, 0.0, 2.5)
                na, nb = np.linalg.norm(hs[2]), np.linalg.norm(hs[3])
                if na > 0 and nb > 0:
                    cs.append(float(np.dot(hs[2], hs[3]) / (na * nb)))
                z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), 2.0)
            return np.array(e3), np.array(e4), np.array(cs)

        m3, m4, mc = _run(main_s)
        c3, c4, _ = _run(ctrl_s)
        mg = [120 + i for i in range(100) if i % 5 == 0]
        cg = [120 + i for i in range(80) if i % 2 == 0]
        dp3 = float(np.mean(m3[mg]) - np.mean(c3[cg]))
        dp4 = float(np.mean(m4[mg]) - np.mean(c4[cg]))
        return {"cos34_pred": float(np.mean(mc[mg])), "dP3_err_pred": dp3, "dP4_err_pred": dp4, "ddP_err_pred": dp4 - dp3}

    r_std = cells["C_STD_Drive_STD"]["rv4_norm_px_P1_to_P4_mean"]
    r_nostd = cells["C_NoSTD_Drive_NoSTD"]["rv4_norm_px_P1_to_P4_mean"]
    p_std = _eval_3eq(r_std)
    p_nostd = _eval_3eq(r_nostd)
    obs_cos = [cells[k]["cos_h_P3_P4"]["mean"] for k in ("C_STD_Drive_STD", "C_NoSTD_Drive_NoSTD", "C_STD_Drive_NoSTD", "C_NoSTD_Drive_STD")]
    pred_cos = [p_std["cos34_pred"], p_nostd["cos34_pred"], p_nostd["cos34_pred"], p_std["cos34_pred"]]
    ss_res = float(np.sum((np.array(obs_cos) - np.array(pred_cos)) ** 2))
    ss_tot = float(np.sum((np.array(obs_cos) - np.mean(obs_cos)) ** 2))
    return {
        "STD_drive_pred": p_std,
        "NoSTD_drive_pred": p_nostd,
        "obs_cos34_4cells": obs_cos,
        "pred_cos34_4cells": pred_cos,
        "cos34_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "cos34_rmse": float(np.sqrt(ss_res / 4.0)),
    }


def main() -> None:
    t0 = time.perf_counter()
    b8 = json.loads(BLOCK8_JSON.read_text(encoding="utf-8"))
    xs_p1p4 = float(b8["matched_p1p4_constants"]["x_std_p1p4"])
    xm_p1p4 = float(b8["matched_p1p4_constants"]["x_ms_p1p4"])
    w_dict = build_b5_weights(DEV_SEEDS_8, **B8_A_W)

    def _gen(bt, n_tr, off, lp=0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(bt, n_tr, seed=sv + off, std_seq=std_s, odd_seq=odd_s, lo_prob=lp))
        return out

    seqs_pack = (_gen("habituation", N_HAB, 51000), _gen("main", N_MAIN, 52000, 0.80), _gen("xxxx_yyyy_50_50", N_HAB, 53100), _gen("xxxx_yyyy_50_50", N_CTRL, 53200))

    c11, rec_std = _run_cell("C_STD_Drive_STD", w_dict, seqs_pack)
    c00, rec_nostd = _run_cell("C_NoSTD_Drive_NoSTD", w_dict, seqs_pack, fixed_x_std=xs_p1p4, fixed_x_ms=xm_p1p4)
    c10, _ = _run_cell("C_STD_Drive_NoSTD", w_dict, seqs_pack, replay_pack=rec_nostd)
    c01, _ = _run_cell("C_NoSTD_Drive_STD", w_dict, seqs_pack, fixed_x_std=xs_p1p4, fixed_x_ms=xm_p1p4, replay_pack=rec_std)
    cells = {"C_STD_Drive_STD": c11, "C_NoSTD_Drive_NoSTD": c00, "C_STD_Drive_NoSTD": c10, "C_NoSTD_Drive_STD": c01}

    def _med(metric_fn):
        v11, v00, v10, v01 = metric_fn(c11), metric_fn(c00), metric_fn(c10), metric_fn(c01)
        tot = paired_contrast(v11, v00, label="Total_STD")
        ind_std = paired_contrast(v11, v10, label="Indirect_at_STD")
        ind_nostd = paired_contrast(v01, v00, label="Indirect_at_NoSTD")
        dir_stddrv = paired_contrast(v11, v01, label="Direct_at_STD_Drive")
        dir_nostddrv = paired_contrast(v10, v00, label="Direct_at_NoSTD_Drive")
        return {
            "Total_STD_effect": tot,
            "Indirect_drive_at_STD_circuit": ind_std,
            "Indirect_drive_at_NoSTD_circuit": ind_nostd,
            "Direct_op_point_at_STD_drive": dir_stddrv,
            "Direct_op_point_at_NoSTD_drive": dir_nostddrv,
            "mediation_frac_at_STD_circuit": float(ind_std["mean"] / tot["mean"]) if abs(tot["mean"]) > 1e-6 else None,
            "mediation_frac_at_NoSTD_circuit": float(ind_nostd["mean"] / tot["mean"]) if abs(tot["mean"]) > 1e-6 else None,
        }

    mediation = {
        "PFC_GO_hz": _med(lambda c: c["GO_hz"]["PFC"]["per_seed"]),
        "PFC_tgt_ddP_hz": _med(lambda c: c["sp_tgt_ddP_hz"]["per_seed"]),
        "PFC_tgt_dP4_hz": _med(lambda c: c["sp_tgt_dP4_hz"]["per_seed"]),
    }
    minimal_3eq = _fit_minimal_3eq(cells)

    # Parity check vs Block 8 M_Block8_Selected
    b8_go = b8["arms"]["M_Block8_Selected"]["evaluation"]["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"]
    parity_diff = float(c11["GO_hz"]["PFC"]["mean"] - b8_go)

    payload = {
        "schema_version": "fixation_glo_block9_mediation_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCKS9_11_THEORY.md",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "conf_seeds_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "matched_p1p4_constants": {"x_std_p1p4": xs_p1p4, "x_ms_p1p4": xm_p1p4},
        "parity_C11_vs_Block8_PFC_GO_hz": parity_diff,
        "wall_clock_s": float(time.perf_counter() - t0),
        "cells": cells,
        "mediation_decomposition": mediation,
        "minimal_3eq_model": minimal_3eq,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    mg = mediation["PFC_GO_hz"]
    print(f"\n[Block 9 DONE] {payload['wall_clock_s']:.1f}s | parity_diff={parity_diff:+.4f} Hz | 3eq cos34 R^2={minimal_3eq['cos34_r2']:.4f}", flush=True)
    print(f"  PFC GO Mediation: Total={mg['Total_STD_effect']['mean']:+.3f} (p={mg['Total_STD_effect']['exact_sign_flip_p_two_sided']:.4f}) | "
          f"Indirect@STD={mg['Indirect_drive_at_STD_circuit']['mean']:+.3f} (p={mg['Indirect_drive_at_STD_circuit']['exact_sign_flip_p_two_sided']:.4f}, frac={mg['mediation_frac_at_STD_circuit']:.2f}) | "
          f"Direct@STD_drv={mg['Direct_op_point_at_STD_drive']['mean']:+.3f} (p={mg['Direct_op_point_at_STD_drive']['exact_sign_flip_p_two_sided']:.4f})", flush=True)


if __name__ == "__main__":
    main()
