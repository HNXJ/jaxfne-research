#!/usr/bin/env python3
"""Block 4 — Mechanistic Localization of GO Failure, Null Prevalence, No-STD Matching & V1 P3 Diag.

Strictly read-only diagnostic on the frozen Block 3 intact model (M_Mech_288_Intact):
  - Zero tuning of FROZEN_W or FROZEN_R.
  - DEV_SEEDS_8 = [2018..2025] ONLY (seed 2026 permanently retired; zero omissions).
  - Stages 1-4 traced on physically matched AAAA trials (main GO vs ctrl stationary AAAA;
    counterbalanced BBBB on odd seeds) across P3 and P4 with 5-fold CV decoding ROC-AUC
    (null=0.5) and label-shuffled null controls.
  - Stage 5: area-specific calibrated split-half null GO prevalence vs observed.
  - Block 4.5: Conductance-matched No_STD_ConductanceMatched control vs Intact vs No_STD_Unmatched.
  - Block 4.6: V1 laminar (M/S/D) and interneuron (PV/SST) subthreshold conductances & V_m
    during d3 blank, P3, and P4 to diagnose P3 (S-M = -0.63 Hz) and low V1 PV/SST rates.

Outputs:
  results/fixation_boat/fixation_glo_block4_localization_v1.json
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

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
    DEV_SEEDS_8,
    FROZEN_R,
    FROZEN_W,
    N_CTRL,
    N_HAB,
    N_MAIN,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs, make_v2_init_state  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block4_localization_v1.json"


# ---------------------------------------------------------------------------
# Pure-NumPy CV ROC-AUC (L2-regularized Fisher LDA, null=0.5)
# ---------------------------------------------------------------------------
def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    ranks = stats.rankdata(np.concatenate([pos, neg]), method="average")
    r_pos = float(np.sum(ranks[: pos.size]))
    n_p = float(pos.size)
    n_n = float(neg.size)
    return float((r_pos - n_p * (n_p + 1.0) * 0.5) / (n_p * n_n))


def cv_lda_auc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    l2: float = 1.0,
    seed: int = 0,
) -> float:
    """Stratified k-fold CV ROC-AUC using L2-regularized Fisher LDA (1D uses raw/signed mean)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.int32)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if pos_idx.size < n_folds or neg_idx.size < n_folds:
        return 0.5
    rng = np.random.default_rng(int(seed))
    pos_p = rng.permutation(pos_idx)
    neg_p = rng.permutation(neg_idx)
    pos_folds = np.array_split(pos_p, n_folds)
    neg_folds = np.array_split(neg_p, n_folds)

    oof = np.zeros(y_arr.shape[0], dtype=np.float64)
    for k in range(n_folds):
        te = np.concatenate([pos_folds[k], neg_folds[k]])
        tr = np.setdiff1d(np.arange(y_arr.shape[0]), te, assume_unique=True)
        Xtr, ytr = X_arr[tr], y_arr[tr]
        Xte = X_arr[te]
        mu = np.mean(Xtr, axis=0, keepdims=True)
        sd = np.maximum(np.std(Xtr, axis=0, keepdims=True), 1e-6)
        Ztr = (Xtr - mu) / sd
        Zte = (Xte - mu) / sd
        z1 = Ztr[ytr == 1]
        z0 = Ztr[ytr == 0]
        d_mu = np.mean(z1, axis=0) - np.mean(z0, axis=0)
        if Ztr.shape[1] == 1:
            w = d_mu
        else:
            cov = 0.5 * (np.cov(z1, rowvar=False) + np.cov(z0, rowvar=False))
            if cov.ndim == 0:
                cov = cov.reshape(1, 1)
            cov = cov + float(l2) * np.eye(cov.shape[0])
            w = np.linalg.solve(cov, d_mu)
        oof[te] = Zte @ w
    return _roc_auc(y_arr, oof)


def decode_with_shuffled_null(
    X_per_seed: list[np.ndarray],
    y_per_seed: list[np.ndarray],
    *,
    n_shuf: int = 20,
    seed_base: int = 700,
) -> dict[str, Any]:
    obs_aucs = []
    shuf_aucs = []
    for si, (X, y) in enumerate(zip(X_per_seed, y_per_seed)):
        obs = cv_lda_auc(X, y, n_folds=5, l2=1.0, seed=seed_base + si)
        obs_aucs.append(obs)
        rng = np.random.default_rng(seed_base + 5000 + si)
        s_vals = []
        for sh in range(n_shuf):
            ys = rng.permutation(y)
            s_vals.append(cv_lda_auc(X, ys, n_folds=5, l2=1.0, seed=seed_base + 1000 + si * 37 + sh))
        shuf_aucs.append(float(np.mean(s_vals)))
    return {
        "obs_auc": seed_inference(obs_aucs, null_value=0.5),
        "shuffled_null_auc": seed_inference(shuf_aucs, null_value=0.5),
        "obs_minus_shuffled": paired_contrast(obs_aucs, shuf_aucs, label="auc_obs_minus_shuf"),
    }


# ---------------------------------------------------------------------------
# Instrumented runner (exact copy of build_cb_runner math + trace outputs)
# ---------------------------------------------------------------------------
def build_traced_cb_runner(
    S: int,
    *,
    fixed_x_std: float | None = None,
    fixed_x_ms: float | None = None,
    **r_kwargs: Any,
):
    import jax
    import jax.numpy as jnp

    cfg = {**FROZEN_R, **r_kwargs}
    bg_jump = float(cfg["bg_jump"])
    tonic_mv = float(cfg["tonic_mv"])
    ext_v1_m_gain = float(cfg["ext_v1_m_gain"])
    err_pfc_gain = float(cfg["err_pfc_gain"])
    nmda_v4_gain = float(cfg["nmda_v4_gain"])
    pfc_inh_scale = float(cfg["pfc_inh_scale"])
    v4_spont_base = float(cfg["v4_spont_base"])
    v4_gate_thresh = float(cfg["v4_gate_thresh"])
    ms_std_u = float(cfg["ms_std_u"])
    use_v1_std = bool(cfg["use_v1_std"])
    use_ms_std = bool(cfg["use_ms_std"])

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
    v4_base = jnp.float32(v4_spont_base)
    tau_slow = jnp.asarray(TAU_SLOW_NP, dtype=jnp.float32)[None, :]
    inv_tau_slow = jnp.float32(1.0) / tau_slow
    dec_slow_decay = jnp.exp(-dt_s * inv_tau_slow)
    alpha_slow_j = jnp.float32(ALPHA_SLOW)
    theta_h = jnp.asarray(THETA_H_NP, dtype=jnp.float32)[None, :]
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z_slow = jnp.exp(-jnp.float32(2.000) * inv_tau_slow)
    bg_j = jnp.float32(bg_jump)
    ton_j = jnp.float32(tonic_mv)
    ext_j = jnp.float32(ext_v1_m_gain)
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(nmda_v4_gain)
    pfc_inh_j = jnp.float32(pfc_inh_scale)
    gate_th = jnp.float32(v4_gate_thresh)
    u_ms_j = jnp.float32(ms_std_u)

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
        w_err_mask_xg = (jnp.sum(weights_dict["W_err_pfc"], axis=1) > 0.0).astype(jnp.float32)  # (S, 48)
        w_err_unt_xg = jnp.float32(1.0) - w_err_mask_xg
        n_tgt = jnp.maximum(jnp.sum(w_err_mask_xg, axis=1), 1.0)
        n_unt = jnp.maximum(jnp.sum(w_err_unt_xg, axis=1), 1.0)

        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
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

                drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_trace"])
                rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                z_slow = jnp.clip(jnp.where(gate_sc > 0.5, z_sl_stim, z_slow * dec_slow_decay), 0.0, 1.0)

                err_pos_ab = gate_sc * jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                err_neg_ab = gate_sc * jnp.maximum(jnp.float32(0.0), pred_ab - r_v4_norm)
                err_abs_ab = gate_sc * jnp.abs(r_v4_norm - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, weights_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_pos_ab, weights_dict["W_err_pfc"])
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
                    x_std, x_ms, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )

                # Summarize PFC targeted vs untargeted extragranular metrics per step
                gap_xg = gap[:, N_L:N_E]
                gpvp_xg = gpvp[:, N_L:N_E]
                gsstp_xg = gsstp[:, N_L:N_E]
                vp_xg = vp[:, N_L:N_E]
                gnp_xg = gnp[:, N_L:N_E]
                sp_xg = spp_e[:, N_L:N_E] * jnp.float32(500.0)
                pfc_diag = jnp.stack([
                    jnp.sum(err_pfc * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gap_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gap_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(gpvp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gpvp_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(gsstp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gsstp_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(vp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(vp_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(gnp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(sp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(sp_xg * w_err_unt_xg, axis=1) / n_unt,
                ], axis=1)  # (S, 12)

                # Summarize V1 M, S, D, PV, SST (ga, gpv, gsst, v, rate_hz)
                def _v1_grp(arr, s_i, e_i):
                    return jnp.mean(arr[:, s_i:e_i], axis=1)

                v1_diag = jnp.stack([
                    _v1_grp(ga1, 0, N_L), _v1_grp(ga1, N_L, 2 * N_L), _v1_grp(ga1, 2 * N_L, N_E),
                    _v1_grp(ga1, N_E, N_E + N_PV), _v1_grp(ga1, N_E + N_PV, N_TOT),
                    _v1_grp(gpv1, 0, N_L), _v1_grp(gpv1, N_L, 2 * N_L), _v1_grp(gpv1, 2 * N_L, N_E),
                    _v1_grp(gsst1, 0, N_L), _v1_grp(gsst1, N_L, 2 * N_L), _v1_grp(gsst1, 2 * N_L, N_E),
                    _v1_grp(v1, 0, N_L), _v1_grp(v1, N_L, 2 * N_L), _v1_grp(v1, 2 * N_L, N_E),
                    _v1_grp(v1, N_E, N_E + N_PV), _v1_grp(v1, N_E + N_PV, N_TOT),
                    _v1_grp(sp1_all, 0, N_L) * 500.0, _v1_grp(sp1_all, N_L, 2 * N_L) * 500.0,
                    _v1_grp(sp1_all, 2 * N_L, N_E) * 500.0,
                    _v1_grp(sp1_all, N_E, N_E + N_PV) * 500.0, _v1_grp(sp1_all, N_E + N_PV, N_TOT) * 500.0,
                ], axis=1)  # (S, 21)

                step_out = (
                    jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1),
                    r_v4_ab,
                    r_v4_norm,
                    gate_sc[:, 0],
                    jnp.mean(ff_4p, axis=1),
                    err_pos_ab,
                    err_neg_ab,
                    err_abs_ab,
                    x_std,
                    x_ms,
                    pfc_diag,
                    v1_diag,
                )
                return new_carry, step_out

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
                z_sl = st[20]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / jnp.float32(THETA_SIGMA)) ** 2) * (z_sl > jnp.float32(0.12))
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, sout = _run_slot(st, u_slot, pred_ab, slot_k)
                sp_t, r_v4_ab_h, r_v4_h, gate_h, ff4p_h, epos_h, eneg_h, eabs_h, xstd_h, xms_h, pfcd_h, v1d_h = sout
                r_slot = jnp.mean(r_v4_h[t_skip:], axis=0)
                do_upd = (plastic_f > 0.5) & (jnp.mean(gate_h[t_skip:]) > 0.25)
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - jnp.float32(0.01) * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                sp_50 = (jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)).transpose(1, 2, 0)
                slot_diag = (
                    z_sl,                          # (S, N_TRACE) pre-slot
                    h_pre,                         # (S, N_TRACE) pre-slot
                    pred_ab,                       # (S, 2)
                    jnp.mean(r_v4_ab_h[t_skip:], axis=0),   # (S, 2)
                    jnp.mean(r_v4_h[t_skip:], axis=0),      # (S, 2)
                    jnp.mean(gate_h[t_skip:], axis=0),      # (S,)
                    jnp.mean(ff4p_h[t_skip:], axis=0),      # (S,)
                    jnp.mean(epos_h[t_skip:], axis=0),      # (S, 2)
                    jnp.mean(eneg_h[t_skip:], axis=0),      # (S, 2)
                    jnp.mean(eabs_h[t_skip:], axis=0),      # (S, 2)
                    jnp.mean(xstd_h[t_skip:], axis=0),      # (S, 2)
                    jnp.mean(xms_h[t_skip:], axis=0),       # (S, 2)
                    jnp.mean(pfcd_h[t_skip:], axis=0),      # (S, 12)
                    jnp.mean(v1d_h[t_skip:], axis=0),       # (S, 21)
                    jnp.linalg.norm(W_p, axis=(1, 2)),      # (S,)
                )
                return (st_out, W_p_new), (sp_50, slot_diag)

            (st, W_p), (sp_9, sdiag_9) = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks))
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
            z_sl_new = st[20] * iti_decay_z_slow
            st = (*st[:18], x_new, xm_new, z_sl_new, *st[21:])
            # Keep slots: P1=1, P2=3, P3=5, d3=6, P4=7
            def _pick(arr):
                return jnp.stack([arr[1], arr[3], arr[5], arr[6], arr[7]], axis=0)
            sdiag_5 = tuple(_pick(a) for a in sdiag_9)
            return (st, W_p), (sp_9[5], sp_9[7], sdiag_5)

        (st_end, W_end), (p3_all, p4_all, diag_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
        )
        return st_end, W_end, p3_all, p4_all, diag_all

    return _run_block


def _gen_blocks(offset_base: int = 50000):
    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            if si % 2 == 0:
                std_s, odd_s = ("A", "A", "A", "B"), ("A", "A", "A", "A")
            else:
                std_s, odd_s = ("B", "B", "B", "A"), ("B", "B", "B", "B")
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, offset_base + 1000)
    main_seqs = _gen("main", N_MAIN, offset_base + 2000, lo_prob=0.80)
    ctrl_warm_seqs = _gen("xxxx_yyyy_50_50", N_HAB, offset_base + 3100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, offset_base + 3200)
    return hab_seqs, main_seqs, ctrl_warm_seqs, ctrl_seqs


def _run_traced_arm(
    w_dict,
    hab_seqs,
    main_seqs,
    ctrl_warm_seqs,
    ctrl_seqs,
    *,
    fixed_x_std: float | None = None,
    fixed_x_ms: float | None = None,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
):
    import jax
    import jax.numpy as jnp

    S = len(DEV_SEEDS_8)
    run_blk = build_traced_cb_runner(
        S,
        fixed_x_std=fixed_x_std,
        fixed_x_ms=fixed_x_ms,
        use_v1_std=use_v1_std,
        use_ms_std=use_ms_std,
    )
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)
    st0 = make_v2_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    pf = jnp.float32(1.0)

    st1, W1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, W_main_end, m_p3, m_p4, m_diag = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(ctrl_warm_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, W_ctrl_end, c_p3, c_p4, c_diag = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))

    # Convert to numpy: (S, T, ...)
    mp3 = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4 = np.asarray(m_p4).transpose(1, 0, 2, 3)
    cp3 = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4 = np.asarray(c_p4).transpose(1, 0, 2, 3)
    # m_diag elements have shape (T, 5, S, ...); transpose to (S, T, 5, ...)
    md = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in m_diag]
    cd = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in c_diag]
    return mp3, mp4, cp3, cp4, md, cd, np.asarray(W_main_end), np.asarray(W_ctrl_end)


def _summarize_stage_contrast(m_val: list[float], c_val: list[float], label: str) -> dict[str, Any]:
    return {
        "main_go": seed_inference(m_val, null_value=0.0),
        "ctrl_go": seed_inference(c_val, null_value=0.0),
        "diff_main_minus_ctrl": paired_contrast(m_val, c_val, label=label),
    }


def _arm_summary_rates_lo_go(mp3, mp4, cp3, cp4, main_is_lo, ctrl_is_lo_ctrl) -> dict[str, Any]:
    S = mp4.shape[0]
    mp3s = moving_mean_last(mp3, 5)
    mp4s = moving_mean_last(mp4, 5)
    cp3s = moving_mean_last(cp3, 5)
    cp4s = moving_mean_last(cp4, 5)
    md = mp4s - mp3s
    cd = cp4s - cp3s
    rates, lo_hz, go_hz = {}, {}, {}
    for area in AREAS:
        rates[area] = {}
        for grp in ("E", "PV", "SST"):
            idxs = area_group_indices(area, grp)
            rates[area][grp] = float(np.mean(mp4[:, :, idxs, :]))
        idxs_e = area_group_indices(area, "E")
        lo_s, go_s = [], []
        for si in range(S):
            lo_s.append(float(np.mean(md[si, main_is_lo[si]][:, idxs_e, :]) - np.mean(cd[si, ctrl_is_lo_ctrl[si]][:, idxs_e, :])))
            go_s.append(float(np.mean(md[si, ~main_is_lo[si]][:, idxs_e, :]) - np.mean(cd[si, ~ctrl_is_lo_ctrl[si]][:, idxs_e, :])))
        lo_hz[area] = seed_inference(lo_s, null_value=0.0)
        go_hz[area] = seed_inference(go_s, null_value=0.0)
    return {"mean_rates_hz_p4": rates, "LO_E_hz": lo_hz, "GO_E_hz": go_hz}


def main() -> None:
    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    w_dict = build_cb_weights(DEV_SEEDS_8, **FROZEN_W)
    hab_seqs, main_seqs, ctrl_warm_seqs, ctrl_seqs = _gen_blocks(50000)

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    # Run frozen intact model with full tracing
    print("[Block 4] Running traced M_Mech_288_Intact on DEV_SEEDS_8...", flush=True)
    mp3, mp4, cp3, cp4, md, cd, W_m_end, W_c_end = _run_traced_arm(
        w_dict, hab_seqs, main_seqs, ctrl_warm_seqs, ctrl_seqs, use_v1_std=True, use_ms_std=True
    )

    # Diagnostic indices in md / cd (slot dimension 2: 0=P1, 1=P2, 2=P3, 3=d3, 4=P4)
    # 0=z_sl, 1=h_pre, 2=pred_ab, 3=r_v4_ab, 4=r_v4_norm, 5=gate_sc, 6=ff_4p,
    # 7=err_pos, 8=err_neg, 9=err_abs, 10=x_std, 11=x_ms, 12=pfc_diag(12), 13=v1_diag(21), 14=W_p_norm
    S_P1, S_P2, S_P3, S_D3, S_P4 = 0, 1, 2, 3, 4

    # Measure mean stimulus-on x_std and x_ms on active (present_x) channel for Block 4.5 matching
    xstd_act_vals, xms_act_vals = [], []
    for si in range(S):
        px = 0 if si % 2 == 0 else 1
        xstd_act_vals.append(float(np.mean(md[10][si, :, [S_P1, S_P2, S_P3, S_P4], px])))
        xms_act_vals.append(float(np.mean(md[11][si, :, [S_P1, S_P2, S_P3, S_P4], px])))
    matched_x_std = float(np.mean(xstd_act_vals))
    matched_x_ms = float(np.mean(xms_act_vals))
    print(f"[Block 4] Measured active-channel mean stimulus-on x_std={matched_x_std:.4f}, x_ms={matched_x_ms:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Stages 1-4: Physically matched AAAA (main GO vs ctrl stationary AAAA)
    # ------------------------------------------------------------------
    stage_vals: dict[str, tuple[list[float], list[float]]] = {
        k: ([], []) for k in (
            "s1_z_slow_preP4_norm", "s1_h_pre_preP4_norm", "s1_Wp_norm_preP4",
            "s1_pred_px_preP4", "s1_pred_ey_preP4",
            "s2_rv4_ab_px_P4", "s2_rv4_ab_ey_P4",
            "s2_rv4_norm_px_P4", "s2_rv4_norm_ey_P4", "s2_gate_P4", "s2_ff4p_P4",
            "s3_err_pos_px_dP", "s3_err_pos_ey_dP",
            "s3_err_neg_px_dP", "s3_err_neg_ey_dP",
            "s3_err_abs_px_dP", "s3_err_abs_ey_dP",
            "s3_err_pos_px_P4", "s3_err_neg_px_P4", "s3_err_abs_px_P4",
            "s3_err_pos_ey_P4", "s3_err_neg_ey_P4", "s3_err_abs_ey_P4",
            "s4_err_pfc_tgt_dP", "s4_ga_tgt_dP", "s4_ga_unt_dP",
            "s4_gpv_tgt_dP", "s4_gpv_unt_dP", "s4_gsst_tgt_dP", "s4_gsst_unt_dP",
            "s4_V_tgt_dP", "s4_V_unt_dP", "s4_gn_tgt_dP",
            "s4_sp_tgt_dP_hz", "s4_sp_unt_dP_hz",
        )
    }
    dec_X: dict[str, list[np.ndarray]] = {
        k: [] for k in ("z_slow_preP4", "h_pre_preP4", "pred_ab_preP4", "rv4_norm_P4",
                        "err_pos_P4", "err_neg_P4", "err_abs_P4", "ga_pfc_tgt_P4", "sp_pfc_tgt_P4", "sp_pfc_allE_P4")
    }
    dec_y: list[np.ndarray] = []

    pfc_e_idx = area_group_indices("PFC", "E")
    for si in range(S):
        px = 0 if si % 2 == 0 else 1
        ey = 1 - px
        m_go = ~main_is_lo[si]
        c_go = ~ctrl_is_lo_ctrl[si]
        y = np.concatenate([np.ones(int(np.sum(m_go)), dtype=np.int32), np.zeros(int(np.sum(c_go)), dtype=np.int32)])
        dec_y.append(y)

        def _rec(key, mv, cv):
            stage_vals[key][0].append(float(np.mean(mv)))
            stage_vals[key][1].append(float(np.mean(cv)))

        # Stage 1 (pre-P4)
        _rec("s1_z_slow_preP4_norm", np.linalg.norm(md[0][si, m_go, S_P4], axis=-1), np.linalg.norm(cd[0][si, c_go, S_P4], axis=-1))
        _rec("s1_h_pre_preP4_norm", np.linalg.norm(md[1][si, m_go, S_P4], axis=-1), np.linalg.norm(cd[1][si, c_go, S_P4], axis=-1))
        _rec("s1_Wp_norm_preP4", md[14][si, m_go, S_P4], cd[14][si, c_go, S_P4])
        _rec("s1_pred_px_preP4", md[2][si, m_go, S_P4, px], cd[2][si, c_go, S_P4, px])
        _rec("s1_pred_ey_preP4", md[2][si, m_go, S_P4, ey], cd[2][si, c_go, S_P4, ey])

        # Stage 2 (P4)
        _rec("s2_rv4_ab_px_P4", md[3][si, m_go, S_P4, px], cd[3][si, c_go, S_P4, px])
        _rec("s2_rv4_ab_ey_P4", md[3][si, m_go, S_P4, ey], cd[3][si, c_go, S_P4, ey])
        _rec("s2_rv4_norm_px_P4", md[4][si, m_go, S_P4, px], cd[4][si, c_go, S_P4, px])
        _rec("s2_rv4_norm_ey_P4", md[4][si, m_go, S_P4, ey], cd[4][si, c_go, S_P4, ey])
        _rec("s2_gate_P4", md[5][si, m_go, S_P4], cd[5][si, c_go, S_P4])
        _rec("s2_ff4p_P4", md[6][si, m_go, S_P4], cd[6][si, c_go, S_P4])

        # Stage 3 (P4 - P3 and P4 absolute)
        for nm, idx_d in (("err_pos", 7), ("err_neg", 8), ("err_abs", 9)):
            _rec(f"s3_{nm}_px_dP", md[idx_d][si, m_go, S_P4, px] - md[idx_d][si, m_go, S_P3, px],
                 cd[idx_d][si, c_go, S_P4, px] - cd[idx_d][si, c_go, S_P3, px])
            _rec(f"s3_{nm}_ey_dP", md[idx_d][si, m_go, S_P4, ey] - md[idx_d][si, m_go, S_P3, ey],
                 cd[idx_d][si, c_go, S_P4, ey] - cd[idx_d][si, c_go, S_P3, ey])
            _rec(f"s3_{nm}_px_P4", md[idx_d][si, m_go, S_P4, px], cd[idx_d][si, c_go, S_P4, px])
            _rec(f"s3_{nm}_ey_P4", md[idx_d][si, m_go, S_P4, ey], cd[idx_d][si, c_go, S_P4, ey])

        # Stage 4 (PFC targeted vs untargeted, P4 - P3)
        pfc_map = [
            ("s4_err_pfc_tgt_dP", 0), ("s4_ga_tgt_dP", 1), ("s4_ga_unt_dP", 2),
            ("s4_gpv_tgt_dP", 3), ("s4_gpv_unt_dP", 4), ("s4_gsst_tgt_dP", 5), ("s4_gsst_unt_dP", 6),
            ("s4_V_tgt_dP", 7), ("s4_V_unt_dP", 8), ("s4_gn_tgt_dP", 9),
            ("s4_sp_tgt_dP_hz", 10), ("s4_sp_unt_dP_hz", 11),
        ]
        for key, pi in pfc_map:
            _rec(key, md[12][si, m_go, S_P4, pi] - md[12][si, m_go, S_P3, pi],
                 cd[12][si, c_go, S_P4, pi] - cd[12][si, c_go, S_P3, pi])

        # Decoding matrices (concat main GO, ctrl GO)
        dec_X["z_slow_preP4"].append(np.concatenate([md[0][si, m_go, S_P4], cd[0][si, c_go, S_P4]], axis=0))
        dec_X["h_pre_preP4"].append(np.concatenate([md[1][si, m_go, S_P4], cd[1][si, c_go, S_P4]], axis=0))
        dec_X["pred_ab_preP4"].append(np.concatenate([md[2][si, m_go, S_P4], cd[2][si, c_go, S_P4]], axis=0))
        dec_X["rv4_norm_P4"].append(np.concatenate([md[4][si, m_go, S_P4], cd[4][si, c_go, S_P4]], axis=0))
        dec_X["err_pos_P4"].append(np.concatenate([md[7][si, m_go, S_P4], cd[7][si, c_go, S_P4]], axis=0))
        dec_X["err_neg_P4"].append(np.concatenate([md[8][si, m_go, S_P4], cd[8][si, c_go, S_P4]], axis=0))
        dec_X["err_abs_P4"].append(np.concatenate([md[9][si, m_go, S_P4], cd[9][si, c_go, S_P4]], axis=0))
        dec_X["ga_pfc_tgt_P4"].append(np.concatenate([md[12][si, m_go, S_P4, 1], cd[12][si, c_go, S_P4, 1]], axis=0))
        dec_X["sp_pfc_tgt_P4"].append(np.concatenate([md[12][si, m_go, S_P4, 10], cd[12][si, c_go, S_P4, 10]], axis=0))
        mp_e_d = np.mean(mp4[si, m_go][:, pfc_e_idx, :] - mp3[si, m_go][:, pfc_e_idx, :], axis=(1, 2))
        cp_e_d = np.mean(cp4[si, c_go][:, pfc_e_idx, :] - cp3[si, c_go][:, pfc_e_idx, :], axis=(1, 2))
        dec_X["sp_pfc_allE_P4"].append(np.concatenate([mp_e_d, cp_e_d], axis=0))

    stage_stats = {k: _summarize_stage_contrast(v[0], v[1], k) for k, v in stage_vals.items()}
    decoding_auc = {
        k: decode_with_shuffled_null(X_list, dec_y, n_shuf=20, seed_base=700 + i * 100)
        for i, (k, X_list) in enumerate(dec_X.items())
    }

    # Check W_p learned entries for expected_y vs present_x
    wp_stats = {
        "main_end_norm_mean": float(np.mean(np.linalg.norm(W_m_end, axis=(1, 2)))),
        "ctrl_end_norm_mean": float(np.mean(np.linalg.norm(W_c_end, axis=(1, 2)))),
        "main_minus_ctrl_W_l2": float(np.mean(np.linalg.norm(W_m_end - W_c_end, axis=(1, 2)))),
    }

    # ------------------------------------------------------------------
    # Stage 5: Calibrated area-specific null GO prevalence vs observed
    # ------------------------------------------------------------------
    mp3s = moving_mean_last(mp3, 5)
    mp4s = moving_mean_last(mp4, 5)
    cp3s = moving_mean_last(cp3, 5)
    cp4s = moving_mean_last(cp4, 5)
    md_sp = mp4s - mp3s
    cd_sp = cp4s - cp3s
    stage5_null_prev = {}
    for area in AREAS:
        idxs = area_group_indices(area, "E")
        obs_any, obs_pos, obs_neg = [], [], []
        null_any, null_pos, null_neg = [], [], []
        for si in range(S):
            m_sub = md_sp[si, ~main_is_lo[si]][:, idxs, :]
            c_sub = cd_sp[si, ~ctrl_is_lo_ctrl[si]][:, idxs, :]
            pr = unit_prevalence_and_latency(m_sub, c_sub, alpha=0.05, min_bins=3, n_perm=100, rng_seed=12345 + si * 31)
            cn = calibrated_null_prevalence(c_sub, alpha=0.05, min_bins=3, n_splits=10, n_perm=100, rng_seed=9999 + si * 53)
            obs_any.append(pr["pct_any"])
            obs_pos.append(pr["pct_pos"])
            obs_neg.append(pr["pct_neg"])
            null_any.append(cn["pct_any_mean"])
            null_pos.append(cn["pct_pos_mean"])
            null_neg.append(cn["pct_neg_mean"])
        stage5_null_prev[area] = {
            "obs_pct_any": seed_inference(obs_any, metric_kind="descriptive"),
            "obs_pct_pos": seed_inference(obs_pos, metric_kind="descriptive"),
            "obs_pct_neg": seed_inference(obs_neg, metric_kind="descriptive"),
            "null_pct_any": seed_inference(null_any, metric_kind="descriptive"),
            "null_pct_pos": seed_inference(null_pos, metric_kind="descriptive"),
            "null_pct_neg": seed_inference(null_neg, metric_kind="descriptive"),
            "excess_any": paired_contrast(obs_any, null_any, label=f"{area}_GO_excess_any"),
            "excess_pos": paired_contrast(obs_pos, null_pos, label=f"{area}_GO_excess_pos"),
        }

    # ------------------------------------------------------------------
    # Block 4.6: V1 laminar (M/S/D) & interneuron (PV/SST) diagnostics
    # ------------------------------------------------------------------
    v1_names = [
        "ga_M", "ga_S", "ga_D", "ga_PV", "ga_SST",
        "gpv_M", "gpv_S", "gpv_D",
        "gsst_M", "gsst_S", "gsst_D",
        "V_M", "V_S", "V_D", "V_PV", "V_SST",
        "r_M_hz", "r_S_hz", "r_D_hz", "r_PV_hz", "r_SST_hz",
    ]
    v1_diag_out: dict[str, Any] = {}
    for slot_lbl, s_idx in (("d3_blank", S_D3), ("P3", S_P3), ("P4", S_P4)):
        slot_res = {}
        for vi, nm in enumerate(v1_names):
            m_lo = [float(np.mean(md[13][si, main_is_lo[si], s_idx, vi])) for si in range(S)]
            c_lo = [float(np.mean(cd[13][si, ctrl_is_lo_ctrl[si], s_idx, vi])) for si in range(S)]
            slot_res[nm] = {
                "main_lo": float(np.mean(m_lo)),
                "ctrl_lo": float(np.mean(c_lo)),
                "diff_lo": paired_contrast(m_lo, c_lo, label=f"V1_{slot_lbl}_{nm}_LO"),
            }
        v1_diag_out[slot_lbl] = slot_res

    # ------------------------------------------------------------------
    # Block 4.5: Conductance-matched No_STD vs Intact vs No_STD_Unmatched
    # ------------------------------------------------------------------
    print(f"[Block 4.5] Running No_STD_ConductanceMatched (x_std={matched_x_std:.4f}, x_ms={matched_x_ms:.4f})...", flush=True)
    mp3_cm, mp4_cm, cp3_cm, cp4_cm, _, _, _, _ = _run_traced_arm(
        w_dict, hab_seqs, main_seqs, ctrl_warm_seqs, ctrl_seqs,
        fixed_x_std=matched_x_std, fixed_x_ms=matched_x_ms,
    )
    print("[Block 4.5] Running No_STD_Unmatched (x_std=1.0, x_ms=1.0)...", flush=True)
    mp3_um, mp4_um, cp3_um, cp4_um, _, _, _, _ = _run_traced_arm(
        w_dict, hab_seqs, main_seqs, ctrl_warm_seqs, ctrl_seqs,
        use_v1_std=False, use_ms_std=False,
    )

    block45 = {
        "matched_constants": {"x_std_fixed": matched_x_std, "x_ms_fixed": matched_x_ms},
        "M_Mech_288_Intact": _arm_summary_rates_lo_go(mp3, mp4, cp3, cp4, main_is_lo, ctrl_is_lo_ctrl),
        "No_STD_ConductanceMatched": _arm_summary_rates_lo_go(mp3_cm, mp4_cm, cp3_cm, cp4_cm, main_is_lo, ctrl_is_lo_ctrl),
        "No_STD_Unmatched": _arm_summary_rates_lo_go(mp3_um, mp4_um, cp3_um, cp4_um, main_is_lo, ctrl_is_lo_ctrl),
    }

    wall = float(time.perf_counter() - t0)
    payload = {
        "schema_version": "fixation_glo_block4_localization_v1",
        "parent_baseline_sha": "2f00e39bc3b6f12fc1d678b075fc7bf4b587adbd",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "wall_clock_s": wall,
        "frozen_w": FROZEN_W,
        "frozen_r": FROZEN_R,
        "W_p_summary": wp_stats,
        "stages_1_to_4_contrasts": stage_stats,
        "decoding_roc_auc_null_0p5": decoding_auc,
        "stage5_calibrated_null_go_prev": stage5_null_prev,
        "block4_5_no_std_conductance_matched": block45,
        "block4_6_v1_laminar_and_interneuron_diag": v1_diag_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compact summary print
    print(f"\n[Block 4 DONE] {wall:.1f}s -> {OUT_JSON}", flush=True)
    print("=== DECODING ROC-AUC (null=0.5, main GO vs ctrl GO) ===", flush=True)
    for k, d in decoding_auc.items():
        print(f"  {k:16s}: obs={d['obs_auc']['mean']:.3f} shuf={d['shuffled_null_auc']['mean']:.3f} "
              f"Δ={d['obs_minus_shuffled']['mean']:+.3f} (p={d['obs_minus_shuffled']['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    print("=== KEY STAGE 3 (err_pos vs err_neg vs err_abs, P4-P3 main-ctrl) ===", flush=True)
    for k in ("s3_err_pos_ey_dP", "s3_err_neg_ey_dP", "s3_err_abs_ey_dP",
              "s3_err_pos_px_dP", "s3_err_neg_px_dP", "s3_err_abs_px_dP",
              "s3_err_pos_ey_P4", "s3_err_neg_px_P4", "s3_err_abs_px_P4"):
        d = stage_stats[k]["diff_main_minus_ctrl"]
        print(f"  {k:20s}: Δ={d['mean']:+.5f} (p={d['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    print("=== STAGE 4 (PFC targeted vs untargeted, P4-P3 main-ctrl) ===", flush=True)
    for k in ("s4_err_pfc_tgt_dP", "s4_ga_tgt_dP", "s4_ga_unt_dP", "s4_V_tgt_dP", "s4_V_unt_dP", "s4_sp_tgt_dP_hz", "s4_sp_unt_dP_hz"):
        d = stage_stats[k]["diff_main_minus_ctrl"]
        print(f"  {k:20s}: Δ={d['mean']:+.5f} (p={d['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    print("=== STAGE 5 (calibrated null vs obs GO prevalence %) ===", flush=True)
    for a in AREAS:
        d = stage5_null_prev[a]
        print(f"  {a:3s}: obs_any={d['obs_pct_any']['mean']:.2f}% null_any={d['null_pct_any']['mean']:.2f}% "
              f"excess={d['excess_any']['mean']:+.2f}% (p={d['excess_any']['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    print("=== BLOCK 4.5 (No_STD Conductance-Matched vs Intact) ===", flush=True)
    for arm in ("M_Mech_288_Intact", "No_STD_ConductanceMatched", "No_STD_Unmatched"):
        a = block45[arm]
        print(f"  {arm:28s} | LO: V1={a['LO_E_hz']['V1']['mean']:+.2f} V4={a['LO_E_hz']['V4']['mean']:+.2f} PFC={a['LO_E_hz']['PFC']['mean']:+.2f} "
              f"| GO: PFC={a['GO_E_hz']['PFC']['mean']:+.2f} | E_P4: V1={a['mean_rates_hz_p4']['V1']['E']:.2f} V4={a['mean_rates_hz_p4']['V4']['E']:.2f} PFC={a['mean_rates_hz_p4']['PFC']['E']:.2f}", flush=True)


if __name__ == "__main__":
    main()
