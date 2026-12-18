"""Fixation-GLO P3: Minimal 2x2 Bottleneck Dissection (ITI carry-over x h_pre->PFC channel).

Reuses A0B0 verbatim from P2 (`results/fixation_boat/fixation_glo_p2_multiscale_rf_v1.json`,
`intermediate`, `jitter_0ms` & `jitter_80ms`) and runs only the 3 new arms (`A1B0`, `A0B1`, `A1B1`)
across `jitter in (0.0, 80.0)` ms on `DEV_SEEDS_8 = [2018..2025]` (`seed 2026` strictly locked).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxfne
import numpy as np

from jomission.fixation_boat.glo_dt_invariant_qualification import phi_step_avg
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt, guard_seed
from jomission.fixation_boat.glo_p1_norm_and_decoding import (
    _eval_trial_blocked_decoding,
    _paired_diff_ci,
    _stats_with_ci,
)
from jomission.fixation_boat.glo_p2_mechanistic_analysis import fano_mi_lower_bound_bits
from jomission.fixation_boat.glo_p2_multiscale_rf import C_TARGET_LOCAL, _arch_basis_params
from jomission.fixation_boat.glo_uncertainty_and_rf_tradeoff import DEV_SEEDS_8
from jomission.paradigm.glo_protocols import assert_omission_free, generate_glo_block_sequences

REPO_ROOT = Path(__file__).resolve().parents[2]
P2_RECEIPT_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiscale_rf_v1.json"


def _evaluate_p3_verdict(
    pooled: dict[str, Any],
    arms_0ms: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate frozen 4-way P3 bottleneck verdict from 95% CIs on pooled 8 dev seeds."""
    main_a_conf = pooled["main_A"]["h_pre_p3_p4_confusion"]
    main_a_p3 = pooled["main_A"]["p3_interference_hz"]
    main_b_pos4 = pooled["main_B"]["pfc_pos4_acc"]
    main_b_p3v4 = pooled["main_B"]["pfc_p3v4_acc"]

    upstream_hit = (main_a_conf["ci95_high"] < -0.05) and (main_a_p3["ci95_high"] < -0.5)
    downstream_hit = (main_b_pos4["ci95_low"] > 0.08) and (main_b_p3v4["ci95_low"] > 0.05)

    pfc_a0b0 = float(arms_0ms["A0B0"]["physiological_p4_rates_hz"]["PFC_E"])
    rates_ok = True
    costs_ok = True
    for arm_k in ("A1B0", "A0B1", "A1B1"):
        r_arm = float(arms_0ms[arm_k]["physiological_p4_rates_hz"]["PFC_E"])
        if abs(r_arm - pfc_a0b0) / max(abs(pfc_a0b0), 1e-9) > 0.15:
            rates_ok = False
        if pooled["syn_event_cost_rel_vs_A0B0"][arm_k]["ci95_high"] > 0.10:
            costs_ok = False

    if not (rates_ok and costs_ok):
        verdict = "INCONCLUSIVE_OR_NEITHER"
    elif upstream_hit and downstream_hit:
        verdict = "JOINT_BOTTLENECK"
    elif upstream_hit and (main_b_pos4["ci95_low"] <= 0.0 <= main_b_pos4["ci95_high"]):
        verdict = "UPSTREAM_DOMINANT"
    elif downstream_hit and (main_a_p3["ci95_low"] <= 0.0 <= main_a_p3["ci95_high"]):
        verdict = "DOWNSTREAM_DOMINANT"
    else:
        verdict = "INCONCLUSIVE_OR_NEITHER"

    return {
        "verdict": verdict,
        "upstream_hit": bool(upstream_hit),
        "downstream_hit": bool(downstream_hit),
        "rates_within_15pct_of_A0B0": bool(rates_ok),
        "syn_cost_within_10pct_of_A0B0": bool(costs_ok),
    }


def eval_p3_bottleneck_dissection(
    seeds: list[int] | None = None,
    *,
    jitter_ms_list: tuple[float, ...] = (0.0, 80.0),
    dt_ms: float = 1.0,
    n_hab: int = 40,
    n_main: int = 60,
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
    p2_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Execute minimal 2x2 bottleneck dissection reusing P2 intermediate as A0B0."""
    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_8) if seeds is None else list(seeds)
    for s in seeds:
        guard_seed(s)

    p2_path = P2_RECEIPT_JSON if p2_receipt_path is None else Path(p2_receipt_path)
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    if p2["seeds"] != seeds:
        raise ValueError(f"P3 seeds {seeds} must match P2 A0B0 seeds {p2['seeds']}")

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    max_jitter_steps = int(round(max(jitter_ms_list) / dt_ms))
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    t_max = max(t_p, t_d) + max_jitter_steps
    loc_steps = int(round(2.0 / dt_ms))
    ff_steps = int(round(16.0 / dt_ms))
    fb_steps = int(round(40.0 / dt_ms))

    dt_ms_j = jnp.float32(dt_ms)
    dt_s = jnp.float32(dt_ms * 1e-3)
    tau_m = jnp.float32(20.0)
    tau_ampa_f, tau_pv_f, tau_sst_f, tau_nmda_f = 5.0, 5.0, 12.0, 100.0
    dec_ampa = jnp.float32(math.exp(-dt_ms / tau_ampa_f))
    dec_pv = jnp.float32(math.exp(-dt_ms / tau_pv_f))
    dec_sst = jnp.float32(math.exp(-dt_ms / tau_sst_f))
    dec_nmda = jnp.float32(math.exp(-dt_ms / tau_nmda_f))
    phi_ampa = jnp.float32(phi_step_avg(dt_ms, tau_ampa_f))
    phi_pv = jnp.float32(phi_step_avg(dt_ms, tau_pv_f))
    phi_sst = jnp.float32(phi_step_avg(dt_ms, tau_sst_f))
    phi_nmda = jnp.float32(phi_step_avg(dt_ms, tau_nmda_f))

    inv_1m_ampa = 1.0 / (1.0 - math.exp(-1.0 / tau_ampa_f))
    inv_1m_nmda = 1.0 / (1.0 - math.exp(-1.0 / tau_nmda_f))
    u_v1_m_gain = jnp.float32(0.060 * inv_1m_ampa)
    u_v4_m_gain = jnp.float32(0.022 * inv_1m_ampa)
    u_err_gain = jnp.float32(1.0 * inv_1m_ampa)
    u_nmda_gain = jnp.float32(0.15 * inv_1m_nmda)
    # Fixed balanced E/PV h_pre_24 -> PFC projection gains (rate-matched balanced E/PV)
    g_h_pfc_e = jnp.float32(0.28 * inv_1m_ampa)
    g_h_pfc_pv = jnp.float32(0.32 * inv_1m_ampa)

    p_bg_sub = jnp.float32((dt_ms * 0.06) / 3.0)
    ref_steps = int(round(2.0 / dt_ms))
    tau_read_ms = 40.0
    dec_read = jnp.float32(math.exp(-dt_ms / tau_read_ms))
    one_m_dec_read = jnp.float32(1.0 - math.exp(-dt_ms / tau_read_ms))
    inst_hz_scale = jnp.float32(1000.0 / (dt_ms * float(half_l)))
    r_base = jnp.float32(r_base_hz)
    r_scale = jnp.float32(r_scale_hz)
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []
    w_h_pfc_e, w_h_pfc_pv = [], []
    fanout_all = [[] for _ in range(3)]

    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((n_e, n_e)) < 0.14) * rng.uniform(0.014, 0.028, size=(n_e, n_e))
            wee[:n_l, n_l : 2 * n_l] *= 1.5
            wee[n_l : 2 * n_l, 2 * n_l :] *= 1.4
            wepv = (rng.random((n_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_e, n_pv))
            wesst = (rng.random((n_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_e, n_sst))
            wpve = (rng.random((n_pv, n_e)) < 0.30) * rng.uniform(0.10, 0.20, size=(n_pv, n_e))
            wsste = (rng.random((n_sst, n_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_e))
            w_ee_all[ai].append(wee.astype(np.float32))
            w_epv_all[ai].append(wepv.astype(np.float32))
            w_esst_all[ai].append(wesst.astype(np.float32))
            w_pve_all[ai].append(wpve.astype(np.float32))
            w_sste_all[ai].append(wsste.astype(np.float32))

        ff14 = ((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32)
        ff4p = ((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32)
        nmda_pfc = rng.uniform(0.005, 0.010, size=(2, 2 * n_l)).astype(np.float32)
        mm = (rng.random(2 * n_l) < 0.30).astype(np.float32)
        err_pfc = (mm[None, :] * rng.uniform(0.09, 0.15, size=(2, 2 * n_l))).astype(np.float32)
        fbp4 = ((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32)
        fb41 = ((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32)
        w_ff14.append(ff14)
        w_ff4p.append(ff4p)
        w_nmda_pfc.append(nmda_pfc)
        w_err_pfc.append(err_pfc)
        w_fbp4.append(fbp4)
        w_fb41.append(fb41)
        wt = np.zeros((2, n_trace), dtype=np.float32)
        wt[0, :12] = rng.uniform(0.85, 1.15, size=12)
        wt[1, 12:] = rng.uniform(0.85, 1.15, size=12)
        w_tr.append(wt)

        # Fixed sparse balanced projection h_pre_24 -> PFC_E (72) and PFC_PV (12)
        rng_b = np.random.default_rng(s + 91000)
        wh_e = ((rng_b.random((n_trace, n_e)) < 0.25) * rng_b.uniform(0.4, 0.9, size=(n_trace, n_e))).astype(np.float32)
        wh_pv = ((rng_b.random((n_trace, n_pv)) < 0.35) * rng_b.uniform(0.4, 0.9, size=(n_trace, n_pv))).astype(np.float32)
        w_h_pfc_e.append(wh_e)
        w_h_pfc_pv.append(wh_pv)

        for ai in range(3):
            fe = (w_ee_all[ai][-1] > 0).sum(axis=1) + (w_epv_all[ai][-1] > 0).sum(axis=1) + (w_esst_all[ai][-1] > 0).sum(axis=1)
            fpv = (w_pve_all[ai][-1] > 0).sum(axis=1)
            fsst = (w_sste_all[ai][-1] > 0).sum(axis=1)
            fo = np.concatenate([fe, fpv, fsst]).astype(np.float32)
            if ai == 0:
                fo[n_l : 2 * n_l] += (ff14 > 0).sum(axis=1)
            elif ai == 1:
                fo[n_l : 2 * n_l] += (ff4p > 0).sum(axis=1)
                fo[2 * n_l : 3 * n_l] += (fb41 > 0).sum(axis=1)
            else:
                fo[2 * n_l : 3 * n_l] += (fbp4 > 0).sum(axis=1)
            fanout_all[ai].append(fo)

    conn_3 = tuple(jnp.stack([jnp.asarray(np.stack(arr[ai])) for ai in range(3)], axis=0) for arr in (w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all))
    conn_x = tuple(jnp.asarray(np.stack(x)) for x in (w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr, w_h_pfc_e, w_h_pfc_pv))
    fanout_3 = jnp.stack([jnp.asarray(np.stack(fanout_all[ai])) for ai in range(3)], axis=0)

    def _init_area():
        return (
            jnp.full((S, n_tot), -68.0, dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.int32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, loc_steps, n_tot), dtype=jnp.float32),
        )

    init_state = (
        *_init_area(), *_init_area(), *_init_area(),
        jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, n_trace), dtype=jnp.float32),
        jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32), jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
    )

    def _pad_edge(arr: np.ndarray) -> np.ndarray:
        return arr[:t_max] if arr.shape[0] >= t_max else np.pad(arr, ((0, t_max - arr.shape[0]), (0, 0)), mode="edge")

    drv_lut = jnp.stack([jnp.asarray(_pad_edge(drives["A"])), jnp.asarray(_pad_edge(drives["B"]))], axis=0)
    drv_d = jnp.asarray(_pad_edge(drives["D"]))
    th_arr, sg_arr, ts_arr, _ = _arch_basis_params("intermediate")
    theta_h_j = jnp.asarray(th_arr)
    sigma_h_j = jnp.asarray(sg_arr)
    tau_slow_j = jnp.asarray(ts_arr)
    c_target_j = jnp.float32(C_TARGET_LOCAL)

    @jax.jit
    def _run_p3_block(state_in, W_pred_init, seq_arr, slot_len_arr, iti_tau_s, use_b1_i, drv_l, drv_d_arr, conn3, connx, fo3, key_base):
        W_ee_all, W_epv_all, W_esst_all, W_pve_all, W_sste_all = conn3
        W_ff_v1_v4, W_ff_v4_pfc, W_v1_pfc_nmda, W_err_pfc, W_fb_pfc_v4, W_fb_v4_v1, W_v1_trace, W_h_e, W_h_pv = connx
        dec_slow = jnp.exp(-dt_s / tau_slow_j)
        iti_decay_z_std = jnp.exp(-jnp.float32(2.000) / tau_slow_j)[None, :]
        iti_decay_z_fast = jnp.exp(-jnp.float32(2.000) / iti_tau_s)
        iti_decay_z = jnp.where(iti_tau_s < 1.0, iti_decay_z_fast, iti_decay_z_std)

        def _area_step(v, ref, ga, gpv, gsst, gn, loc_buf, u_m_cont, u_sd_cont, u_nmda_cont, imp_m_sp, imp_sd_sp, u_pv_cont, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg):
            bg = jnp.sum((jax.random.uniform(k_bg, shape=(3, S, n_tot)) < p_bg_sub).astype(jnp.float32), axis=0)
            sp_loc = loc_buf[:, 0, :]
            sp_loc_e, sp_loc_pv, sp_loc_sst = sp_loc[:, :n_e], sp_loc[:, n_e : n_e + n_pv], sp_loc[:, n_e + n_pv :]
            ga_start = ga + 0.22 * bg
            ga_start = ga_start.at[:, :n_l].add(imp_m_sp).at[:, n_l:n_e].add(imp_sd_sp)
            ga_start = ga_start.at[:, :n_e].add(jnp.einsum("si,sij->sj", sp_loc_e, W_ee))
            ga_start = ga_start.at[:, n_e : n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_loc_e, W_epv))
            ga_start = ga_start.at[:, n_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_loc_e, W_esst))
            gpv_start = gpv + jnp.einsum("si,sij->sj", sp_loc_pv, W_pve)
            gsst_start = gsst + jnp.einsum("si,sij->sj", sp_loc_sst, W_sste)
            u_ampa = (
                jnp.zeros_like(ga_start)
                .at[:, :n_l].set(u_m_cont)
                .at[:, n_l:n_e].set(u_sd_cont)
                .at[:, n_e : n_e + n_pv].set(u_pv_cont)
            )
            u_nmda = jnp.zeros_like(gn).at[:, n_l:n_e].set(u_nmda_cont)
            ga_bar = ga_start * phi_ampa + u_ampa * (1.0 - phi_ampa)
            gn_bar = gn * phi_nmda + u_nmda * (1.0 - phi_nmda)
            gpv_bar = gpv_start * phi_pv
            gsst_bar = gsst_start * phi_sst
            act = ref == 0
            g_inh = jnp.zeros_like(v).at[:, :n_e].set(gpv_bar + gsst_bar)
            g_tot = 1.0 + ga_bar + gn_bar + g_inh
            v_inf = (-70.0 + 10.0 + g_inh * (-80.0)) / g_tot
            v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms_j / tau_m)
            v = jnp.where(act, v_next, -65.0)
            sp = act & (v >= -50.0)
            v = jnp.where(sp, -65.0, v)
            ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))
            sp_all = sp.astype(jnp.float32)
            loc_buf_next = jnp.concatenate([loc_buf[:, 1:, :], sp_all[:, None, :]], axis=1)
            return v, ref, ga_start * dec_ampa + u_ampa * (1.0 - dec_ampa), gpv_start * dec_pv, gsst_start * dec_sst, gn * dec_nmda + u_nmda * (1.0 - dec_nmda), loc_buf_next, sp_all

        def _run_slot(st_in, u_ab_slot, pred_ab, h_e_drive, h_pv_drive, is_stim_f, s_len_s, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf) = carry
                u_ab, t_idx = xs
                active = (t_idx < s_len_s)[:, None]
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                a_std = (1.0 / 0.65) + 1.225 * u_ab
                x_inf = (1.0 / 0.65) / a_std
                x_std = jnp.clip(x_inf + (x_std - x_inf) * jnp.exp(-a_std * dt_s), 0.20, 1.0)
                eff_ab = u_ab * x_std
                u_v1_m = jnp.concatenate([jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                z_zero_sd, z_zero_m, z_zero_pv = jnp.zeros((S, 2 * n_l), dtype=jnp.float32), jnp.zeros((S, n_l), dtype=jnp.float32), jnp.zeros((S, n_pv), dtype=jnp.float32)
                v1, r1, ga1, gpv1, gsst1, gn1, lb1, sp1_all = _area_step(v1, r1, ga1, gpv1, gsst1, gn1, lb1, u_v1_m, z_zero_sd, z_zero_sd, z_zero_m, fb_v4_v1, z_zero_pv, W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1)
                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                u_v4_m = jnp.concatenate([jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, lb4, sp4_all = _area_step(v4, r4, ga4, gpv4, gsst4, gn4, lb4, u_v4_m, z_zero_sd, z_zero_sd, ff_14, fb_pfc_v4, z_zero_pv, W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4)
                v4_s_delayed, v4_m_delayed = ff4p_buf[:, 0, :], ff4p_m_buf[:, 0, :]
                v4_m_inst_hz = jnp.stack([v4_m_delayed[:, :half_l].sum(axis=1), v4_m_delayed[:, half_l:].sum(axis=1)], axis=1) * inst_hz_scale
                r_v4_hz = dec_read * r_v4_hz + one_m_dec_read * v4_m_inst_hz
                r_v4_norm = jnp.clip(jnp.maximum(0.0, r_v4_hz - r_base) / r_scale, 0.0, 2.0)
                pfc_signal = r_v4_norm
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", pfc_signal, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, pfc_signal - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                u_err_pfc = u_err_gain * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                u_nmda_pfc = u_nmda_gain * jnp.einsum("si,sij->sj", pfc_signal, W_v1_pfc_nmda)
                u_m_pfc = h_e_drive[:, :n_l]
                u_sd_pfc = u_err_pfc + h_e_drive[:, n_l:]
                vp, rp, gap, gpvp, gsstp, gnp, lbp, spp_all = _area_step(vp, rp, gap, gpvp, gsstp, gnp, lbp, u_m_pfc, u_sd_pfc, u_nmda_pfc, ff_4p, z_zero_sd, h_pv_drive, W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_all[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_all[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_m_buf = jnp.concatenate([ff4p_m_buf[:, 1:, :], sp4_all[:, None, :n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_all[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_all[:, None, 2 * n_l : 3 * n_l]], axis=1)
                new_carry = (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf)

                def _sel(nw, old):
                    mask = active if nw.ndim == 2 else active[:, None]
                    return jnp.where(mask, nw, old)

                out_carry = jax.tree_util.tree_map(_sel, new_carry, carry)
                syn_ev = jnp.sum(sp1_all * fo3[0], axis=-1) + jnp.sum(sp4_all * fo3[1], axis=-1) + jnp.sum(spp_all * fo3[2], axis=-1)
                return out_carry, (
                    jnp.where(active, sp1_all[:, :n_e].mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, sp4_all[:, :n_e].mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, spp_all[:, :n_e], 0.0),
                    jnp.where(active[:, 0], syn_ev, 0.0),
                    jnp.where(active, pfc_signal, jnp.float32(0.0)),
                )

            return jax.lax.scan(_step, st_in, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d_arr[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None]

        def _normalize_h(h_raw):
            ha, hb = h_raw[:, :12], h_raw[:, 12:]
            sa, sb = jnp.sum(ha, axis=-1, keepdims=True), jnp.sum(hb, axis=-1, keepdims=True)
            return jnp.concatenate([
                jnp.where(sa > 1e-6, c_target_j * ha / jnp.maximum(sa, 1e-6), 0.0),
                jnp.where(sb > 1e-6, c_target_j * hb / jnp.maximum(sb, 1e-6), 0.0),
            ], axis=-1)

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, s_lens_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len_s, stim_pos, slot_k = s_xs
                u_stim = drv_l[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[22]
                h_raw = jnp.exp(-0.5 * ((z_sl - theta_h_j) / sigma_h_j) ** 2) * (z_sl > 0.15)
                h_pre = _normalize_h(h_raw)
                pred_raw = is_stim_f * jnp.einsum("scr,sr->sc", W_p, h_pre)
                pred_ab = jnp.clip(pred_raw, 0.0, 1.5)
                b1_gate = jnp.where(use_b1_i == 1, is_stim_f, jnp.float32(0.0))
                h_e_drv = b1_gate * g_h_pfc_e * jnp.einsum("sr,sre->se", h_pre, W_h_e)
                h_pv_drv = b1_gate * g_h_pfc_pv * jnp.einsum("sr,srp->sp", h_pre, W_h_pv)
                st_out, (sp1_m, sp4_m, spp_e, syn_ev_hist, pfc_sig_hist) = _run_slot(st, u_slot, pred_ab, h_e_drv, h_pv_drv, is_stim_f, s_len_s, slot_k)
                mask = (t_arange < s_len_s[None, :]).astype(jnp.float32)
                dur = jnp.maximum(s_len_s.astype(jnp.float32), 1.0)
                r_slot = jnp.sum(pfc_sig_hist * mask[:, :, None], axis=0) / dur[:, None]
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(is_stim_f > 0.5, jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                v1_hz = jnp.sum(sp1_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                v4_hz = jnp.sum(sp4_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                pfc_e_neurons_hz = jnp.sum(spp_e * mask[:, :, None], axis=0) * (1000.0 / (dur[:, None] * jnp.float32(dt_ms)))
                syn_ev_slot = jnp.sum(syn_ev_hist, axis=0)
                return (st_out, W_p_new), (v1_hz, v4_hz, pfc_e_neurons_hz, h_pre, pred_raw, syn_ev_slot)

            (st, W_p), slot_outs = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, s_lens_s.T, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[21]) * iti_decay_std
            z_new = st[22] * iti_decay_z
            st = (
                *st[:21], x_new, z_new,
                jnp.zeros_like(st[23]), jnp.zeros_like(st[24]),
                jnp.zeros_like(st[25]), jnp.zeros_like(st[26]),
                jnp.zeros_like(st[27]), jnp.zeros_like(st[28]),
            )
            return (st, W_p), slot_outs

        _, outs = jax.lax.scan(_trial_step, (state_in, W_pred_init), (seq_arr, slot_len_arr, jnp.arange(seq_arr.shape[0])))
        return tuple(jnp.moveaxis(a, 2, 0) for a in outs)

    m1_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"), lo_prob=0.80)
        for s in seeds
    ]
    m2_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"), lo_prob=0.80)
        for s in seeds
    ]
    for seqs in m1_st + m2_st:
        assert_omission_free(seqs)

    n_trials = n_hab + n_main

    def _encode(st_list: list[list[tuple[str, str, str, str]]]) -> np.ndarray:
        arr = np.zeros((n_trials, S, 4), dtype=np.int32)
        for si in range(S):
            for ti in range(n_trials):
                for pi in range(4):
                    arr[ti, si, pi] = 0 if st_list[si][ti][pi] == "A" else 1
        return arr

    seq_m1 = jnp.asarray(_encode(m1_st))
    seq_m2 = jnp.asarray(_encode(m2_st))

    def _build_slot_lens(jit_ms: float, seed_off: int) -> jnp.ndarray:
        base = np.tile(np.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=np.int32), (n_trials, S, 1))
        if jit_ms <= 0.0:
            return jnp.asarray(base)
        j_steps = int(round(jit_ms / dt_ms))
        rng = np.random.default_rng(77000 + seed_off)
        delta = rng.integers(-j_steps, j_steps + 1, size=(n_trials, S, 9), dtype=np.int32)
        delta[:, :, 0] = 0
        delta[:, :, 8] = 0
        return jnp.asarray(np.clip(base + delta, 100, t_max))

    arms: dict[str, Any] = {"A0B0": {}}
    for jit_ms in jitter_ms_list:
        jit_k = f"jitter_{int(round(jit_ms))}ms"
        c_p2 = p2["grid"]["intermediate"][jit_k]
        h_p4 = float(c_p2["heldout_trial_decoding"]["h_pre_24"]["pos4_acc_2fold"]["mean"])
        p_p4 = float(c_p2["heldout_trial_decoding"]["PFC_E_72"]["pos4_acc_2fold"]["mean"])
        c_p2_copy = dict(c_p2)
        c_p2_copy["fano_mi_pos4_retention_ratio"] = float(
            fano_mi_lower_bound_bits(p_p4, 4) / max(fano_mi_lower_bound_bits(h_p4, 4), 1e-12)
        )
        c_p2_copy["asymmetry_aaab_minus_aaaa_go_hz"] = _paired_diff_ci(
            c_p2["PFC"]["AAAB_p4_minus_p3_GO_hz"]["per_seed"],
            c_p2["PFC"]["AAAA_p4_minus_p3_GO_hz"]["per_seed"],
        )
        arms["A0B0"][jit_k] = c_p2_copy

    new_arm_specs = (
        ("A1B0", 0.25, 0),
        ("A0B1", 10.0, 1),
        ("A1B1", 0.25, 1),
    )

    for arm_name, iti_tau, use_b1 in new_arm_specs:
        arms[arm_name] = {}
        for jit_ms in jitter_ms_list:
            jit_k = f"jitter_{int(round(jit_ms))}ms"
            o1 = _run_p3_block(
                init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m1, _build_slot_lens(jit_ms, 100),
                jnp.float32(iti_tau), jnp.int32(use_b1), drv_lut, drv_d, conn_3, conn_x, fanout_3, jax.random.PRNGKey(94000 + 10000),
            )
            o2 = _run_p3_block(
                init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m2, _build_slot_lens(jit_ms, 200),
                jnp.float32(iti_tau), jnp.int32(use_b1), drv_lut, drv_d, conn_3, conn_x, fanout_3, jax.random.PRNGKey(94000 + 20000),
            )
            v1_1, v4_1, pfc_n1, h1, praw1, syn1 = [np.asarray(x, dtype=np.float32) for x in o1]
            v1_2, v4_2, pfc_n2, h2, praw2, syn2 = [np.asarray(x, dtype=np.float32) for x in o2]
            pfc_1, pfc_2 = np.mean(pfc_n1, axis=-1), np.mean(pfc_n2, axis=-1)

            p3_aaaa_pfc, p4_aaaa_pfc, go_aaaa_pfc, p4_aaab_pfc, go_aaab_pfc, asym_pfc = [], [], [], [], [], []
            mean_v1, mean_v4, mean_pfc, syn_per_trial = [], [], [], []
            dh_pos4, dh_conf34, dh_p3p4, dp_pos4, dp_conf34, dp_p3p4 = [], [], [], [], [], []

            for si in range(S):
                q1 = ["".join(sq) for sq in m1_st[si][n_hab:]]
                q2 = ["".join(sq) for sq in m2_st[si][n_hab:]]
                m1_a, m2_a = np.array([q == "AAAA" for q in q1]), np.array([q == "AAAA" for q in q2])
                m1_b, m2_b = np.array([q == "AAAB" for q in q1]), np.array([q == "AAAB" for q in q2])

                p3_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 5][m2_a])))
                p4_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a])))
                ga = float(np.mean(pfc_1[si, n_hab:, 7][m1_a] - pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a] - pfc_2[si, n_hab:, 5][m2_a]))
                p4_aaab_pfc.append(float(np.mean(pfc_2[si, n_hab:, 7][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b])))
                gb = float(np.mean(pfc_2[si, n_hab:, 7][m2_b] - pfc_2[si, n_hab:, 5][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b] - pfc_1[si, n_hab:, 5][m1_b]))
                go_aaaa_pfc.append(ga)
                go_aaab_pfc.append(gb)
                asym_pfc.append(gb - ga)

                mean_v1.append(float(np.mean(v1_1[si, n_hab:, 7])))
                mean_v4.append(float(np.mean(v4_1[si, n_hab:, 7])))
                mean_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7])))
                syn_per_trial.append(float(0.5 * (np.mean(np.sum(syn1[si, n_hab:], axis=-1)) + np.mean(np.sum(syn2[si, n_hab:], axis=-1)))))

                dh = _eval_trial_blocked_decoding(h2[si, n_hab:], q2)
                dp = _eval_trial_blocked_decoding(pfc_n2[si, n_hab:], q2)
                dh_pos4.append(dh["pos4_acc_2fold"])
                dh_conf34.append(dh["p3_p4_confusion_2fold"])
                dh_p3p4.append(dh["aaaa_p3_vs_p4_acc_2fold"])
                dp_pos4.append(dp["pos4_acc_2fold"])
                dp_conf34.append(dp["p3_p4_confusion_2fold"])
                dp_p3p4.append(dp["aaaa_p3_vs_p4_acc_2fold"])

            fano_ret = float(
                fano_mi_lower_bound_bits(float(np.mean(dp_pos4)), 4)
                / max(fano_mi_lower_bound_bits(float(np.mean(dh_pos4)), 4), 1e-12)
            )
            cell = {
                "arm": arm_name,
                "jitter_ms": float(jit_ms),
                "physiological_p4_rates_hz": {"V1_E": float(np.mean(mean_v1)), "V4_E": float(np.mean(mean_v4)), "PFC_E": float(np.mean(mean_pfc))},
                "realized_synaptic_events_per_trial": _stats_with_ci(syn_per_trial),
                "p3_PFC_E_AAAA_M1_minus_M2_hz": _stats_with_ci(p3_aaaa_pfc),
                "PFC": {
                    "AAAA_p4_only_hz": _stats_with_ci(p4_aaaa_pfc),
                    "AAAA_p4_minus_p3_GO_hz": _stats_with_ci(go_aaaa_pfc),
                    "AAAB_p4_only_hz": _stats_with_ci(p4_aaab_pfc),
                    "AAAB_p4_minus_p3_GO_hz": _stats_with_ci(go_aaab_pfc),
                },
                "asymmetry_aaab_minus_aaaa_go_hz": _stats_with_ci(asym_pfc),
                "heldout_trial_decoding": {
                    "h_pre_24": {
                        "pos4_acc_2fold": _stats_with_ci(dh_pos4),
                        "p3_p4_confusion_2fold": _stats_with_ci(dh_conf34),
                        "aaaa_p3_vs_p4_acc_2fold": _stats_with_ci(dh_p3p4),
                    },
                    "PFC_E_72": {
                        "pos4_acc_2fold": _stats_with_ci(dp_pos4),
                        "p3_p4_confusion_2fold": _stats_with_ci(dp_conf34),
                        "aaaa_p3_vs_p4_acc_2fold": _stats_with_ci(dp_p3p4),
                    },
                },
                "fano_mi_pos4_retention_ratio": fano_ret,
            }
            arms[arm_name][jit_k] = cell
            print(
                f"  [P3 {arm_name} {jit_k:10s}] PFC={cell['physiological_p4_rates_hz']['PFC_E']:.2f} "
                f"syn={cell['realized_synaptic_events_per_trial']['mean']:.0f} | "
                f"p3_int={cell['p3_PFC_E_AAAA_M1_minus_M2_hz']['mean']:+.2f} "
                f"AAAA_GO={cell['PFC']['AAAA_p4_minus_p3_GO_hz']['mean']:+.2f} "
                f"h_conf={cell['heldout_trial_decoding']['h_pre_24']['p3_p4_confusion_2fold']['mean']:.3f} "
                f"PFC_pos4={cell['heldout_trial_decoding']['PFC_E_72']['pos4_acc_2fold']['mean']:.3f} "
                f"PFC_p3v4={cell['heldout_trial_decoding']['PFC_E_72']['aaaa_p3_vs_p4_acc_2fold']['mean']:.3f}",
                flush=True,
            )

    def _extract_vec(arm_k: str, metric: str, jit_k: str = "jitter_0ms") -> list[float]:
        c = arms[arm_k][jit_k]
        if metric == "h_pre_p3_p4_confusion":
            return c["heldout_trial_decoding"]["h_pre_24"]["p3_p4_confusion_2fold"]["per_seed"]
        if metric == "p3_interference_hz":
            return c["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"]
        if metric == "aaaa_go_hz":
            return c["PFC"]["AAAA_p4_minus_p3_GO_hz"]["per_seed"]
        if metric == "asymmetry_hz":
            return c["asymmetry_aaab_minus_aaaa_go_hz"]["per_seed"]
        if metric == "pfc_pos4_acc":
            return c["heldout_trial_decoding"]["PFC_E_72"]["pos4_acc_2fold"]["per_seed"]
        if metric == "pfc_p3v4_acc":
            return c["heldout_trial_decoding"]["PFC_E_72"]["aaaa_p3_vs_p4_acc_2fold"]["per_seed"]
        raise ValueError(metric)

    def _build_factorial(sl: slice | None = None) -> dict[str, Any]:
        metrics = ("h_pre_p3_p4_confusion", "p3_interference_hz", "aaaa_go_hz", "asymmetry_hz", "pfc_pos4_acc", "pfc_p3v4_acc")
        main_a, main_b, inter_ab, a1b1_vs_a0b0 = {}, {}, {}, {}
        for m in metrics:
            v00 = _extract_vec("A0B0", m)[sl] if sl is not None else _extract_vec("A0B0", m)
            v10 = _extract_vec("A1B0", m)[sl] if sl is not None else _extract_vec("A1B0", m)
            v01 = _extract_vec("A0B1", m)[sl] if sl is not None else _extract_vec("A0B1", m)
            v11 = _extract_vec("A1B1", m)[sl] if sl is not None else _extract_vec("A1B1", m)
            ma = [0.5 * ((a - b) + (c - d)) for a, b, c, d in zip(v10, v00, v11, v01)]
            mb = [0.5 * ((a - b) + (c - d)) for a, b, c, d in zip(v01, v00, v11, v10)]
            ix = [(a - b) - (c - d) for a, b, c, d in zip(v11, v10, v01, v00)]
            main_a[m] = _stats_with_ci(ma)
            main_b[m] = _stats_with_ci(mb)
            inter_ab[m] = _stats_with_ci(ix)
            a1b1_vs_a0b0[m] = _paired_diff_ci(v11, v00)
        syn00 = arms["A0B0"]["jitter_0ms"]["realized_synaptic_events_per_trial"]["per_seed"]
        if sl is not None:
            syn00 = syn00[sl]
        rel_cost = {}
        for ak in ("A1B0", "A0B1", "A1B1"):
            sk = arms[ak]["jitter_0ms"]["realized_synaptic_events_per_trial"]["per_seed"]
            if sl is not None:
                sk = sk[sl]
            rel_cost[ak] = _stats_with_ci([(a - b) / max(abs(b), 1e-9) for a, b in zip(sk, syn00)])
        return {
            "main_A": main_a,
            "main_B": main_b,
            "interaction_AB": inter_ab,
            "A1B1_minus_A0B0": a1b1_vs_a0b0,
            "syn_event_cost_rel_vs_A0B0": rel_cost,
        }

    pooled = _build_factorial(None)
    split_p1 = _build_factorial(slice(0, 4))
    split_fresh = _build_factorial(slice(4, 8))
    verdict = _evaluate_p3_verdict(pooled, {k: arms[k]["jitter_0ms"] for k in ("A0B0", "A1B0", "A0B1", "A1B1")})

    return {
        "schema_version": "fixation_glo_p3_bottleneck_dissection_v1",
        "jaxfne_version": jaxfne.__version__,
        "a0b0_reused_from": "results/fixation_boat/fixation_glo_p2_multiscale_rf_v1.json",
        "seeds": seeds,
        "inferential_scope": "exploratory_2x2_bottleneck_dissection_8_dev_seeds_2018_2021_vs_2022_2025",
        "dt_ms": float(dt_ms),
        "n_hab": n_hab,
        "n_main": n_main,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "p3_bottleneck_executed": True,
        "runtime_s": float(time.perf_counter() - t0),
        "arms": arms,
        "factorial_pooled_8seeds": pooled,
        "factorial_p1_exploratory_2018_2021": split_p1,
        "factorial_fresh_dev_2022_2025": split_fresh,
        "decision_verdict": verdict,
    }
