"""Bounded dt=0.25 ms convergence & AAAA/AAAB full-slot mechanistic decomposition for Fixation-GLO."""
from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.fixation_boat.glo_dt_invariant_qualification import (
    AREAS,
    DEV_SEEDS_4,
    _summarize_seed_deltas,
    eval_wx_invariant_arm,
    phi_step_avg,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt, guard_seed
from jomission.paradigm.glo_protocols import assert_omission_free, generate_glo_block_sequences

SLOT_NAMES = ("d0", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4")


def _extract_val(x: Any) -> float:
    return float(x["mean"]) if isinstance(x, dict) else float(x)


def compute_dt_convergence_table(
    by_dt_2_1_05: dict[str, Any],
    arm_025: dict[str, Any],
) -> dict[str, Any]:
    """Quantify convergence across dt = 2.0, 1.0, 0.5, 0.25 ms without parameter retuning."""
    by_dt = {
        "dt_2.0ms": by_dt_2_1_05["dt_2.0ms"],
        "dt_1.0ms": by_dt_2_1_05["dt_1.0ms"],
        "dt_0.5ms": by_dt_2_1_05["dt_0.5ms"],
        "dt_0.25ms": arm_025,
    }
    dts = ("dt_2.0ms", "dt_1.0ms", "dt_0.5ms", "dt_0.25ms")

    def _series_metrics(vals: list[float]) -> dict[str, Any]:
        v2, v1, v05, v025 = vals
        rel_2_1 = (v1 - v2) / abs(v2) if abs(v2) > 1e-9 else None
        rel_1_05 = (v05 - v1) / abs(v1) if abs(v1) > 1e-9 else None
        rel_05_025 = (v025 - v05) / abs(v05) if abs(v05) > 1e-9 else None
        d1 = abs(v05 - v1)
        d2 = abs(v025 - v05)
        conv_ratio = (d2 / d1) if d1 > 1e-9 else None
        return {
            "values": {"dt_2.0": v2, "dt_1.0": v1, "dt_0.5": v05, "dt_0.25": v025},
            "rel_change_2.0_to_1.0": rel_2_1,
            "rel_change_1.0_to_0.5": rel_1_05,
            "rel_change_0.5_to_0.25": rel_05_025,
            "step_contraction_ratio_025_05_over_05_1": conv_ratio,
        }

    go_conv = {
        ar: _series_metrics([_extract_val(by_dt[k]["areas"][ar]["E_GO_hz"]) for k in dts])
        for ar in ("PFC", "V4", "V1")
    }
    xg_conv = {
        ar: _series_metrics([_extract_val(by_dt[k]["areas"][ar]["XG_minus_G_GO_hz"]) for k in dts])
        for ar in ("PFC", "V4", "V1")
    }
    rate_conv = {
        rk: _series_metrics([float(by_dt[k]["mean_rates_hz"][rk]) for k in dts])
        for rk in ("V1_E", "V4_E", "PFC_E", "V1_PV", "V4_PV", "PFC_PV")
    }
    return {
        "dt_0.25ms": arm_025,
        "E_GO_hz_convergence": go_conv,
        "XG_minus_G_GO_hz_convergence": xg_conv,
        "mean_rates_hz_convergence": rate_conv,
    }


def _simulate_full_slot_traces(
    streams_per_seed: list[list[tuple[str, str, str, str]]],
    protocol_name: str,
    *,
    seeds: list[int],
    dt_ms: float = 1.0,
    pfc_readout_mode: str = "spiking_v4_m_invariant",
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
    plastic: bool = True,
    noise_seed_offset: int = 0,
) -> dict[str, Any]:
    """Run repaired 3-area network and return per-slot (9 slots: d0..d4) rates, laminar E, and internal states."""
    for s in seeds:
        guard_seed(s)
    for seqs in streams_per_seed:
        assert_omission_free(seqs)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    drives = build_lgn_drive_dt(protocol_name, dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    t_max = max(t_p, t_d)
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
    u_pfc_m_gain = jnp.float32(0.014 * inv_1m_ampa)
    u_err_gain = jnp.float32(1.0 * inv_1m_ampa)
    u_nmda_gain = jnp.float32(0.15 * inv_1m_nmda)

    p_bg_sub = jnp.float32((dt_ms * 0.06) / 3.0)
    ref_steps = int(round(2.0 / dt_ms))
    tau_read_ms = 40.0
    dec_read = jnp.float32(math.exp(-dt_ms / tau_read_ms))
    one_m_dec_read = jnp.float32(1.0 - math.exp(-dt_ms / tau_read_ms))
    inst_hz_scale = jnp.float32(1000.0 / (dt_ms * float(half_l)))
    r_base = jnp.float32(r_base_hz)
    r_scale = jnp.float32(r_scale_hz)

    tau_slow_np = np.tile(np.linspace(2.2, 2.8, n_trace // 2), 2)
    tau_slow = jnp.asarray(tau_slow_np, dtype=jnp.float32)
    dec_slow = jnp.exp(-dt_s / tau_slow)
    theta_h = jnp.asarray(np.tile(np.linspace(0.20, 0.88, n_trace // 2), 2)[None, :], dtype=jnp.float32)
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z = jnp.asarray(np.exp(-2.000 / tau_slow_np)[None, :], dtype=jnp.float32)

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((n_e, n_e)) < 0.14) * rng.uniform(0.014, 0.028, size=(n_e, n_e))
            wee[:n_l, n_l : 2 * n_l] *= 1.5
            wee[n_l : 2 * n_l, 2 * n_l :] *= 1.4
            w_ee_all[ai].append(wee.astype(np.float32))
            w_epv_all[ai].append(((rng.random((n_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_e, n_pv))).astype(np.float32))
            w_esst_all[ai].append(((rng.random((n_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_e, n_sst))).astype(np.float32))
            w_pve_all[ai].append(((rng.random((n_pv, n_e)) < 0.30) * rng.uniform(0.10, 0.20, size=(n_pv, n_e))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((n_sst, n_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_e))).astype(np.float32))
        w_ff14.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_ff4p.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * n_l)).astype(np.float32))
        mm = (rng.random(2 * n_l) < 0.30).astype(np.float32)
        w_err_pfc.append((mm[None, :] * rng.uniform(0.09, 0.15, size=(2, 2 * n_l))).astype(np.float32))
        w_fbp4.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        w_fb41.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        wt = np.zeros((2, n_trace), dtype=np.float32)
        wt[0, :12] = rng.uniform(0.85, 1.15, size=12)
        wt[1, 12:] = rng.uniform(0.85, 1.15, size=12)
        w_tr.append(wt)

    conn_3 = tuple(jnp.stack([jnp.asarray(np.stack(arr[ai])) for ai in range(3)], axis=0) for arr in (w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all))
    conn_x = tuple(jnp.asarray(np.stack(x)) for x in (w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr))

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

    state = (
        *_init_area(), *_init_area(), *_init_area(),
        jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, n_trace), dtype=jnp.float32),
        jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32), jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
    )

    n_trials = len(streams_per_seed[0])
    seq_idx = np.zeros((n_trials, S, 4), dtype=np.int32)
    for si in range(S):
        for ti in range(n_trials):
            for pi in range(4):
                seq_idx[ti, si, pi] = 0 if streams_per_seed[si][ti][pi] == "A" else 1

    drv_lut = jnp.stack([
        jnp.asarray(np.pad(drives["A"], ((0, t_max - t_p), (0, 0)))),
        jnp.asarray(np.pad(drives["B"], ((0, t_max - t_p), (0, 0)))),
    ], axis=0)
    drv_d = jnp.asarray(np.pad(drives["D"], ((0, t_max - t_d), (0, 0))))

    @jax.jit
    def _run_full(init_state, W_pred_init, seq_arr, drv_l, drv_d_arr, plastic_f, conn3, connx, key_base):
        W_ee_all, W_epv_all, W_esst_all, W_pve_all, W_sste_all = conn3
        W_ff_v1_v4, W_ff_v4_pfc, W_v1_pfc_nmda, W_err_pfc, W_fb_pfc_v4, W_fb_v4_v1, W_v1_trace = connx

        def _area_step(v, ref, ga, gpv, gsst, gn, loc_buf, u_m_cont, u_sd_cont, u_nmda_cont, imp_m_sp, imp_sd_sp, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg):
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
            u_ampa = jnp.zeros_like(ga_start).at[:, :n_l].set(u_m_cont).at[:, n_l:n_e].set(u_sd_cont)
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
            return v, ref, ga_start * dec_ampa + u_ampa * (1.0 - dec_ampa), gpv_start * dec_pv, gsst_start * dec_sst, gn * dec_nmda + u_nmda * (1.0 - dec_nmda), loc_buf_next, sp_all[:, :n_e], sp_all[:, n_e : n_e + n_pv], sp_all[:, n_e + n_pv :]

        def _run_slot(state_in, u_ab_slot, pred_ab, is_stim_f, s_len, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf) = carry
                u_ab, t_idx = xs
                active = t_idx < s_len
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                a_std = (1.0 / 0.65) + 1.225 * u_ab
                x_inf = (1.0 / 0.65) / a_std
                x_std = jnp.clip(x_inf + (x_std - x_inf) * jnp.exp(-a_std * dt_s), 0.20, 1.0)
                eff_ab = u_ab * x_std
                u_v1_m = jnp.concatenate([jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                z_zero_sd, z_zero_m = jnp.zeros((S, 2 * n_l), dtype=jnp.float32), jnp.zeros((S, n_l), dtype=jnp.float32)
                v1, r1, ga1, gpv1, gsst1, gn1, lb1, sp1_e, sp1_pv, sp1_sst = _area_step(v1, r1, ga1, gpv1, gsst1, gn1, lb1, u_v1_m, z_zero_sd, z_zero_sd, z_zero_m, fb_v4_v1, W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1)
                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                u_v4_m = jnp.concatenate([jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, lb4, sp4_e, sp4_pv, sp4_sst = _area_step(v4, r4, ga4, gpv4, gsst4, gn4, lb4, u_v4_m, z_zero_sd, z_zero_sd, ff_14, fb_pfc_v4, W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4)
                v4_s_delayed, v4_m_delayed = ff4p_buf[:, 0, :], ff4p_m_buf[:, 0, :]
                v4_m_inst_hz = jnp.stack([v4_m_delayed[:, :half_l].sum(axis=1), v4_m_delayed[:, half_l:].sum(axis=1)], axis=1) * inst_hz_scale
                r_v4_hz = dec_read * r_v4_hz + one_m_dec_read * v4_m_inst_hz
                r_v4_norm = jnp.clip(jnp.maximum(0.0, r_v4_hz - r_base) / r_scale, 0.0, 2.0)
                if pfc_readout_mode == "u_ab_direct_invariant":
                    pfc_signal, nmda_sig = u_ab, eff_ab
                    u_pfc_m = jnp.concatenate([jnp.broadcast_to(u_pfc_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_pfc_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                else:
                    pfc_signal, nmda_sig = r_v4_norm, r_v4_norm
                    u_pfc_m = z_zero_m
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", pfc_signal, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, pfc_signal - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                u_err_pfc = u_err_gain * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                u_nmda_pfc = u_nmda_gain * jnp.einsum("si,sij->sj", nmda_sig, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, lbp, spp_e, spp_pv, spp_sst = _area_step(vp, rp, gap, gpvp, gsstp, gnp, lbp, u_pfc_m, u_err_pfc, u_nmda_pfc, ff_4p, z_zero_sd, W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_m_buf = jnp.concatenate([ff4p_m_buf[:, 1:, :], sp4_e[:, None, :n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                new_carry = (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf)
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(active, nw, old), new_carry, carry)
                sp_tuple = (sp1_e, sp1_pv, sp1_sst, sp4_e, sp4_pv, sp4_sst, spp_e, spp_pv, spp_sst)
                sp_out = tuple(jnp.where(active, arr, jnp.float32(0.0)) for arr in sp_tuple)
                return out_carry, (
                    sp_out,
                    jnp.where(active, pfc_signal, jnp.float32(0.0)),
                    jnp.where(active, err_ab, jnp.float32(0.0)),
                    jnp.where(active, x_std, jnp.float32(0.0)),
                    jnp.where(active, z_slow, jnp.float32(0.0)),
                )

            return jax.lax.scan(_step, state_in, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d_arr[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_len = jnp.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=jnp.int32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None, None]

        def _slot_mean_hz(arr, s_len):
            return jnp.sum(arr * (t_arange < s_len), axis=0) * (1000.0 / (jnp.maximum(s_len.astype(jnp.float32), 1.0) * jnp.float32(dt_ms)))

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len, stim_pos, slot_k = s_xs
                u_stim = drv_l[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[22]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / 0.040) ** 2) * (z_sl > 0.15)
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_out, pfc_sig_hist, err_hist, x_std_hist, z_slow_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len, slot_k)
                dur = jnp.maximum(s_len.astype(jnp.float32), 1.0)
                r_slot = jnp.sum(pfc_sig_hist * (t_arange < s_len), axis=0) / dur
                err_slot = jnp.sum(err_hist * (t_arange < s_len), axis=0) / dur
                x_slot = jnp.sum(x_std_hist * (t_arange < s_len), axis=0) / dur
                z_slot_mean = jnp.mean(jnp.sum(z_slow_hist * (t_arange < s_len), axis=0) / dur, axis=-1)
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where((plastic_f > 0.5) & (is_stim_f > 0.5), jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                # Area E (G, S, D), PV, SST mean Hz per slot
                v1_e_hz = _slot_mean_hz(sp_out[0], s_len)
                v4_e_hz = _slot_mean_hz(sp_out[3], s_len)
                pfc_e_hz = _slot_mean_hz(sp_out[6], s_len)
                rates_summary = jnp.stack([
                    v1_e_hz.mean(axis=-1), v1_e_hz[:, :n_l].mean(axis=-1), v1_e_hz[:, n_l : 2 * n_l].mean(axis=-1), v1_e_hz[:, 2 * n_l :].mean(axis=-1),
                    _slot_mean_hz(sp_out[1], s_len).mean(axis=-1), _slot_mean_hz(sp_out[2], s_len).mean(axis=-1),
                    v4_e_hz.mean(axis=-1), v4_e_hz[:, :n_l].mean(axis=-1), v4_e_hz[:, n_l : 2 * n_l].mean(axis=-1), v4_e_hz[:, 2 * n_l :].mean(axis=-1),
                    _slot_mean_hz(sp_out[4], s_len).mean(axis=-1), _slot_mean_hz(sp_out[5], s_len).mean(axis=-1),
                    pfc_e_hz.mean(axis=-1), pfc_e_hz[:, :n_l].mean(axis=-1), pfc_e_hz[:, n_l : 2 * n_l].mean(axis=-1), pfc_e_hz[:, 2 * n_l :].mean(axis=-1),
                    _slot_mean_hz(sp_out[7], s_len).mean(axis=-1), _slot_mean_hz(sp_out[8], s_len).mean(axis=-1),
                ], axis=-1)  # [S, 18]
                return (st_out, W_p_new), (rates_summary, r_slot, pred_ab, err_slot, x_slot, z_slot_mean)

            (st, W_p), slot_outs = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_len, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[21]) * iti_decay_std
            z_new = st[22] * iti_decay_z
            st = (
                *st[:21], x_new, z_new,
                jnp.zeros_like(st[23]), jnp.zeros_like(st[24]),
                jnp.zeros_like(st[25]), jnp.zeros_like(st[26]),
                jnp.zeros_like(st[27]), jnp.zeros_like(st[28]),
            )
            return (st, W_p), slot_outs

        _, outs = jax.lax.scan(_trial_step, (init_state, W_pred_init), (seq_arr, jnp.arange(seq_arr.shape[0])))
        # Each array has shape [n_trials, 9, S, ...] -> transpose to [S, n_trials, 9, ...]
        return tuple(jnp.moveaxis(a, 2, 0) for a in outs)

    outs = _run_full(
        state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), jnp.asarray(seq_idx), drv_lut, drv_d,
        jnp.float32(1.0 if plastic else 0.0), conn_3, conn_x, jax.random.PRNGKey(94000 + int(noise_seed_offset)),
    )
    arrs = [np.asarray(a, dtype=np.float32) for a in outs]
    return {
        "sequences": [["".join(sq) for sq in seqs] for seqs in streams_per_seed],
        "rates_18": arrs[0],      # [S, T, 9, 18]
        "r_slot_ab": arrs[1],     # [S, T, 9, 2]
        "pred_ab": arrs[2],       # [S, T, 9, 2]
        "err_ab": arrs[3],        # [S, T, 9, 2]
        "x_std": arrs[4],         # [S, T, 9, 2]
        "z_slow_mean": arrs[5],   # [S, T, 9]
    }


def eval_m1_m2_full_slot_decomposition(
    seeds: list[int] | None = None,
    *,
    dt_ms: float = 1.0,
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
    n_hab: int = 40,
    n_main: int = 60,
) -> dict[str, Any]:
    """Decompose M1 vs M2 across all 9 slots (d0..d4), states, and prior-trial history."""
    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_4) if seeds is None else list(seeds)
    S = len(seeds)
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

    rate_cols = (
        "V1_E", "V1_E_G", "V1_E_S", "V1_E_D", "V1_PV", "V1_SST",
        "V4_E", "V4_E_G", "V4_E_S", "V4_E_D", "V4_PV", "V4_SST",
        "PFC_E", "PFC_E_G", "PFC_E_S", "PFC_E_D", "PFC_PV", "PFC_SST",
    )

    def _run_arm(mode_name: str, plastic: bool) -> dict[str, Any]:
        r1 = _simulate_full_slot_traces(
            m1_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
            pfc_readout_mode=mode_name, r_base_hz=r_base_hz, r_scale_hz=r_scale_hz,
            plastic=plastic, noise_seed_offset=10000,
        )
        r2 = _simulate_full_slot_traces(
            m2_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
            pfc_readout_mode=mode_name, r_base_hz=r_base_hz, r_scale_hz=r_scale_hz,
            plastic=plastic, noise_seed_offset=20000,
        )

        def _slot_profile(sim: dict[str, Any], seq_target: str, prev_filter: str | None = None) -> dict[str, Any]:
            per_slot: dict[str, Any] = {}
            for slot_i, slot_nm in enumerate(SLOT_NAMES):
                r18_seed = []
                st_seed = {k: [] for k in ("r_chA", "r_chB", "pred_chA", "pred_chB", "err_chA", "err_chB", "x_std_A", "x_std_B", "z_slow_mean")}
                for si in range(S):
                    qs_full = sim["sequences"][si]
                    qs = qs_full[n_hab : n_hab + n_main]
                    prev_qs = qs_full[n_hab - 1 : n_hab + n_main - 1]
                    msk = np.array([q == seq_target for q in qs])
                    if prev_filter is not None:
                        msk = msk & np.array([p == prev_filter for p in prev_qs])
                    if not np.any(msk):
                        continue
                    r18_seed.append(np.mean(sim["rates_18"][si, n_hab:, slot_i, :][msk], axis=0))
                    st_seed["r_chA"].append(float(np.mean(sim["r_slot_ab"][si, n_hab:, slot_i, 0][msk])))
                    st_seed["r_chB"].append(float(np.mean(sim["r_slot_ab"][si, n_hab:, slot_i, 1][msk])))
                    st_seed["pred_chA"].append(float(np.mean(sim["pred_ab"][si, n_hab:, slot_i, 0][msk])))
                    st_seed["pred_chB"].append(float(np.mean(sim["pred_ab"][si, n_hab:, slot_i, 1][msk])))
                    st_seed["err_chA"].append(float(np.mean(sim["err_ab"][si, n_hab:, slot_i, 0][msk])))
                    st_seed["err_chB"].append(float(np.mean(sim["err_ab"][si, n_hab:, slot_i, 1][msk])))
                    st_seed["x_std_A"].append(float(np.mean(sim["x_std"][si, n_hab:, slot_i, 0][msk])))
                    st_seed["x_std_B"].append(float(np.mean(sim["x_std"][si, n_hab:, slot_i, 1][msk])))
                    st_seed["z_slow_mean"].append(float(np.mean(sim["z_slow_mean"][si, n_hab:, slot_i][msk])))
                r18_mean = np.mean(np.stack(r18_seed, axis=0), axis=0)
                per_slot[slot_nm] = {
                    "rates_hz": {col: float(r18_mean[ci]) for ci, col in enumerate(rate_cols)},
                    "states": {k: float(np.mean(v)) for k, v in st_seed.items()},
                }
            return per_slot

        def _slot_contrast(sim_dev: dict[str, Any], seq_dev: str, sim_std: dict[str, Any], seq_std: str, prev_filter: str | None = None) -> dict[str, Any]:
            out_slots: dict[str, Any] = {}
            for slot_i, slot_nm in enumerate(SLOT_NAMES):
                slot_dict: dict[str, Any] = {}
                for ci, col in enumerate(("V1_E", "V4_E", "PFC_E", "V1_PV", "V4_PV", "PFC_PV", "V1_SST", "V4_SST", "PFC_SST")):
                    col_idx = rate_cols.index(col)
                    deltas = []
                    for si in range(S):
                        qd = sim_dev["sequences"][si][n_hab : n_hab + n_main]
                        qs = sim_std["sequences"][si][n_hab : n_hab + n_main]
                        pd = sim_dev["sequences"][si][n_hab - 1 : n_hab + n_main - 1]
                        ps = sim_std["sequences"][si][n_hab - 1 : n_hab + n_main - 1]
                        md = np.array([q == seq_dev for q in qd])
                        ms = np.array([q == seq_std for q in qs])
                        if prev_filter is not None:
                            md = md & np.array([p == prev_filter for p in pd])
                            ms = ms & np.array([p == prev_filter for p in ps])
                        if np.any(md) and np.any(ms):
                            deltas.append(float(np.mean(sim_dev["rates_18"][si, n_hab:, slot_i, col_idx][md]) - np.mean(sim_std["rates_18"][si, n_hab:, slot_i, col_idx][ms])))
                    slot_dict[col] = _summarize_seed_deltas(deltas)
                out_slots[slot_nm] = slot_dict
            return out_slots

        prof = {
            "M1_AAAB_std": _slot_profile(r1, "AAAB"),
            "M1_AAAA_dev": _slot_profile(r1, "AAAA"),
            "M2_AAAA_std": _slot_profile(r2, "AAAA"),
            "M2_AAAB_dev": _slot_profile(r2, "AAAB"),
        }
        contrasts = {
            "AAAA_M1dev_minus_M2std_by_slot": _slot_contrast(r1, "AAAA", r2, "AAAA"),
            "AAAB_M2dev_minus_M1std_by_slot": _slot_contrast(r2, "AAAB", r1, "AAAB"),
            "AAAA_prev_AAAB_matched_by_slot": _slot_contrast(r1, "AAAA", r2, "AAAA", prev_filter="AAAB"),
        }
        return {"slot_profiles": prof, "slot_contrasts": contrasts}

    sp_pl = _run_arm("spiking_v4_m_invariant", True)
    sp_st = _run_arm("spiking_v4_m_invariant", False)
    uab_pl = _run_arm("u_ab_direct_invariant", True)

    pfc_a = sp_pl["slot_contrasts"]["AAAA_M1dev_minus_M2std_by_slot"]
    pfc_b = sp_pl["slot_contrasts"]["AAAB_M2dev_minus_M1std_by_slot"]
    print(
        f"  [asymmetry dt={dt_ms}ms] AAAA PFC(d0/p1/p2/p3/d3/p4)="
        + "/".join(f"{pfc_a[s]['PFC_E']['mean']:+.2f}" for s in ("d0", "p1", "p2", "p3", "d3", "p4"))
        + " | AAAB="
        + "/".join(f"{pfc_b[s]['PFC_E']['mean']:+.2f}" for s in ("d0", "p1", "p2", "p3", "d3", "p4")),
        flush=True,
    )
    return {
        "dt_ms": float(dt_ms),
        "runtime_s": float(time.perf_counter() - t0),
        "spiking_v4_m_plastic": sp_pl,
        "spiking_v4_m_static": sp_st,
        "u_ab_direct_plastic": uab_pl,
    }
