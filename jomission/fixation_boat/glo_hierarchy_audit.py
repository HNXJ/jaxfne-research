"""Fixation-GLO P2 numerical (dt-refinement & integrator) and mechanistic (spiking V4 readout) audit.

Strictly enforces:
  - seed != 2026 (held-out seed lock)
  - assert_omission_free (OGLO firewall)
  - k_v = 0.0 (no visual-mechanical leakage)
  - Zero edits to sealed Fixation-GLO receipts.
"""
from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.paradigm.glo_protocols import (
    GLO_PROTOCOLS,
    assert_omission_free,
    generate_glo_block_sequences,
)
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates

AREAS = ("V1", "V4", "PFC")
DEV_SEEDS_2 = [2018, 2019]
_LGN_CACHE: dict[tuple[str, float], dict[str, np.ndarray]] = {}
_AUDIT_BLOCK_CACHE: dict[tuple[Any, ...], Any] = {}


def guard_seed(seed: int) -> None:
    s = int(seed)
    if s == 2026:
        raise RuntimeError("Seed 2026 strictly locked")
    if s == 1377:
        raise RuntimeError(
            "Seed 1377 strictly locked (Fixation S1-S8 held-out seed; "
            "docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)"
        )


def build_lgn_drive_dt(protocol_name: str, dt_ms: float) -> dict[str, np.ndarray]:
    """Build normalized LGN A/B/D drive envelopes at arbitrary dt_ms in {2.0, 1.0, 0.5}."""
    key = (protocol_name, float(dt_ms))
    if key in _LGN_CACHE:
        return _LGN_CACHE[key]
    cfg = GLO_PROTOCOLS[protocol_name]
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    fa = generate_grating_frames(
        bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_a_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz
    )
    fb = generate_grating_frames(
        bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_b_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz
    )
    ra = generate_lgn_rates(bank, fa)
    rb = generate_lgn_rates(bank, fb)
    ea_1ms = np.mean(np.abs(ra - bank.r_base_hz), axis=1)
    eb_1ms = np.mean(np.abs(rb - bank.r_base_hz), axis=1)
    ea_1ms /= max(float(np.mean(ea_1ms)), 1e-12)
    eb_1ms /= max(float(np.mean(eb_1ms)), 1e-12)

    n_p = int(round(cfg.p_ms / dt_ms))
    n_d = int(round(cfg.d_ms / dt_ms))
    if dt_ms >= 1.0:
        stride = int(round(dt_ms))
        ea = ea_1ms[: n_p * stride].reshape(n_p, stride).mean(axis=1)
        eb = eb_1ms[: n_p * stride].reshape(n_p, stride).mean(axis=1)
    else:
        rep = int(round(1.0 / dt_ms))
        ea = np.repeat(ea_1ms, rep)[:n_p]
        eb = np.repeat(eb_1ms, rep)[:n_p]

    out = {
        "A": np.stack([1.0 * ea, 0.15 * ea], axis=1).astype(np.float32),
        "B": np.stack([0.15 * eb, 1.0 * eb], axis=1).astype(np.float32),
        "D": np.zeros((n_d, 2), dtype=np.float32),
    }
    _LGN_CACHE[key] = out
    return out


def _get_audit_block_fn(
    S: int,
    t_p: int,
    t_d: int,
    dt_ms_val: float,
    integrator: str,
    pfc_readout_mode: str,
    n_l: int = 24,
    n_pv: int = 12,
    n_sst: int = 12,
    n_trace: int = 24,
) -> Any:
    if integrator not in ("euler", "exact_exp"):
        raise ValueError(f"Unknown integrator: {integrator!r}")
    if pfc_readout_mode not in ("u_ab_direct", "spiking_v4_readout", "spiking_v4_m_readout"):
        raise ValueError(f"Unknown pfc_readout_mode: {pfc_readout_mode!r}")
    key = (S, t_p, t_d, float(dt_ms_val), integrator, pfc_readout_mode, n_l, n_pv, n_sst, n_trace)
    if key in _AUDIT_BLOCK_CACHE:
        return _AUDIT_BLOCK_CACHE[key]

    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    steps_per_10ms = max(1, int(round(10.0 / dt_ms_val)))
    n_bins = t_p // steps_per_10ms
    t_max = max(t_p, t_d)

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
    ref_steps = int(round(2.0 / dt_ms_val))
    rate_scale = jnp.float32(1000.0 / dt_ms_val)

    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.015 * float(dt_ms_val) * float(half_l)))
    # For V4_M granular readout: mean V4_M rate during active stimulus is ~10-15 Hz (~0.010-0.015 sp/ms)
    # Subtract spontaneous baseline (~0.005 sp/ms) and scale so active A/B channel reaches ~1.0
    v4_m_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(half_l)))
    v4_m_base_sp = jnp.float32(0.005 * float(dt_ms_val) * float(half_l))

    tau_slow_np = np.tile(np.linspace(2.2, 2.8, n_trace // 2), 2)
    tau_slow = jnp.asarray(tau_slow_np, dtype=jnp.float32)
    dec_slow = jnp.exp(-dt_s / tau_slow)
    theta_h = jnp.asarray(np.tile(np.linspace(0.20, 0.88, n_trace // 2), 2)[None, :], dtype=jnp.float32)
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z = jnp.asarray(np.exp(-2.000 / tau_slow_np)[None, :], dtype=jnp.float32)

    @jax.jit
    def _run_block(
        init_state, W_pred_init, seq_idx, drv_lut, drv_d,
        plastic_f, fb_pfc_v4_f, fb_v4_v1_f,
        W_ee_all, W_epv_all, W_esst_all, W_pve_all, W_sste_all,
        W_ff_v1_v4, W_ff_v4_pfc, W_v1_pfc_nmda, W_err_pfc,
        W_fb_pfc_v4, W_fb_v4_v1, W_v1_trace, key_base,
    ):
        def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg):
            bg = (jax.random.uniform(k_bg, shape=(S, n_tot)) < p_bg).astype(jnp.float32)
            ga = ga * dec_ampa + 0.22 * bg
            ga = ga.at[:, :n_l].add(ext_m)
            ga = ga.at[:, n_l:n_e].add(ext_sd)
            gn = gn * dec_nmda
            gn = gn.at[:, n_l:n_e].add(nmda_sd)
            gpv = gpv * dec_pv
            gsst = gsst * dec_sst

            act = ref == 0
            if integrator == "euler":
                i_syn = (ga + gn) * (0.0 - v)
                i_syn = i_syn.at[:, :n_e].add((gpv + gsst) * (-80.0 - v[:, :n_e]))
                v_next = v + (-(v + 70.0) + i_syn + 10.0) * (dt_ms / tau_m)
            else:
                g_inh = jnp.zeros_like(v).at[:, :n_e].set(gpv + gsst)
                g_tot = 1.0 + ga + gn + g_inh
                v_inf = (-70.0 + 10.0 + g_inh * (-80.0)) / g_tot
                v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)

            v = jnp.where(act, v_next, -65.0)
            sp = act & (v >= -50.0)
            v = jnp.where(sp, -65.0, v)
            ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))

            sp_e = sp[:, :n_e].astype(jnp.float32)
            sp_pv = sp[:, n_e : n_e + n_pv].astype(jnp.float32)
            sp_sst = sp[:, n_e + n_pv :].astype(jnp.float32)
            ga = ga.at[:, :n_e].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
            ga = ga.at[:, n_e : n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
            ga = ga.at[:, n_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
            gpv = gpv + jnp.einsum("si,sij->sj", sp_pv, W_pve)
            gsst = gsst + jnp.einsum("si,sij->sj", sp_sst, W_sste)
            return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ff4p_m_buf,
                ) = carry
                u_ab, t_idx = xs
                active = t_idx < s_len
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                x_std = jnp.clip(x_std + (1.0 - x_std) * (dt_s / 0.65) - 0.35 * u_ab * x_std * dt_s * 3.5, 0.20, 1.0)
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(0.060 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                    jnp.broadcast_to(0.060 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                ], axis=1)
                fb_v4_v1 = fb_v4_v1_f * jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * n_l), dtype=jnp.float32),
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1,
                )

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                ext_v4_m = ff_14 + jnp.concatenate([
                    jnp.broadcast_to(0.022 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                    jnp.broadcast_to(0.022 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                ], axis=1)
                fb_pfc_v4 = fb_pfc_v4_f * jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ext_v4_m, fb_pfc_v4, jnp.zeros((S, 2 * n_l), dtype=jnp.float32),
                    W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4,
                )

                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_m_delayed = ff4p_m_buf[:, 0, :]
                if pfc_readout_mode == "spiking_v4_m_readout":
                    v4_ab_inst = jnp.maximum(0.0, jnp.stack([
                        v4_m_delayed[:, :half_l].sum(axis=1),
                        v4_m_delayed[:, half_l:].sum(axis=1),
                    ], axis=1) - v4_m_base_sp) * v4_m_rate_gain
                else:
                    v4_ab_inst = jnp.stack([
                        v4_s_delayed[:, :half_l].sum(axis=1),
                        v4_s_delayed[:, half_l:].sum(axis=1),
                    ], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (1.0 - dec_v4_read) * v4_ab_inst

                pfc_signal = u_ab if pfc_readout_mode == "u_ab_direct" else jnp.clip(r_v4_ab, 0.0, 2.0)
                nmda_sig = eff_ab if pfc_readout_mode == "u_ab_direct" else jnp.clip(r_v4_ab, 0.0, 2.0)

                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", pfc_signal, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, pfc_signal - pred_ab)

                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                if pfc_readout_mode == "spiking_v4_m_readout":
                    ext_pfc_m = ff_4p
                else:
                    ext_pfc_m = ff_4p + jnp.concatenate([
                        jnp.broadcast_to(0.014 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                        jnp.broadcast_to(0.014 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                    ], axis=1)
                err_pfc = c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = 0.15 * c_nmda * jnp.einsum("si,sij->sj", nmda_sig, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ext_pfc_m, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp,
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_m_buf = jnp.concatenate([ff4p_m_buf[:, 1:, :], sp4_e[:, None, :n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ff4p_m_buf,
                )
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(active, nw, old), new_carry, carry)
                sp_tuple = (sp1_e, sp1_pv, sp1_sst, sp4_e, sp4_pv, sp4_sst, spp_e, spp_pv, spp_sst)
                sp_out = tuple(jnp.where(active, arr, jnp.float32(0.0)) for arr in sp_tuple)
                return out_carry, (sp_out, jnp.where(active, pfc_signal, jnp.float32(0.0)))

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_len = jnp.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=jnp.int32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None, None]

        def _bin10(arr):
            return arr[: n_bins * steps_per_10ms].reshape(n_bins, steps_per_10ms, S, -1).mean(axis=1).transpose(1, 0, 2) * rate_scale

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len, stim_pos, slot_k = s_xs
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[19]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / 0.040) ** 2) * (z_sl > 0.15)
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_out, pfc_sig_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len, slot_k)

                r_slot = jnp.sum(pfc_sig_hist * (t_arange < s_len), axis=0) / jnp.maximum(s_len.astype(jnp.float32), 1.0)
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where((plastic_f > 0.5) & (is_stim_f > 0.5), jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                b_out = tuple(
                    _bin10(sp_out[i]) if i in (0, 3, 6) else _bin10(sp_out[i]).mean(axis=2)
                    for i in range(9)
                )
                return (st_out, W_p_new), b_out

            (st, W_p), slot_bins = jax.lax.scan(
                _slot_step, (st_init, W_p_init), (slot_is_stim, slot_len, slot_stim_pos, ks)
            )
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            z_new = st[19] * iti_decay_z
            st = (
                *st[:18], x_new, z_new,
                jnp.zeros_like(st[20]), jnp.zeros_like(st[21]),
                jnp.zeros_like(st[22]), jnp.zeros_like(st[23]),
                jnp.zeros_like(st[24]), jnp.zeros_like(st[25]),
            )
            out_tr = tuple(val for arr in slot_bins for val in (arr[5], arr[7]))
            return (st, W_p), out_tr

        _, outs = jax.lax.scan(_trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0])))
        return tuple(jnp.swapaxes(a, 0, 1) for a in outs)

    _AUDIT_BLOCK_CACHE[key] = _run_block
    return _run_block


def simulate_3area_streams_dt(
    streams_per_seed: list[list[tuple[str, str, str, str]]],
    protocol_name: str,
    *,
    seeds: list[int],
    dt_ms: float = 2.0,
    integrator: str = "euler",
    pfc_readout_mode: str = "u_ab_direct",
    plastic: bool = True,
    fb_pfc_v4: float = 1.0,
    fb_v4_v1: float = 1.0,
    noise_seed_offset: int = 0,
) -> dict[str, Any]:
    for s in seeds:
        guard_seed(s)
    for seqs in streams_per_seed:
        assert_omission_free(seqs)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    drives = build_lgn_drive_dt(protocol_name, dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    ff_steps = int(round(16.0 / dt_ms))
    fb_steps = int(round(40.0 / dt_ms))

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
            jnp.full((S, n_tot), -68.0, dtype=jnp.float32), jnp.zeros((S, n_tot), dtype=jnp.int32),
            jnp.zeros((S, n_tot), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32), jnp.zeros((S, n_tot), dtype=jnp.float32),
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

    t_max = max(t_p, t_d)
    drv_lut = jnp.stack([
        jnp.asarray(np.pad(drives["A"], ((0, t_max - t_p), (0, 0)))),
        jnp.asarray(np.pad(drives["B"], ((0, t_max - t_p), (0, 0)))),
    ], axis=0)
    drv_d = jnp.asarray(np.pad(drives["D"], ((0, t_max - t_d), (0, 0))))

    run_block = _get_audit_block_fn(S, t_p, t_d, dt_ms, integrator, pfc_readout_mode, n_l, n_pv, n_sst, n_trace)
    outs = run_block(
        state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), jnp.asarray(seq_idx), drv_lut, drv_d,
        jnp.float32(1.0 if plastic else 0.0), jnp.float32(fb_pfc_v4), jnp.float32(fb_v4_v1),
        *conn_3, *conn_x, jax.random.PRNGKey(94000 + int(noise_seed_offset)),
    )
    arrs = [np.asarray(a, dtype=np.float32) for a in outs]
    names = ("v1_e", "v1_pv", "v1_sst", "v4_e", "v4_pv", "v4_sst", "pfc_e", "pfc_pv", "pfc_sst")
    out: dict[str, Any] = {"sequences": [["".join(sq) for sq in seqs] for seqs in streams_per_seed]}
    for idx, nm in enumerate(names):
        out[f"p3_{nm}"] = arrs[2 * idx]
        out[f"p4_{nm}"] = arrs[2 * idx + 1]
    return out


def _eval_wx_arm(
    seeds: list[int],
    *,
    dt_ms: float = 2.0,
    integrator: str = "euler",
    pfc_readout_mode: str = "u_ab_direct",
    plastic: bool = True,
    fb_pfc_v4: float = 1.0,
    fb_v4_v1: float = 1.0,
    n_hab: int = 20,
    n_main: int = 20,
    n_ctrl: int = 20,
) -> dict[str, Any]:
    t_arm = time.perf_counter()
    S = len(seeds)
    n_l = 24
    main_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100)
        + generate_glo_block_sequences("main", n_main, seed=s + 200)
        for s in seeds
    ]
    ctrl_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 300) for s in seeds]
    sm = simulate_3area_streams_dt(
        main_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
        integrator=integrator, pfc_readout_mode=pfc_readout_mode,
        plastic=plastic, fb_pfc_v4=fb_pfc_v4, fb_v4_v1=fb_v4_v1, noise_seed_offset=0,
    )
    sc = simulate_3area_streams_dt(
        ctrl_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
        integrator=integrator, pfc_readout_mode=pfc_readout_mode,
        plastic=plastic, fb_pfc_v4=fb_pfc_v4, fb_v4_v1=fb_v4_v1, noise_seed_offset=50000,
    )

    mean_rates = {
        f"{ar}_{ct}": float(np.mean(sm[f"p4_{ar.lower()}_{ct.lower()}"]))
        for ar in AREAS for ct in ("E", "PV", "SST")
    }
    area_metrics: dict[str, Any] = {}
    for ar in AREAS:
        al = ar.lower()
        lo_e, go_e, xg_go = [], [], []
        for si in range(S):
            msq = sm["sequences"][si][n_hab : n_hab + n_main]
            csq = sc["sequences"][si][n_hab : n_hab + n_ctrl]
            mlo = np.array([q == "AAAB" for q in msq])
            mgo = np.array([q == "AAAA" for q in msq])
            cxx = np.array([q == "AAAA" for q in csq])
            cyy = np.array([q == "BBBB" for q in csq])

            d_mlo = sm[f"p4_{al}_e"][si, n_hab:][mlo] - sm[f"p3_{al}_e"][si, n_hab:][mlo]
            d_clo = sc[f"p4_{al}_e"][si, n_hab:][cyy] - sc[f"p3_{al}_e"][si, n_hab:][cyy]
            d_mgo = sm[f"p4_{al}_e"][si, n_hab:][mgo] - sm[f"p3_{al}_e"][si, n_hab:][mgo]
            d_cgo = sc[f"p4_{al}_e"][si, n_hab:][cxx] - sc[f"p3_{al}_e"][si, n_hab:][cxx]

            lo_e.append(float(np.mean(d_mlo) - np.mean(d_clo)))
            go_e.append(float(np.mean(d_mgo) - np.mean(d_cgo)))
            gm = float(np.mean(d_mgo[:, :, :n_l]) - np.mean(d_cgo[:, :, :n_l]))
            gs = float(np.mean(d_mgo[:, :, n_l : 2 * n_l]) - np.mean(d_cgo[:, :, n_l : 2 * n_l]))
            gd = float(np.mean(d_mgo[:, :, 2 * n_l :]) - np.mean(d_cgo[:, :, 2 * n_l :]))
            xg_go.append(0.5 * (gs + gd) - gm)
        area_metrics[ar] = {
            "E_LO_hz": float(np.mean(lo_e)),
            "E_GO_hz": float(np.mean(go_e)),
            "XG_minus_G_GO_hz": float(np.mean(xg_go)),
        }
    print(
        f"  [audit] integ={integrator} dt={dt_ms}ms mode={pfc_readout_mode} "
        f"plastic={plastic} fb={fb_pfc_v4} in {time.perf_counter() - t_arm:.2f}s",
        flush=True,
    )
    return {"mean_rates_hz": mean_rates, "areas": area_metrics}


def run_glo_p2_audit(seeds: list[int] | None = None) -> dict[str, Any]:
    """Execute Audit A (dt refinement & Euler vs exact_exp) and Audit B (spiking V4 readout)."""
    t0 = time.perf_counter()
    use_seeds = list(DEV_SEEDS_2 if seeds is None else seeds)
    for s in use_seeds:
        guard_seed(s)

    audit_a: dict[str, Any] = {}
    for integ in ("euler", "exact_exp"):
        integ_res: dict[str, Any] = {}
        for dt in (2.0, 1.0, 0.5):
            integ_res[f"dt_{dt:.1f}ms"] = _eval_wx_arm(use_seeds, dt_ms=dt, integrator=integ, pfc_readout_mode="u_ab_direct")
        r2 = integ_res["dt_2.0ms"]["mean_rates_hz"]["V1_E"]
        r05 = integ_res["dt_0.5ms"]["mean_rates_hz"]["V1_E"]
        g2 = integ_res["dt_2.0ms"]["areas"]["V1"]["E_GO_hz"]
        g05 = integ_res["dt_0.5ms"]["areas"]["V1"]["E_GO_hz"]
        integ_res["v1_e_rate_rel_drift_2p0_to_0p5"] = float(abs(r05 - r2) / max(abs(r2), 1e-12))
        integ_res["v1_e_go_rel_drift_2p0_to_0p5"] = float(abs(g05 - g2) / max(abs(g2), 1e-12))
        audit_a[integ] = integ_res

    audit_b = {
        "u_ab_direct_baseline": _eval_wx_arm(use_seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="u_ab_direct"),
        "spiking_v4_readout_plastic": _eval_wx_arm(use_seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_readout", plastic=True, fb_pfc_v4=1.0),
        "spiking_v4_readout_static": _eval_wx_arm(use_seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_readout", plastic=False, fb_pfc_v4=1.0),
        "spiking_v4_readout_ablate_pfc_v4_fb": _eval_wx_arm(use_seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_readout", plastic=True, fb_pfc_v4=0.0),
    }

    return {
        "schema_version": "fixation_glo_p2_numerical_and_mechanistic_audit_v1",
        "dev_seeds_used": use_seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "audit_a_timestep_and_integrator": audit_a,
        "audit_b_spiking_v4_readout_vs_u_ab_oracle": audit_b,
    }
