#!/usr/bin/env python3
"""Fixation-GLO P2b Scientific & Manuscript Closure (CPU-only).

Implements three high-leverage controls on the 3-area laminar LIF+STD hierarchy
(V1 -> V4 -> PFC) strictly on development seeds [2018..2025] (seed 2026 locked;
k_v = 0.0; ZERO stimulus omissions):
  (a) Spiking-V4-driven W_pred (p2b_spiking_readout) with eff_ab bypass = 0.0
      and balanced PFC inhibitory/gain normalization.
  (b) 3-Area p_LO deviance probability scaling (p_LO in {1.00, 0.80, 0.125}).
  (c) dt = 0.5 ms exact-exponential check on all 8 dev seeds [2018..2025].

Also generates V0-V3 visualization figures in results/viz/fixation_glo_p2b/
and Figure 6 in paper/jomission_fixation_glo_v2_wx/figures/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.fixation_boat.glo_hierarchy_audit import (  # noqa: E402
    AREAS,
    build_lgn_drive_dt,
    guard_seed,
    simulate_3area_streams_dt,
)
from jomission.paradigm.glo_protocols import (  # noqa: E402
    assert_omission_free,
    extract_onset_latency_ms,
    generate_glo_block_sequences,
)
from run_fixation_glo_p1b_spiking_emergent import _mean_sem, _seed_inference  # noqa: E402
from run_fixation_glo_p2_multiarea_laminar import _simulate_3area_streams  # noqa: E402

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2b_closure_v1.json"
VIZ_DIR = ROOT / "results" / "viz" / "fixation_glo_p2b"
FIG6_PATH = ROOT / "paper" / "jomission_fixation_glo_v2_wx" / "figures" / "fig6_p2b_spiking_and_pLO.png"

_P2B_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_p2b_spiking_block_fn(
    S: int,
    t_p: int,
    t_d: int,
    *,
    pfc_inh_scale: float = 1.15,
    err_pfc_gain: float = 0.85,
    nmda_v4_gain: float = 0.12,
    n_l: int = 24,
    n_pv: int = 12,
    n_sst: int = 12,
    n_trace: int = 24,
) -> Any:
    """3-area block fn with spiking-V4-driven W_pred, eff_ab PFC bypass = 0.0, and balanced PFC gain."""
    key = (S, t_p, t_d, pfc_inh_scale, err_pfc_gain, nmda_v4_gain, n_l, n_pv, n_sst, n_trace)
    if key in _P2B_CACHE:
        return _P2B_CACHE[key]

    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    n_bins = t_p // 5
    t_max = max(t_p, t_d)

    dt_ms = jnp.float32(2.0)
    dt_s = jnp.float32(0.002)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-2.0 / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-2.0 / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-2.0 * 0.06))

    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.015 * 2.0 * float(half_l)))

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
        def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale):
            bg = (jax.random.uniform(k_bg, shape=(S, n_tot)) < p_bg).astype(jnp.float32)
            ga = ga * dec_ampa + 0.22 * bg
            ga = ga.at[:, :n_l].add(ext_m)
            ga = ga.at[:, n_l:n_e].add(ext_sd)
            gn = gn * dec_nmda
            gn = gn.at[:, n_l:n_e].add(nmda_sd)
            gpv = gpv * dec_pv
            gsst = gsst * dec_sst

            i_syn = (ga + gn) * (0.0 - v)
            i_syn = i_syn.at[:, :n_e].add((gpv + gsst) * (-80.0 - v[:, :n_e]))
            act = ref == 0
            v = jnp.where(act, v + (-(v + 70.0) + i_syn + 10.0) * (dt_ms / tau_m), -65.0)
            sp = act & (v >= -50.0)
            v = jnp.where(sp, -65.0, v)
            ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))

            sp_e = sp[:, :n_e].astype(jnp.float32)
            sp_pv = sp[:, n_e : n_e + n_pv].astype(jnp.float32)
            sp_sst = sp[:, n_e + n_pv :].astype(jnp.float32)
            ga = ga.at[:, :n_e].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
            ga = ga.at[:, n_e : n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
            ga = ga.at[:, n_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
            gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
            gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
            return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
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
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1, jnp.float32(1.0),
                )

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                ext_v4_m = ff_14 + jnp.concatenate([
                    jnp.broadcast_to(0.022 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                    jnp.broadcast_to(0.022 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                ], axis=1)
                fb_pfc_v4 = fb_pfc_v4_f * jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ext_v4_m, fb_pfc_v4, jnp.zeros((S, 2 * n_l), dtype=jnp.float32),
                    W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4, jnp.float32(1.0),
                )

                # Spiking-V4 readout from ff4p_buf with divisive gain normalization; eff_ab bypass = 0.0
                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([
                    v4_s_delayed[:, :half_l].sum(axis=1),
                    v4_s_delayed[:, half_l:].sum(axis=1),
                ], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (1.0 - dec_v4_read) * v4_ab_inst
                r_v4_norm = r_v4_ab / (0.65 + 0.85 * (r_v4_ab[:, 0:1] + r_v4_ab[:, 1:2]))

                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", r_v4_norm, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, r_v4_norm - pred_ab)

                # ZERO eff_ab bypass into PFC: only ff_4p, normalized err_pfc, and optional V4-driven nmda_pfc
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                ext_pfc_m = ff_4p
                err_pfc = err_pfc_gain * c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = nmda_v4_gain * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ext_pfc_m, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp,
                    jnp.float32(pfc_inh_scale),
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(active, nw, old), new_carry, carry)
                sp_tuple = (sp1_e, sp1_pv, sp1_sst, sp4_e, sp4_pv, sp4_sst, spp_e, spp_pv, spp_sst)
                sp_out = tuple(jnp.where(active, arr, jnp.float32(0.0)) for arr in sp_tuple)
                return out_carry, (sp_out, jnp.where(active, r_v4_norm, jnp.float32(0.0)))

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_len = jnp.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=jnp.int32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None, None]

        def _bin10(arr):
            return arr[: n_bins * 5].reshape(n_bins, 5, S, -1).mean(axis=1).transpose(1, 0, 2) * 500.0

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
                st_out, (sp_out, r_v4_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len, slot_k)

                r_slot = jnp.sum(r_v4_hist * (t_arange < s_len), axis=0) / jnp.maximum(s_len.astype(jnp.float32), 1.0)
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
                jnp.zeros_like(st[24]),
            )
            out_tr = tuple(val for arr in slot_bins for val in (arr[5], arr[7]))
            return (st, W_p), out_tr

        _, outs = jax.lax.scan(_trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0])))
        return tuple(jnp.swapaxes(a, 0, 1) for a in outs)

    _P2B_CACHE[key] = _run_block
    return _run_block


def _simulate_p2b_streams(
    streams_per_seed: list[list[tuple[str, str, str, str]]],
    protocol_name: str,
    *,
    seeds: list[int],
    plastic: bool = True,
    fb_pfc_v4: float = 1.0,
    fb_v4_v1: float = 1.0,
    noise_seed_offset: int = 0,
    pfc_inh_scale: float = 1.15,
    err_pfc_gain: float = 0.85,
    nmda_v4_gain: float = 0.12,
) -> dict[str, Any]:
    for s in seeds:
        guard_seed(s)
    for seqs in streams_per_seed:
        assert_omission_free(seqs)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    drives = build_lgn_drive_dt(protocol_name, 2.0)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]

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
        jnp.zeros((S, 8, n_l), dtype=jnp.float32), jnp.zeros((S, 8, n_l), dtype=jnp.float32),
        jnp.zeros((S, 20, n_l), dtype=jnp.float32), jnp.zeros((S, 20, n_l), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32),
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

    run_block = _get_p2b_spiking_block_fn(
        S, t_p, t_d,
        pfc_inh_scale=pfc_inh_scale,
        err_pfc_gain=err_pfc_gain,
        nmda_v4_gain=nmda_v4_gain,
    )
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


def _score_wx_sim(sm: dict[str, Any], sc: dict[str, Any], n_hab: int, n_main: int, n_ctrl: int) -> dict[str, Any]:
    S = len(sm["sequences"])
    n_l = 24
    mean_rates = {
        f"{ar}_{ct}": float(np.mean(sm[f"p4_{ar.lower()}_{ct.lower()}"]))
        for ar in AREAS for ct in ("E", "PV", "SST")
    }
    areas_out: dict[str, Any] = {}
    for ar in AREAS:
        al = ar.lower()
        lo_e, go_e, xg_go, lat_lo, lat_go = [], [], [], [], []
        tc_lo, tc_go = [], []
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
            tc_lo.append(np.mean(d_mlo, axis=0).T)
            tc_go.append(np.mean(d_mgo, axis=0).T)

            for arr_m, arr_c, lst in ((d_mlo, d_clo, lat_lo), (d_mgo, d_cgo, lat_go)):
                ls = [l for ui in range(arr_m.shape[2]) if (l := extract_onset_latency_ms(arr_m[:, :, ui], arr_c[:, :, ui], dt_ms=10.0, min_contiguous_ms=20.0)) is not None]
                if ls:
                    lst.append(float(np.mean(ls)))

        areas_out[ar] = {
            "E_LO": _seed_inference(lo_e),
            "E_GO": _seed_inference(go_e),
            "extragranular_minus_granular_GO": _seed_inference(xg_go),
            "onset_latency_LO_ms": _mean_sem(lat_lo) if lat_lo else None,
            "onset_latency_GO_ms": _mean_sem(lat_go) if lat_go else None,
            "timecourse_LO_mean": np.mean(np.concatenate(tc_lo, axis=0), axis=0).tolist(),
            "timecourse_GO_mean": np.mean(np.concatenate(tc_go, axis=0), axis=0).tolist(),
        }
    return {"mean_rates_hz": mean_rates, "areas": areas_out}


def run_control_a_spiking_v4(seeds: list[int], *, n_hab: int, n_main: int, n_ctrl: int) -> dict[str, Any]:
    """(a) Spiking-V4-driven W_pred (eff_ab bypass=0.0, balanced PFC norm) vs u_ab-oracle baseline."""
    main_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100)
        + generate_glo_block_sequences("main", n_main, seed=s + 200)
        for s in seeds
    ]
    ctrl_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 300) for s in seeds]

    sm_oracle = _simulate_3area_streams(main_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=0)
    sc_oracle = _simulate_3area_streams(ctrl_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=50000)
    res_oracle = _score_wx_sim(sm_oracle, sc_oracle, n_hab, n_main, n_ctrl)

    sm_p2b = _simulate_p2b_streams(main_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=0)
    sc_p2b = _simulate_p2b_streams(ctrl_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=50000)
    res_p2b = _score_wx_sim(sm_p2b, sc_p2b, n_hab, n_main, n_ctrl)

    # Also keep one representative seed's P4 PFC/V4/V1 layer activity for V1_raster.png
    v1_sample = {
        "seed": seeds[0],
        "p4_v1_e": sm_p2b["p4_v1_e"][0, -1].tolist(),
        "p4_v4_e": sm_p2b["p4_v4_e"][0, -1].tolist(),
        "p4_pfc_e": sm_p2b["p4_pfc_e"][0, -1].tolist(),
    }

    pfc_rate = res_p2b["mean_rates_hz"]["PFC_E"]
    pfc_go = res_p2b["areas"]["PFC"]["E_GO"]["mean"]
    v1_go = res_p2b["areas"]["V1"]["E_GO"]["mean"]
    p_sf = res_p2b["areas"]["PFC"]["E_GO"]["exact_sign_flip_p_two_sided"]
    go_survives = bool(pfc_go > 0.5 and p_sf < 0.05)

    return {
        "protocol": "westerberg_xiong_500ms",
        "eff_ab_bypass": 0.0,
        "pfc_inh_scale": 1.15,
        "err_pfc_gain": 0.85,
        "nmda_v4_gain": 0.12,
        "u_ab_oracle_baseline": res_oracle,
        "p2b_spiking_readout": res_p2b,
        "pfc_e_physiological_hz": pfc_rate,
        "pfc_e_within_2_80_hz": bool(2.0 <= pfc_rate <= 80.0),
        "go_emergence_survives_without_u_ab_bypass": go_survives,
        "honest_verdict": (
            f"PFC_E stabilized at {pfc_rate:.2f} Hz (vs 88.91 Hz unbalanced); "
            f"PFC_E_GO={pfc_go:+.2f} Hz (p_sf={p_sf:.4f}), "
            f"V1_E_GO={v1_go:+.2f} Hz; GO emergence {'SURVIVES' if go_survives else 'DOES NOT SURVIVE'} without u_ab bypass."
        ),
        "_v1_sample": v1_sample,
    }


def run_control_b_3area_plo_scaling(seeds: list[int], *, n_hab: int, n_main: int, n_ctrl: int) -> dict[str, Any]:
    """(b) 3-Area p_LO deviance probability scaling (p_LO in {1.00, 0.80, 0.125}) in p2 model."""
    out: dict[str, Any] = {}
    ctrl_split = n_hab + n_ctrl // 2
    c_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 4300) for s in seeds]
    sc = _simulate_3area_streams(c_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=50000)

    for p_lo in (1.00, 0.80, 0.125):
        m_st = [
            generate_glo_block_sequences("habituation", n_hab, seed=s + 4100)
            + generate_glo_block_sequences("main", n_main, seed=s + 4200 + int(round(p_lo * 1000)), lo_prob=p_lo)
            for s in seeds
        ]
        sm = _simulate_3area_streams(m_st, "westerberg_xiong_500ms", seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=0)
        area_lo: dict[str, Any] = {}
        for ar in AREAS:
            al = ar.lower()
            vals = []
            for si in range(len(seeds)):
                mlo = np.array([q == "AAAB" for q in sm["sequences"][si][n_hab:]])
                cyy = np.array([q == "BBBB" for q in sc["sequences"][si][ctrl_split:]])
                d_m = sm[f"p4_{al}_e"][si, n_hab:][mlo] - sm[f"p3_{al}_e"][si, n_hab:][mlo]
                d_c = sc[f"p4_{al}_e"][si, ctrl_split:][cyy] - sc[f"p3_{al}_e"][si, ctrl_split:][cyy]
                vals.append(float(np.mean(d_m) - np.mean(d_c)))
            area_lo[f"{ar}_E_LO_hz"] = _seed_inference(vals)
        out[f"p_lo_{p_lo:.3f}"] = {"lo_prob": p_lo, **area_lo}
    return out


def run_control_c_dt_0p5_exact_exp(seeds: list[int], *, n_hab: int, n_main: int, n_ctrl: int) -> dict[str, Any]:
    """(c) dt = 0.5 ms exact-exponential check on all 8 dev seeds [2018..2025]."""
    main_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100)
        + generate_glo_block_sequences("main", n_main, seed=s + 200)
        for s in seeds
    ]
    ctrl_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 300) for s in seeds]

    res: dict[str, Any] = {}
    for dt_ms in (2.0, 0.5):
        sm = simulate_3area_streams_dt(
            main_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
            integrator="exact_exp", pfc_readout_mode="u_ab_direct",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=0,
        )
        sc = simulate_3area_streams_dt(
            ctrl_st, "westerberg_xiong_500ms", seeds=seeds, dt_ms=dt_ms,
            integrator="exact_exp", pfc_readout_mode="u_ab_direct",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=50000,
        )
        res[f"dt_{dt_ms:.1f}ms"] = _score_wx_sim(sm, sc, n_hab, n_main, n_ctrl)

    r2, r05 = res["dt_2.0ms"], res["dt_0.5ms"]
    return {
        "protocol": "westerberg_xiong_500ms",
        "integrator": "exact_exp",
        "dt_2.0ms": r2,
        "dt_0.5ms": r05,
        "v1_e_rate_rel_drift_2p0_to_0p5": float(abs(r05["mean_rates_hz"]["V1_E"] - r2["mean_rates_hz"]["V1_E"]) / max(abs(r2["mean_rates_hz"]["V1_E"]), 1e-12)),
        "pfc_e_rate_rel_drift_2p0_to_0p5": float(abs(r05["mean_rates_hz"]["PFC_E"] - r2["mean_rates_hz"]["PFC_E"]) / max(abs(r2["mean_rates_hz"]["PFC_E"]), 1e-12)),
        "v1_e_go_rel_drift_2p0_to_0p5": float(abs(r05["areas"]["V1"]["E_GO"]["mean"] - r2["areas"]["V1"]["E_GO"]["mean"]) / max(abs(r2["areas"]["V1"]["E_GO"]["mean"]), 1e-12)),
        "pfc_e_go_rel_drift_2p0_to_0p5": float(abs(r05["areas"]["PFC"]["E_GO"]["mean"] - r2["areas"]["PFC"]["E_GO"]["mean"]) / max(abs(r2["areas"]["PFC"]["E_GO"]["mean"]), 1e-12)),
    }


def _generate_figures(out: dict[str, Any], v1_sample: dict[str, Any]) -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    FIG6_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # V0: Architecture schematic
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axis("off")
    boxes = [
        (0.08, 0.50, "V1 (M/S/D + PV/SST)\nSTD tau=650 ms"),
        (0.40, 0.50, "V4 (M/S/D + PV/SST)\nff4p_buf -> r_V4_norm"),
        (0.74, 0.50, "PFC (M/S/D + PV/SST)\nW_pred (z_slow, err_ab)\neff_ab bypass = 0.0\ninh_scale=1.15, err_gain=0.85"),
    ]
    for x, y, txt in boxes:
        ax.text(x, y, txt, ha="center", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.5", fc="#EEF4FA", ec="#2B5C8F", lw=1.5))
    ax.annotate("", xy=(0.27, 0.55), xytext=(0.20, 0.55), arrowprops=dict(arrowstyle="->", lw=2, color="#1F77B4"))
    ax.text(0.235, 0.61, "S->M (16 ms)", ha="center", fontsize=8.5, color="#1F77B4")
    ax.annotate("", xy=(0.57, 0.55), xytext=(0.52, 0.55), arrowprops=dict(arrowstyle="->", lw=2, color="#1F77B4"))
    ax.text(0.545, 0.61, "ff4p (16 ms)", ha="center", fontsize=8.5, color="#1F77B4")
    ax.annotate("", xy=(0.52, 0.43), xytext=(0.57, 0.43), arrowprops=dict(arrowstyle="->", lw=2, color="#D62728"))
    ax.text(0.545, 0.36, "D->S/D (40 ms)", ha="center", fontsize=8.5, color="#D62728")
    ax.annotate("", xy=(0.20, 0.43), xytext=(0.27, 0.43), arrowprops=dict(arrowstyle="->", lw=2, color="#D62728"))
    ax.text(0.235, 0.36, "D->S/D (40 ms)", ha="center", fontsize=8.5, color="#D62728")
    ax.set_title("V0: Fixation-GLO p2b Spiking-V4 Readout Architecture (eff_ab bypass = 0.0)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "V0_architecture.png", dpi=180)
    plt.close(fig)

    # V1: P4 population rate heatmap across areas (1 trial, 50 bins x 72 E units)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for ax, (ar, key) in zip(axes, (("V1", "p4_v1_e"), ("V4", "p4_v4_e"), ("PFC", "p4_pfc_e"))):
        mat = np.asarray(v1_sample[key], dtype=float).T
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", extent=[0, 500, 0, 72])
        ax.axhline(24, color="w", ls="--", lw=0.8)
        ax.axhline(48, color="w", ls="--", lw=0.8)
        ax.set_title(f"{ar} P4 E-units (seed {v1_sample['seed']})")
        ax.set_xlabel("Time in P4 (ms)")
    axes[0].set_ylabel("Excitatory unit (M / S / D)")
    fig.colorbar(im, ax=axes, label="Rate (Hz)", fraction=0.025, pad=0.02)
    fig.suptitle("V1: Spiking-V4 Readout P4 Laminar Activity", fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "V1_raster.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # V2: p2b spiking vs u_ab oracle
    ca = out["control_a_spiking_v4_readout"]
    ora, p2b = ca["u_ab_oracle_baseline"], ca["p2b_spiking_readout"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    x = np.arange(3)
    w = 0.35
    for ax, metric, title in zip(
        axes,
        ("E_LO", "E_GO", "extragranular_minus_granular_GO"),
        ("LO Deviance (Hz)", "GO Deviance (Hz)", "XG - M GO (Hz)"),
    ):
        vo = [ora["areas"][ar][metric]["mean"] for ar in AREAS]
        eo = [ora["areas"][ar][metric]["sem"] for ar in AREAS]
        vp = [p2b["areas"][ar][metric]["mean"] for ar in AREAS]
        ep = [p2b["areas"][ar][metric]["sem"] for ar in AREAS]
        ax.bar(x - w / 2, vo, w, yerr=eo, label="u_ab oracle (p2)", color="#2B5C8F", capsize=3)
        ax.bar(x + w / 2, vp, w, yerr=ep, label="p2b spiking V4", color="#E07A5F", capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, AREAS)
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"V2: p2b Spiking-V4 Readout (PFC_E={ca['pfc_e_physiological_hz']:.1f} Hz) vs u_ab Oracle", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "V2_p2b_spiking_vs_oracle.png", dpi=180)
    plt.close(fig)

    # V3: 3-area p_LO scaling & dt=0.5ms exact_exp atlas
    cb = out["control_b_3area_plo_scaling"]
    cc = out["control_c_dt_0p5_exact_exp"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    probs = [1.00, 0.80, 0.125]
    pkeys = ["p_lo_1.000", "p_lo_0.800", "p_lo_0.125"]
    for ar, col in zip(AREAS, ("#1F77B4", "#2CA02C", "#D62728")):
        means = [cb[pk][f"{ar}_E_LO_hz"]["mean"] for pk in pkeys]
        sems = [cb[pk][f"{ar}_E_LO_hz"]["sem"] for pk in pkeys]
        ax1.errorbar(range(3), means, yerr=sems, marker="o", lw=2, capsize=3, label=ar, color=col)
    ax1.set_xticks(range(3), ["1.00", "0.80", "0.125"])
    ax1.set_xlabel(r"$p_{\mathrm{LO}}$ (AAAB probability)")
    ax1.set_ylabel("LO Deviance (Hz)")
    ax1.set_title("3-Area p_LO Probability Scaling (p2)")
    ax1.legend(frameon=False)

    d2, d05 = cc["dt_2.0ms"], cc["dt_0.5ms"]
    v2 = [d2["areas"][ar]["E_GO"]["mean"] for ar in AREAS]
    e2 = [d2["areas"][ar]["E_GO"]["sem"] for ar in AREAS]
    v05 = [d05["areas"][ar]["E_GO"]["mean"] for ar in AREAS]
    e05 = [d05["areas"][ar]["E_GO"]["sem"] for ar in AREAS]
    ax2.bar(x - w / 2, v2, w, yerr=e2, label="exact_exp dt=2.0 ms", color="#4C72B0", capsize=3)
    ax2.bar(x + w / 2, v05, w, yerr=e05, label="exact_exp dt=0.5 ms", color="#55A868", capsize=3)
    ax2.set_xticks(x, AREAS)
    ax2.set_ylabel("GO Deviance (Hz)")
    ax2.set_title("exact_exp dt=2.0 vs 0.5 ms (n=8 seeds)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "V3_pLO_and_dt_atlas.png", dpi=180)
    plt.close(fig)

    # Manuscript Figure 6: 3-panel summary (A: p2b vs oracle GO & rates, B: 3-area p_LO scaling, C: exact_exp dt=0.5ms)
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    vo = [ora["areas"][ar]["E_GO"]["mean"] for ar in AREAS]
    eo = [ora["areas"][ar]["E_GO"]["sem"] for ar in AREAS]
    vp = [p2b["areas"][ar]["E_GO"]["mean"] for ar in AREAS]
    ep = [p2b["areas"][ar]["E_GO"]["sem"] for ar in AREAS]
    axA.bar(x - w / 2, vo, w, yerr=eo, label="u_ab oracle (p2)", color="#2B5C8F", capsize=3)
    axA.bar(x + w / 2, vp, w, yerr=ep, label="p2b spiking V4", color="#E07A5F", capsize=3)
    axA.axhline(0, color="k", lw=0.8)
    axA.set_xticks(x, AREAS)
    axA.set_ylabel("E GO Deviance (Hz)")
    axA.set_title("A. Spiking-V4 W_pred (eff_ab=0)")
    axA.legend(frameon=False, fontsize=8.5)

    for ar, col in zip(AREAS, ("#1F77B4", "#2CA02C", "#D62728")):
        means = [cb[pk][f"{ar}_E_LO_hz"]["mean"] for pk in pkeys]
        sems = [cb[pk][f"{ar}_E_LO_hz"]["sem"] for pk in pkeys]
        axB.errorbar(range(3), means, yerr=sems, marker="o", lw=2, capsize=3, label=ar, color=col)
    axB.set_xticks(range(3), ["1.00", "0.80", "0.125"])
    axB.set_xlabel(r"$p_{\mathrm{LO}}$")
    axB.set_ylabel("E LO Deviance (Hz)")
    axB.set_title("B. 3-Area p_LO Scaling (p2)")
    axB.legend(frameon=False, fontsize=8.5)

    axC.bar(x - w / 2, v2, w, yerr=e2, label="dt = 2.0 ms", color="#4C72B0", capsize=3)
    axC.bar(x + w / 2, v05, w, yerr=e05, label="dt = 0.5 ms", color="#55A868", capsize=3)
    axC.set_xticks(x, AREAS)
    axC.set_ylabel("E GO Deviance (Hz)")
    axC.set_title("C. exact_exp dt=0.5 ms (n=8)")
    axC.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG6_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO P2b Scientific & Manuscript Closure (CPU-only)")
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = DEV_SEEDS_8[:2] if args.smoke else DEV_SEEDS_8
    for s in seeds:
        guard_seed(s)
    print(f"[P2b Closure] JAX backend: {jax.default_backend()}, n={len(seeds)} seeds (seed 2026 locked)", flush=True)

    n_h = 30 if args.smoke else 80
    n_m = 30 if args.smoke else 80
    n_c = 30 if args.smoke else 60
    ca = run_control_a_spiking_v4(seeds, n_hab=n_h, n_main=n_m, n_ctrl=n_c)
    v1_sample = ca.pop("_v1_sample")
    print(f"  [Control A] {ca['honest_verdict']}", flush=True)

    cb = run_control_b_3area_plo_scaling(
        seeds,
        n_hab=20 if args.smoke else 40,
        n_main=40 if args.smoke else 80,
        n_ctrl=60 if args.smoke else 120,
    )
    print(
        f"  [Control B] 3-Area V1 E_LO (p_LO=1.00/0.80/0.125): "
        f"{cb['p_lo_1.000']['V1_E_LO_hz']['mean']:+.2f} / "
        f"{cb['p_lo_0.800']['V1_E_LO_hz']['mean']:+.2f} / "
        f"{cb['p_lo_0.125']['V1_E_LO_hz']['mean']:+.2f} Hz",
        flush=True,
    )

    cc = run_control_c_dt_0p5_exact_exp(
        seeds,
        n_hab=15 if args.smoke else 20,
        n_main=15 if args.smoke else 20,
        n_ctrl=15 if args.smoke else 20,
    )
    print(
        f"  [Control C] exact_exp dt=0.5ms (n={len(seeds)}): "
        f"V1_E_GO={cc['dt_0.5ms']['areas']['V1']['E_GO']['mean']:+.2f} Hz, "
        f"PFC_E_GO={cc['dt_0.5ms']['areas']['PFC']['E_GO']['mean']:+.2f} Hz, "
        f"PFC_E={cc['dt_0.5ms']['mean_rates_hz']['PFC_E']:.2f} Hz",
        flush=True,
    )

    if args.smoke:
        print(f"[P2b Closure] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "fixation_glo_p2b_closure_v1",
        "dev_seeds_8": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "control_a_spiking_v4_readout": ca,
        "control_b_3area_plo_scaling": cb,
        "control_c_dt_0p5_exact_exp": cc,
        "viz_artifacts": [
            str((VIZ_DIR / "V0_architecture.png").relative_to(ROOT)),
            str((VIZ_DIR / "V1_raster.png").relative_to(ROOT)),
            str((VIZ_DIR / "V2_p2b_spiking_vs_oracle.png").relative_to(ROOT)),
            str((VIZ_DIR / "V3_pLO_and_dt_atlas.png").relative_to(ROOT)),
        ],
        "manuscript_figure": str(FIG6_PATH.relative_to(ROOT)),
    }
    _generate_figures(out, v1_sample)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P2b Closure] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
