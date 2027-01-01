#!/usr/bin/env python3
"""Fixation GLO P2: 3-Area Laminar Spiking Hierarchy (V1 -> V4 -> PFC) & WX Fig. 4.

Pre-sealed specification: docs/programme/SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md
Outputs: results/fixation_boat/fixation_glo_p2_multiarea_laminar_v1.json

Strictly development seeds [2018..2025] ONLY (seed 2026 strictly locked; k_v = 0.0 on all
non-oracle motor arms; ZERO stimulus omissions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.paradigm.glo_protocols import (  # noqa: E402
    assert_omission_free,
    cluster_permutation_test_1d,
    extract_onset_latency_ms,
    generate_glo_block_sequences,
)
from run_fixation_glo_p1_emergent_context import _run_active_fixation_t2_check  # noqa: E402
from run_fixation_glo_p1b_spiking_emergent import _build_lgn_2ms, _guard_seed, _mean_sem, _seed_inference  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
AREAS = ("V1", "V4", "PFC")
_BLOCK_CACHE: dict[tuple[int, int, int, int, int, int], Any] = {}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_3area_block_fn(S: int, t_p: int, t_d: int, n_l: int, n_pv: int, n_sst: int, n_trace: int = 24) -> Any:
    key = (S, t_p, t_d, n_l, n_pv, n_sst)
    if key in _BLOCK_CACHE:
        return _BLOCK_CACHE[key]

    n_e = 3 * n_l  # [0:n_l]=M, [n_l:2*n_l]=S, [2*n_l:3*n_l]=D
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
            gpv = gpv + jnp.einsum("si,sij->sj", sp_pv, W_pve)
            gsst = gsst + jnp.einsum("si,sij->sj", sp_sst, W_sste)
            return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf,
                ) = carry
                u_ab, t_idx = xs
                active = t_idx < s_len
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                x_std = jnp.clip(x_std + (1.0 - x_std) * (dt_s / 0.65) - 0.35 * u_ab * x_std * dt_s * 3.5, 0.20, 1.0)
                eff_ab = u_ab * x_std

                # V1 drives: LGN -> V1_M (split A/B), delayed V4_D -> V1_S/D
                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(0.060 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                    jnp.broadcast_to(0.060 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                ], axis=1)
                fb_v4_v1 = fb_v4_v1_f * jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * n_l), dtype=jnp.float32),
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1,
                )

                # V4 drives: delayed V1_S -> V4_M (+ attenuated sensory), delayed PFC_D -> V4_S/D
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

                # Slow sequence trace & unassigned predictive mismatch in PFC
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", u_ab, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, u_ab - pred_ab)

                # PFC drives: delayed V4_S -> PFC_M, mismatch -> PFC_S/D
                ff_4p = jnp.einsum("si,sij->sj", ff4p_buf[:, 0, :], W_ff_v4_pfc)
                ext_pfc_m = ff_4p + jnp.concatenate([
                    jnp.broadcast_to(0.014 * c_ampa * eff_ab[:, 0:1], (S, half_l)),
                    jnp.broadcast_to(0.014 * c_ampa * eff_ab[:, 1:2], (S, half_l)),
                ], axis=1)
                err_pfc = c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = 0.15 * c_nmda * jnp.einsum("si,sij->sj", eff_ab, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ext_pfc_m, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp,
                )

                # Update inter-area delay buffers (ff: 16 ms = 8 steps S->M; fb: 40 ms = 20 steps D->S/D)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf,
                )
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(active, nw, old), new_carry, carry)
                sp_tuple = (sp1_e, sp1_pv, sp1_sst, sp4_e, sp4_pv, sp4_sst, spp_e, spp_pv, spp_sst)
                sp_out = tuple(jnp.where(active, arr, jnp.float32(0.0)) for arr in sp_tuple)
                return out_carry, sp_out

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
                st_out, sp_out = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len, slot_k)

                r_slot = jnp.sum(u_slot * (t_arange < s_len), axis=0) / jnp.maximum(s_len.astype(jnp.float32), 1.0)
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
            # 2.0 s blank ITI recovery
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            z_new = st[19] * iti_decay_z
            st = (
                *st[:18], x_new, z_new,
                jnp.zeros_like(st[20]), jnp.zeros_like(st[21]),
                jnp.zeros_like(st[22]), jnp.zeros_like(st[23]),
            )
            # Extract slot 5 (p3) and slot 7 (p4) for all 9 arrays
            out_tr = tuple(val for arr in slot_bins for val in (arr[5], arr[7]))
            return (st, W_p), out_tr

        _, outs = jax.lax.scan(_trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0])))
        return tuple(jnp.swapaxes(a, 0, 1) for a in outs)

    _BLOCK_CACHE[key] = _run_block
    return _run_block


def _simulate_3area_streams(
    streams_per_seed: list[list[tuple[str, str, str, str]]],
    protocol_name: str,
    *,
    seeds: list[int],
    plastic: bool = True,
    fb_pfc_v4: float = 1.0,
    fb_v4_v1: float = 1.0,
    noise_seed_offset: int = 0,
) -> dict[str, Any]:
    for s in seeds:
        _guard_seed(s)
    for seqs in streams_per_seed:
        assert_omission_free(seqs)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    drives = _build_lgn_2ms(protocol_name)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((n_e, n_e)) < 0.14) * rng.uniform(0.014, 0.028, size=(n_e, n_e))
            wee[:n_l, n_l : 2 * n_l] *= 1.5  # M -> S
            wee[n_l : 2 * n_l, 2 * n_l :] *= 1.4  # S -> D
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

    run_block = _get_3area_block_fn(S, t_p, t_d, n_l, n_pv, n_sst, n_trace)
    t_b0 = time.perf_counter()
    outs = run_block(
        state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), jnp.asarray(seq_idx), drv_lut, drv_d,
        jnp.float32(1.0 if plastic else 0.0), jnp.float32(fb_pfc_v4), jnp.float32(fb_v4_v1),
        *conn_3, *conn_x, jax.random.PRNGKey(94000 + int(noise_seed_offset)),
    )
    arrs = [np.asarray(a, dtype=np.float32) for a in outs]
    print(f"    [3area] {protocol_name} S={S} n_trials={n_trials} plastic={plastic} fb=({fb_pfc_v4},{fb_v4_v1}) in {time.perf_counter()-t_b0:.2f}s", flush=True)

    names = ("v1_e", "v1_pv", "v1_sst", "v4_e", "v4_pv", "v4_sst", "pfc_e", "pfc_pv", "pfc_sst")
    out: dict[str, Any] = {"sequences": [["".join(sq) for sq in seqs] for seqs in streams_per_seed]}
    for idx, nm in enumerate(names):
        out[f"p3_{nm}"] = arrs[2 * idx]
        out[f"p4_{nm}"] = arrs[2 * idx + 1]
    return out


def _eval_3area_wx_protocol(protocol_name: str, seeds: list[int], *, n_hab: int = 80, n_main: int = 80, n_ctrl: int = 60, n_perm: int = 500) -> dict[str, Any]:
    S = len(seeds)
    n_l = 24
    main_st = [generate_glo_block_sequences("habituation", n_hab, seed=s + 100) + generate_glo_block_sequences("main", n_main, seed=s + 200) for s in seeds]
    ctrl_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", n_hab + n_ctrl, seed=s + 300) for s in seeds]
    sm = _simulate_3area_streams(main_st, protocol_name, seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=0)
    sc = _simulate_3area_streams(ctrl_st, protocol_name, seeds=seeds, plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, noise_seed_offset=50000)

    mean_rates = {
        f"{ar}_{ct}": float(np.mean(sm[f"p4_{ar.lower()}_{ct.lower()}"]))
        for ar in AREAS for ct in ("E", "PV", "SST")
    }
    for k, v in mean_rates.items():
        if not np.isfinite(v) or v < 2.0 or v > 80.0:
            raise RuntimeError(f"STOP rule: physiological rate out of [2, 80] Hz: {k}={v}")

    res_areas: dict[str, Any] = {}
    for ar in AREAS:
        al = ar.lower()
        lo_e, go_e, lo_pv, go_pv, lo_sst, go_sst = [], [], [], [], [], []
        lo_m, lo_s, lo_d, go_m, go_s, go_d, xg_go = [], [], [], [], [], [], []
        lat_lo, lat_go, f_lo, f_go = [], [], [], []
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
            lo_pv.append(float(np.mean(sm[f"p4_{al}_pv"][si, n_hab:][mlo] - sm[f"p3_{al}_pv"][si, n_hab:][mlo]) - np.mean(sc[f"p4_{al}_pv"][si, n_hab:][cyy] - sc[f"p3_{al}_pv"][si, n_hab:][cyy])))
            go_pv.append(float(np.mean(sm[f"p4_{al}_pv"][si, n_hab:][mgo] - sm[f"p3_{al}_pv"][si, n_hab:][mgo]) - np.mean(sc[f"p4_{al}_pv"][si, n_hab:][cxx] - sc[f"p3_{al}_pv"][si, n_hab:][cxx])))
            lo_sst.append(float(np.mean(sm[f"p4_{al}_sst"][si, n_hab:][mlo] - sm[f"p3_{al}_sst"][si, n_hab:][mlo]) - np.mean(sc[f"p4_{al}_sst"][si, n_hab:][cyy] - sc[f"p3_{al}_sst"][si, n_hab:][cyy])))
            go_sst.append(float(np.mean(sm[f"p4_{al}_sst"][si, n_hab:][mgo] - sm[f"p3_{al}_sst"][si, n_hab:][mgo]) - np.mean(sc[f"p4_{al}_sst"][si, n_hab:][cxx] - sc[f"p3_{al}_sst"][si, n_hab:][cxx])))

            lo_m.append(float(np.mean(d_mlo[:, :, :n_l]) - np.mean(d_clo[:, :, :n_l])))
            lo_s.append(float(np.mean(d_mlo[:, :, n_l : 2 * n_l]) - np.mean(d_clo[:, :, n_l : 2 * n_l])))
            lo_d.append(float(np.mean(d_mlo[:, :, 2 * n_l :]) - np.mean(d_clo[:, :, 2 * n_l :])))
            gm = float(np.mean(d_mgo[:, :, :n_l]) - np.mean(d_cgo[:, :, :n_l]))
            gs = float(np.mean(d_mgo[:, :, n_l : 2 * n_l]) - np.mean(d_cgo[:, :, n_l : 2 * n_l]))
            gd = float(np.mean(d_mgo[:, :, 2 * n_l :]) - np.mean(d_cgo[:, :, 2 * n_l :]))
            go_m.append(gm)
            go_s.append(gs)
            go_d.append(gd)
            xg_go.append(0.5 * (gs + gd) - gm)

            tc_lo.append(np.mean(d_mlo, axis=0).T)
            tc_go.append(np.mean(d_mgo, axis=0).T)

            def _lat(ma, ca):
                ls = [l for ui in range(ma.shape[2]) if (l := extract_onset_latency_ms(ma[:, :, ui], ca[:, :, ui], dt_ms=10.0, min_contiguous_ms=20.0)) is not None]
                return float(len(ls) / ma.shape[2]), (float(np.mean(ls)) if ls else None)

            fl, ll = _lat(d_mlo, d_clo)
            fg, lg = _lat(d_mgo, d_cgo)
            f_lo.append(fl)
            f_go.append(fg)
            if ll is not None: lat_lo.append(ll)
            if lg is not None: lat_go.append(lg)

        cl_lo = cluster_permutation_test_1d(np.concatenate(tc_lo, axis=0), np.zeros_like(np.concatenate(tc_lo, axis=0)), n_perm=n_perm, seed=21)
        cl_go = cluster_permutation_test_1d(np.concatenate(tc_go, axis=0), np.zeros_like(np.concatenate(tc_go, axis=0)), n_perm=n_perm, seed=22)
        res_areas[ar] = {
            "E_LO": _seed_inference(lo_e), "E_GO": _seed_inference(go_e),
            "PV_LO": _seed_inference(lo_pv), "PV_GO": _seed_inference(go_pv),
            "SST_LO": _seed_inference(lo_sst), "SST_GO": _seed_inference(go_sst),
            "layers_LO": {"M": _seed_inference(lo_m), "S": _seed_inference(lo_s), "D": _seed_inference(lo_d)},
            "layers_GO": {"M": _seed_inference(go_m), "S": _seed_inference(go_s), "D": _seed_inference(go_d)},
            "extragranular_minus_granular_GO": _seed_inference(xg_go),
            "unit_fraction_LO": _mean_sem(f_lo), "unit_fraction_GO": _mean_sem(f_go),
            "onset_latency_LO_ms": _mean_sem(lat_lo) if lat_lo else None,
            "onset_latency_GO_ms": _mean_sem(lat_go) if lat_go else None,
            "cluster_perm_LO_sig": bool(cl_lo["any_significant"]),
            "cluster_perm_GO_sig": bool(cl_go["any_significant"]),
            "timecourse_LO_mean": np.mean(np.concatenate(tc_lo, axis=0), axis=0).tolist(),
            "timecourse_GO_mean": np.mean(np.concatenate(tc_go, axis=0), axis=0).tolist(),
        }
    return {"protocol": protocol_name, "mean_rates_hz": mean_rates, "areas": res_areas}


def _run_3area_8x8_and_ablations(protocol_name: str, seeds: list[int], *, n_ep: int = 80) -> dict[str, Any]:
    S = len(seeds)
    streams, ep_lbls = [], []
    for si, s_val in enumerate(seeds):
        rng_sq = np.random.default_rng(92000 + s_val)
        ep1 = [("A", "A", "A", "A") if rng_sq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(n_ep)]
        ep2 = [("A", "A", "A", "B") if rng_sq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(n_ep)]
        ep3 = [tuple("A" if rng_sq.random() < 0.50 else "B" for _ in range(4)) for _ in range(n_ep)]
        if si % 2 == 0:
            streams.append(ep1 + ep2 + ep3)
            ep_lbls.append(["ep1"] * n_ep + ["ep2"] * n_ep + ["ep3"] * n_ep)
        else:
            streams.append(ep3 + ep1 + ep2)
            ep_lbls.append(["ep3"] * n_ep + ["ep1"] * n_ep + ["ep2"] * n_ep)

    burn = 10 if n_ep < 60 else 15

    def _eval(plastic: bool, fbp4: float, fb41: float) -> dict[str, Any]:
        sim = _simulate_3area_streams(streams, protocol_name, seeds=seeds, plastic=plastic, fb_pfc_v4=fbp4, fb_v4_v1=fb41)
        out: dict[str, Any] = {}
        for ar in AREAS:
            al = ar.lower()
            cb, late_go, cv_cross, tr_sd = [], [], [], []
            for si in range(S):
                re = np.mean(sim[f"p4_{al}_e"][si], axis=1)
                pop_m = np.mean(re, axis=1)
                late = np.mean(sim[f"p4_{al}_e"][si, :, 12:, :], axis=(1, 2))
                tr_sd.append(float(np.std(pop_m, ddof=1)))
                epl, sql = ep_lbls[si], sim["sequences"][si]
                e1 = [i for i, e in enumerate(epl) if e == "ep1"][burn:]
                e2 = [i for i, e in enumerate(epl) if e == "ep2"][burn:]
                b1 = [i for i in e1 if sql[i] == "AAAB"]
                a1 = [i for i in e1 if sql[i] == "AAAA"]
                a2 = [i for i in e2 if sql[i] == "AAAA"]
                b2 = [i for i in e2 if sql[i] == "AAAB"]
                cb.append(0.5 * (float(np.mean(pop_m[a1]) - np.mean(pop_m[b1])) + float(np.mean(pop_m[b2]) - np.mean(pop_m[a2]))))
                late_go.append(float(np.mean(late[a1]) - np.mean(late[a2])))
                tr_d = np.mean(re[a1], axis=0) - np.mean(re[a2], axis=0)
                te_d = np.mean(re[b2], axis=0) - np.mean(re[b1], axis=0)
                cv_cross.append(float(np.mean(np.sign(tr_d) * te_d)))
            out[ar] = {
                "trial_to_trial_sd_hz": _mean_sem(tr_sd),
                "counterbalanced_go_minus_std_hz": _seed_inference(cb),
                "late_120_500ms_go_hz": _seed_inference(late_go),
                "cross_epoch_pop_sign_cv": _seed_inference(cv_cross),
            }
        return out

    return {
        "protocol": protocol_name,
        "M2_3area_plastic": _eval(True, 1.0, 1.0),
        "M3c_3area_static": _eval(False, 1.0, 1.0),
        "Ablate_PFC_to_V4_FB": _eval(True, 0.0, 1.0),
        "Ablate_V4_to_V1_FB": _eval(True, 1.0, 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO P2: 3-Area Laminar Hierarchy")
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = DEV_SEEDS_8[:2] if args.smoke else DEV_SEEDS_8
    for s in seeds:
        _guard_seed(s)
    print(f"[P2 GLO] JAX backend: {jax.default_backend()}, n={len(seeds)} seeds (seed 2026 locked)", flush=True)

    n_h = 30 if args.smoke else 80
    n_c = 30 if args.smoke else 60
    n_p = 100 if args.smoke else 500
    wx500 = _eval_3area_wx_protocol("westerberg_xiong_500ms", seeds, n_hab=n_h, n_main=n_h, n_ctrl=n_c, n_perm=n_p)
    wx531 = _eval_3area_wx_protocol("canonical_531ms", seeds, n_hab=n_h, n_main=n_h, n_ctrl=n_c, n_perm=n_p)

    for lbl, r in (("500ms", wx500), ("531ms", wx531)):
        v1, v4, pf = r["areas"]["V1"], r["areas"]["V4"], r["areas"]["PFC"]
        print(
            f"  [{lbl}] LO(V1/V4/PFC)={v1['E_LO']['mean']:+.2f}/{v4['E_LO']['mean']:+.2f}/{pf['E_LO']['mean']:+.2f}Hz | "
            f"GO(PFC/V4/V1)={pf['E_GO']['mean']:+.2f}/{v4['E_GO']['mean']:+.2f}/{v1['E_GO']['mean']:+.2f}Hz | "
            f"lat_GO(PFC/V4/V1)={(pf['onset_latency_GO_ms'] or {}).get('mean')}/{(v4['onset_latency_GO_ms'] or {}).get('mean')}/{(v1['onset_latency_GO_ms'] or {}).get('mean')}ms | "
            f"XG_GO(V1/V4)={v1['extragranular_minus_granular_GO']['mean']:+.2f}/{v4['extragranular_minus_granular_GO']['mean']:+.2f}Hz",
            flush=True,
        )

    abl = _run_3area_8x8_and_ablations("canonical_531ms", seeds, n_ep=50 if args.smoke else 80)
    for k in ("M2_3area_plastic", "M3c_3area_static", "Ablate_PFC_to_V4_FB", "Ablate_V4_to_V1_FB"):
        a = abl[k]
        print(
            f"  [Ablation:{k}] late_GO(PFC/V4/V1)="
            f"{a['PFC']['late_120_500ms_go_hz']['mean']:+.2f}/{a['V4']['late_120_500ms_go_hz']['mean']:+.2f}/{a['V1']['late_120_500ms_go_hz']['mean']:+.2f}Hz",
            flush=True,
        )

    if args.smoke:
        print(f"[P2 GLO] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    t2_fix = _run_active_fixation_t2_check()
    out = {
        "schema_version": "fixation_glo_p2_multiarea_laminar_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "dev_seeds_8": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "dual_protocol_3area_hierarchy": {"westerberg_xiong_500ms": wx500, "canonical_531ms": wx531},
        "stepwise_hierarchical_ablations": abl,
        "active_fixation_t2_compatibility": t2_fix,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P2 GLO] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
