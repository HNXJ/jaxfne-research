#!/usr/bin/env python3
"""Fixation GLO P1-B: GPU-Vectorized Spiking LIF Emergent Sequence-Context & Latency Crossover.

Pre-sealed specification: docs/programme/SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md
Outputs: results/fixation_boat/fixation_glo_p1b_spiking_emergent_v1.json

Strictly development seeds [2018..2025] ONLY (seed 2026 strictly locked; k_v = 0.0 on all
non-oracle motor arms; ZERO stimulus omissions).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.paradigm.glo_protocols import (  # noqa: E402
    GLO_PROTOCOLS,
    assert_omission_free,
    cluster_permutation_test_1d,
    extract_onset_latency_ms,
    generate_glo_block_sequences,
)
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1b_spiking_emergent_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

_LGN_1MS_CACHE: dict[str, dict[str, np.ndarray]] = {}
_LIF_BLOCK_CACHE: dict[tuple[int, int, int, int, int, int], Any] = {}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_stat, t_p = stats.ttest_1samp(arr, 0.0) if n > 1 else (0.0, 1.0)
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
            n_ext += 1
    return {
        "n_seeds": n,
        "per_seed_deltas": [float(x) for x in arr],
        "mean": mu,
        "sem": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _mean_sem(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mu, "sem": sem, "n": n, "values": [float(x) for x in arr]}


def _build_lgn_2ms(protocol_name: str) -> dict[str, np.ndarray]:
    if protocol_name in _LGN_1MS_CACHE:
        return _LGN_1MS_CACHE[protocol_name]
    cfg = GLO_PROTOCOLS[protocol_name]
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    fa = generate_grating_frames(bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_a_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz)
    fb = generate_grating_frames(bank, duration_ms=cfg.p_ms, theta_deg=cfg.grating_b_deg, contrast=cfg.contrast, sf_cpd=0.04, tf_hz=cfg.tf_hz)
    ra = generate_lgn_rates(bank, fa)
    rb = generate_lgn_rates(bank, fb)
    ea = np.mean(np.abs(ra - bank.r_base_hz), axis=1)
    eb = np.mean(np.abs(rb - bank.r_base_hz), axis=1)
    ea /= max(float(np.mean(ea)), 1e-12)
    eb /= max(float(np.mean(eb)), 1e-12)
    n2_p = int(cfg.p_ms // 2)
    n2_d = int(cfg.d_ms // 2)
    ea2 = ea[: n2_p * 2].reshape(n2_p, 2).mean(axis=1)
    eb2 = eb[: n2_p * 2].reshape(n2_p, 2).mean(axis=1)
    out = {
        "A": np.stack([1.0 * ea2, 0.15 * ea2], axis=1).astype(np.float32),
        "B": np.stack([0.15 * eb2, 1.0 * eb2], axis=1).astype(np.float32),
        "D": np.zeros((n2_d, 2), dtype=np.float32),
    }
    _LGN_1MS_CACHE[protocol_name] = out
    return out


def _get_lif_block_fn(S: int, t_p: int, t_d: int, n_v1_e: int, n_h_e: int, n_trace: int) -> Any:
    key = (S, t_p, t_d, n_v1_e, n_h_e, n_trace)
    if key in _LIF_BLOCK_CACHE:
        return _LIF_BLOCK_CACHE[key]

    n_pv, n_sst = 16, 16
    n_v1 = n_v1_e + n_pv + n_sst
    n_h = n_h_e + n_pv + n_sst
    half_v1 = n_v1_e // 2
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
        plastic_f, fb_gain_f,
        W_v1_ee, W_v1_epv, W_v1_esst, W_v1_pve, W_v1_sste,
        W_v1_he, W_err_he, W_h_ee, W_h_epv, W_h_esst, W_h_pve, W_h_sste,
        W_fb, W_v1_trace, key_base,
    ):
        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len, key_slot):
            def _step(carry, xs):
                (
                    v_v1, ref_v1, ga_v1, gpv_v1, gsst_v1,
                    v_h, ref_h, ga_h, gn_h, gpv_h, gsst_h,
                    x_std, z_slow, fb_buf,
                ) = carry
                u_ab, t_idx = xs  # u_ab: (S, 2)
                active = t_idx < s_len
                k1, k2 = jax.random.split(jax.random.fold_in(key_slot, t_idx), 2)

                # STD update (U_std = 0.35, tau_rec = 650 ms)
                x_std = jnp.clip(x_std + (1.0 - x_std) * (dt_s / 0.65) - 0.35 * u_ab * x_std * dt_s * 3.5, 0.20, 1.0)
                eff_ab = u_ab * x_std

                # V1 conductance-based LIF (dt = 2 ms)
                bg_v1 = (jax.random.uniform(k1, shape=(S, n_v1)) < p_bg).astype(jnp.float32)
                ga_v1 = ga_v1 * dec_ampa + 0.22 * bg_v1
                gpv_v1 = gpv_v1 * dec_pv
                gsst_v1 = gsst_v1 * dec_sst
                ga_v1 = ga_v1.at[:, :half_v1].add(0.055 * c_ampa * eff_ab[:, 0:1])
                ga_v1 = ga_v1.at[:, half_v1:n_v1_e].add(0.055 * c_ampa * eff_ab[:, 1:2])

                # Delayed 80 ms top-down feedback H_E -> V1_E (40 * 2 ms)
                fb_sp = fb_buf[:, 0, :]  # (S, n_h_e)
                ga_v1 = ga_v1.at[:, :n_v1_e].add(fb_gain_f * jnp.einsum("si,sij->sj", fb_sp, W_fb))

                i_v1 = ga_v1 * (0.0 - v_v1)
                i_v1 = i_v1.at[:, :n_v1_e].add((gpv_v1 + gsst_v1) * (-80.0 - v_v1[:, :n_v1_e]))
                act_v1 = ref_v1 == 0
                v_v1 = jnp.where(act_v1, v_v1 + (-(v_v1 + 70.0) + i_v1 + 10.0) * (dt_ms / tau_m), -65.0)
                sp_v1 = act_v1 & (v_v1 >= -50.0)
                v_v1 = jnp.where(sp_v1, -65.0, v_v1)
                ref_v1 = jnp.where(sp_v1, 1, jnp.maximum(0, ref_v1 - 1))

                sp_v1_e = sp_v1[:, :n_v1_e].astype(jnp.float32)
                sp_v1_pv = sp_v1[:, n_v1_e : n_v1_e + n_pv].astype(jnp.float32)
                sp_v1_sst = sp_v1[:, n_v1_e + n_pv :].astype(jnp.float32)
                ga_v1 = ga_v1.at[:, :n_v1_e].add(jnp.einsum("si,sij->sj", sp_v1_e, W_v1_ee))
                ga_v1 = ga_v1.at[:, n_v1_e : n_v1_e + n_pv].add(jnp.einsum("si,sij->sj", sp_v1_e, W_v1_epv))
                ga_v1 = ga_v1.at[:, n_v1_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_v1_e, W_v1_esst))
                gpv_v1 = gpv_v1 + jnp.einsum("si,sij->sj", sp_v1_pv, W_v1_pve)
                gsst_v1 = gsst_v1 + jnp.einsum("si,sij->sj", sp_v1_sst, W_v1_sste)

                # Slow sequence trace z_slow in H
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", u_ab, W_v1_trace) * 2.2

                # Local predictive mismatch inside unassigned H (active during stimulus slots)
                err_ab = is_stim_f * jnp.maximum(0.0, u_ab - pred_ab)

                # H conductance-based LIF (dt = 2 ms)
                bg_h = (jax.random.uniform(k2, shape=(S, n_h)) < p_bg).astype(jnp.float32)
                ff_h = jnp.einsum("si,sij->sj", eff_ab, W_v1_he)
                err_h = jnp.einsum("si,sij->sj", err_ab, W_err_he)
                ga_h = ga_h * dec_ampa + 0.22 * bg_h
                ga_h = ga_h.at[:, :n_h_e].add(c_ampa * (ff_h + err_h))
                gn_h = gn_h * dec_nmda
                gn_h = gn_h.at[:, :n_h_e].add(0.15 * c_nmda * ff_h)
                gpv_h = gpv_h * dec_pv
                gsst_h = gsst_h * dec_sst

                i_h = (ga_h + gn_h) * (0.0 - v_h)
                i_h = i_h.at[:, :n_h_e].add((gpv_h + gsst_h) * (-80.0 - v_h[:, :n_h_e]))
                act_h = ref_h == 0
                v_h = jnp.where(act_h, v_h + (-(v_h + 70.0) + i_h + 10.0) * (dt_ms / tau_m), -65.0)
                sp_h = act_h & (v_h >= -50.0)
                v_h = jnp.where(sp_h, -65.0, v_h)
                ref_h = jnp.where(sp_h, 1, jnp.maximum(0, ref_h - 1))

                sp_h_e = sp_h[:, :n_h_e].astype(jnp.float32)
                sp_h_pv = sp_h[:, n_h_e : n_h_e + n_pv].astype(jnp.float32)
                sp_h_sst = sp_h[:, n_h_e + n_pv :].astype(jnp.float32)
                ga_h = ga_h.at[:, :n_h_e].add(jnp.einsum("si,sij->sj", sp_h_e, W_h_ee))
                ga_h = ga_h.at[:, n_h_e : n_h_e + n_pv].add(jnp.einsum("si,sij->sj", sp_h_e, W_h_epv))
                ga_h = ga_h.at[:, n_h_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_h_e, W_h_esst))
                gpv_h = gpv_h + jnp.einsum("si,sij->sj", sp_h_pv, W_h_pve)
                gsst_h = gsst_h + jnp.einsum("si,sij->sj", sp_h_sst, W_h_sste)

                fb_buf = jnp.concatenate([fb_buf[:, 1:, :], sp_h_e[:, None, :]], axis=1)
                new_carry = (
                    v_v1, ref_v1, ga_v1, gpv_v1, gsst_v1,
                    v_h, ref_h, ga_h, gn_h, gpv_h, gsst_h,
                    x_std, z_slow, fb_buf,
                )
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(active, nw, old), new_carry, carry)
                sp_out = tuple(
                    jnp.where(active, s_arr, jnp.float32(0.0))
                    for s_arr in (sp_v1_e, sp_v1_pv, sp_v1_sst, sp_h_e, sp_h_pv, sp_h_sst)
                )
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
            seq_s, ti = xs  # seq_s: (S, 4)
            k_tr = jax.random.fold_in(key_base, ti)
            ks = jax.random.split(k_tr, 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len, stim_pos, slot_k = s_xs
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[12]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / 0.040) ** 2) * (z_sl > 0.15)
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, sp_out = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len, slot_k)

                r_slot = jnp.sum(u_slot * (t_arange < s_len), axis=0) / jnp.maximum(s_len.astype(jnp.float32), 1.0)
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                do_plast = (plastic_f > 0.5) & (is_stim_f > 0.5)
                W_p_new = jnp.where(do_plast, jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                b_out = (
                    _bin10(sp_out[0]),
                    _bin10(sp_out[3]),
                    _bin10(sp_out[1]).mean(axis=2),
                    _bin10(sp_out[2]).mean(axis=2),
                    _bin10(sp_out[4]).mean(axis=2),
                    _bin10(sp_out[5]).mean(axis=2),
                )
                return (st_out, W_p_new), b_out

            (st, W_p), slot_bins = jax.lax.scan(
                _slot_step, (st_init, W_p_init), (slot_is_stim, slot_len, slot_stim_pos, ks)
            )

            # 1,500 ms blank ITI biophysical STD & slow-trace recovery
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[11]) * iti_decay_std
            z_new = st[12] * iti_decay_z
            st = (*st[:11], x_new, z_new, jnp.zeros_like(st[13]))

            b_v1e, b_he, b_v1pv, b_v1sst, b_hpv, b_hsst = slot_bins
            out_tr = (
                b_v1e[5], b_v1e[7],
                b_he[5], b_he[7],
                b_v1pv[5], b_v1pv[7],
                b_v1sst[5], b_v1sst[7],
                b_hpv[5], b_hpv[7],
                b_hsst[5], b_hsst[7],
            )
            return (st, W_p), out_tr

        _, outs = jax.lax.scan(_trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0])))
        return tuple(jnp.swapaxes(a, 0, 1) for a in outs)

    _LIF_BLOCK_CACHE[key] = _run_block
    return _run_block


def _simulate_batched_spiking_streams(
    streams_per_seed: list[list[tuple[str, str, str, str]]],
    protocol_name: str,
    *,
    seeds: list[int],
    plastic: bool = True,
    fb_gain: float = 1.0,
    noise_seed_offset: int = 0,
) -> dict[str, Any]:
    """Run GPU-vectorized 2-area spiking LIF across S seeds simultaneously with 1,500 ms blank ITI."""
    for s in seeds:
        _guard_seed(s)
    for seqs in streams_per_seed:
        assert_omission_free(seqs)

    S = len(seeds)
    n_v1_e, n_h_e, n_pv, n_sst = 80, 80, 16, 16
    n_v1, n_h = n_v1_e + n_pv + n_sst, n_h_e + n_pv + n_sst
    n_trace = 24
    drives = _build_lgn_2ms(protocol_name)
    t_p = drives["A"].shape[0]
    t_d = drives["D"].shape[0]

    # Seeded connectivity [S, ...]
    w_v1_ee, w_v1_epv, w_v1_esst, w_v1_pve, w_v1_sste = [], [], [], [], []
    w_v1_he, w_err_he, w_h_ee, w_h_epv, w_h_esst, w_h_pve, w_h_sste = [], [], [], [], [], [], []
    w_fb, w_v1_tr = [], []
    for s in seeds:
        rng = np.random.default_rng(s + 31000)
        w_v1_ee.append(((rng.random((n_v1_e, n_v1_e)) < 0.12) * rng.uniform(0.015, 0.030, size=(n_v1_e, n_v1_e))).astype(np.float32))
        w_v1_epv.append(((rng.random((n_v1_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_v1_e, n_pv))).astype(np.float32))
        w_v1_esst.append(((rng.random((n_v1_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_v1_e, n_sst))).astype(np.float32))
        w_v1_pve.append(((rng.random((n_pv, n_v1_e)) < 0.30) * rng.uniform(0.10, 0.22, size=(n_pv, n_v1_e))).astype(np.float32))
        w_v1_sste.append(((rng.random((n_sst, n_v1_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_v1_e))).astype(np.float32))

        w_v1_he.append(rng.uniform(0.009, 0.016, size=(2, n_h_e)).astype(np.float32))
        mm = (rng.random(n_h_e) < 0.25).astype(np.float32)
        w_err_he.append((mm[None, :] * rng.uniform(0.09, 0.15, size=(2, n_h_e))).astype(np.float32))
        w_h_ee.append(((rng.random((n_h_e, n_h_e)) < 0.12) * rng.uniform(0.015, 0.030, size=(n_h_e, n_h_e))).astype(np.float32))
        w_h_epv.append(((rng.random((n_h_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_h_e, n_pv))).astype(np.float32))
        w_h_esst.append(((rng.random((n_h_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_h_e, n_sst))).astype(np.float32))
        w_h_pve.append(((rng.random((n_pv, n_h_e)) < 0.30) * rng.uniform(0.10, 0.22, size=(n_pv, n_h_e))).astype(np.float32))
        w_h_sste.append(((rng.random((n_sst, n_h_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_h_e))).astype(np.float32))

        w_fb.append(((rng.random((n_h_e, n_v1_e)) < 0.25) * rng.uniform(0.06, 0.10, size=(n_h_e, n_v1_e))).astype(np.float32))
        wt = np.zeros((2, n_trace), dtype=np.float32)
        wt[0, :12] = rng.uniform(0.85, 1.15, size=12)
        wt[1, 12:] = rng.uniform(0.85, 1.15, size=12)
        w_v1_tr.append(wt)

    conn = tuple(
        jnp.asarray(np.stack(x))
        for x in (w_v1_ee, w_v1_epv, w_v1_esst, w_v1_pve, w_v1_sste, w_v1_he, w_err_he, w_h_ee, w_h_epv, w_h_esst, w_h_pve, w_h_sste, w_fb, w_v1_tr)
    )
    run_block = _get_lif_block_fn(S, t_p, t_d, n_v1_e, n_h_e, n_trace)

    state = (
        jnp.full((S, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((S, n_v1), dtype=jnp.int32),
        jnp.zeros((S, n_v1), dtype=jnp.float32), jnp.zeros((S, n_v1_e), dtype=jnp.float32), jnp.zeros((S, n_v1_e), dtype=jnp.float32),
        jnp.full((S, n_h), -68.0, dtype=jnp.float32), jnp.zeros((S, n_h), dtype=jnp.int32),
        jnp.zeros((S, n_h), dtype=jnp.float32), jnp.zeros((S, n_h), dtype=jnp.float32),
        jnp.zeros((S, n_h_e), dtype=jnp.float32), jnp.zeros((S, n_h_e), dtype=jnp.float32),
        jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, n_trace), dtype=jnp.float32),
        jnp.zeros((S, 40, n_h_e), dtype=jnp.float32),
    )

    W_pred_init = jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32)
    n_trials = len(streams_per_seed[0])
    seq_idx_np = np.zeros((n_trials, S, 4), dtype=np.int32)
    for si in range(S):
        for ti in range(n_trials):
            for pi in range(4):
                seq_idx_np[ti, si, pi] = 0 if streams_per_seed[si][ti][pi] == "A" else 1

    t_max = max(t_p, t_d)
    drv_a_pad = np.pad(drives["A"], ((0, t_max - t_p), (0, 0)))
    drv_b_pad = np.pad(drives["B"], ((0, t_max - t_p), (0, 0)))
    drv_d_pad = np.pad(drives["D"], ((0, t_max - t_d), (0, 0)))
    drv_lut = jnp.stack([jnp.asarray(drv_a_pad), jnp.asarray(drv_b_pad)], axis=0)
    drv_d = jnp.asarray(drv_d_pad)
    t_b0 = time.perf_counter()
    outs = run_block(
        state, W_pred_init, jnp.asarray(seq_idx_np), drv_lut, drv_d,
        jnp.float32(1.0 if plastic else 0.0), jnp.float32(fb_gain),
        *conn, jax.random.PRNGKey(84000 + int(noise_seed_offset)),
    )
    (
        p3_v1_e, p4_v1_e, p3_h_e, p4_h_e,
        p3_v1_pv, p4_v1_pv, p3_v1_sst, p4_v1_sst,
        p3_h_pv, p4_h_pv, p3_h_sst, p4_h_sst,
    ) = [np.asarray(a, dtype=np.float32) for a in outs]
    print(f"    [block] {protocol_name} S={S} n_trials={n_trials} plastic={plastic} fb={fb_gain} done in {time.perf_counter() - t_b0:.2f}s", flush=True)

    return {
        "sequences": [["".join(sq) for sq in seqs] for seqs in streams_per_seed],
        "p3_v1_e": p3_v1_e, "p4_v1_e": p4_v1_e,
        "p3_h_e": p3_h_e, "p4_h_e": p4_h_e,
        "p3_v1_pv": p3_v1_pv, "p4_v1_pv": p4_v1_pv,
        "p3_v1_sst": p3_v1_sst, "p4_v1_sst": p4_v1_sst,
        "p3_h_pv": p3_h_pv, "p4_h_pv": p4_h_pv,
        "p3_h_sst": p3_h_sst, "p4_h_sst": p4_h_sst,
    }


def _eval_wx_spiking_protocol(protocol_name: str, seeds: list[int], *, n_hab: int = 80, n_main: int = 80, n_ctrl: int = 60, n_perm: int = 500) -> dict[str, Any]:
    S = len(seeds)
    main_streams = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100) + generate_glo_block_sequences("main", n_main, seed=s + 200)
        for s in seeds
    ]
    n_ctrl_hab = n_hab
    ctrl_streams = [
        generate_glo_block_sequences("xxxx_yyyy_50_50", n_ctrl_hab + n_ctrl, seed=s + 300)
        for s in seeds
    ]

    sim_m = _simulate_batched_spiking_streams(main_streams, protocol_name, seeds=seeds, plastic=True, fb_gain=1.0, noise_seed_offset=0)
    sim_c = _simulate_batched_spiking_streams(ctrl_streams, protocol_name, seeds=seeds, plastic=True, fb_gain=1.0, noise_seed_offset=50000)

    v1_lo, h_lo, v1_go, h_go = [], [], [], []
    v1_go_p4d, h_go_p4d = [], []
    v1_pv_go, v1_sst_go, h_pv_go, h_sst_go = [], [], [], []
    v1_lo_f, h_lo_f, v1_go_f, h_go_f = [], [], [], []
    lat_lo_v1, lat_lo_h, lat_go_v1, lat_go_h = [], [], [], []
    all_h_go_m, all_h_go_c, all_v1_lo_m, all_v1_lo_c = [], [], [], []

    for si in range(S):
        m_sq = sim_m["sequences"][si][n_hab : n_hab + n_main]
        c_sq = sim_c["sequences"][si][n_ctrl_hab : n_ctrl_hab + n_ctrl]
        m_lo = np.array([q == "AAAB" for q in m_sq])
        m_go = np.array([q == "AAAA" for q in m_sq])
        c_xx = np.array([q == "AAAA" for q in c_sq])
        c_yy = np.array([q == "BBBB" for q in c_sq])

        dv1_mlo = sim_m["p4_v1_e"][si, n_hab : n_hab + n_main][m_lo] - sim_m["p3_v1_e"][si, n_hab : n_hab + n_main][m_lo]
        dv1_clo = sim_c["p4_v1_e"][si, n_ctrl_hab:][c_yy] - sim_c["p3_v1_e"][si, n_ctrl_hab:][c_yy]
        dv1_mgo = sim_m["p4_v1_e"][si, n_hab : n_hab + n_main][m_go] - sim_m["p3_v1_e"][si, n_hab : n_hab + n_main][m_go]
        dv1_cgo = sim_c["p4_v1_e"][si, n_ctrl_hab:][c_xx] - sim_c["p3_v1_e"][si, n_ctrl_hab:][c_xx]

        dh_mlo = sim_m["p4_h_e"][si, n_hab : n_hab + n_main][m_lo] - sim_m["p3_h_e"][si, n_hab : n_hab + n_main][m_lo]
        dh_clo = sim_c["p4_h_e"][si, n_ctrl_hab:][c_yy] - sim_c["p3_h_e"][si, n_ctrl_hab:][c_yy]
        dh_mgo = sim_m["p4_h_e"][si, n_hab : n_hab + n_main][m_go] - sim_m["p3_h_e"][si, n_hab : n_hab + n_main][m_go]
        dh_cgo = sim_c["p4_h_e"][si, n_ctrl_hab:][c_xx] - sim_c["p3_h_e"][si, n_ctrl_hab:][c_xx]

        v1_lo.append(float(np.mean(dv1_mlo) - np.mean(dv1_clo)))
        h_lo.append(float(np.mean(dh_mlo) - np.mean(dh_clo)))
        v1_go.append(float(np.mean(dv1_mgo) - np.mean(dv1_cgo)))
        h_go.append(float(np.mean(dh_mgo) - np.mean(dh_cgo)))
        v1_go_p4d.append(float(np.mean(sim_m["p4_v1_e"][si, n_hab : n_hab + n_main][m_go]) - np.mean(sim_c["p4_v1_e"][si, n_ctrl_hab:][c_xx])))
        h_go_p4d.append(float(np.mean(sim_m["p4_h_e"][si, n_hab : n_hab + n_main][m_go]) - np.mean(sim_c["p4_h_e"][si, n_ctrl_hab:][c_xx])))

        v1_pv_go.append(float(np.mean(sim_m["p4_v1_pv"][si, n_hab:][m_go] - sim_m["p3_v1_pv"][si, n_hab:][m_go]) - np.mean(sim_c["p4_v1_pv"][si, n_ctrl_hab:][c_xx] - sim_c["p3_v1_pv"][si, n_ctrl_hab:][c_xx])))
        v1_sst_go.append(float(np.mean(sim_m["p4_v1_sst"][si, n_hab:][m_go] - sim_m["p3_v1_sst"][si, n_hab:][m_go]) - np.mean(sim_c["p4_v1_sst"][si, n_ctrl_hab:][c_xx] - sim_c["p3_v1_sst"][si, n_ctrl_hab:][c_xx])))
        h_pv_go.append(float(np.mean(sim_m["p4_h_pv"][si, n_hab:][m_go] - sim_m["p3_h_pv"][si, n_hab:][m_go]) - np.mean(sim_c["p4_h_pv"][si, n_ctrl_hab:][c_xx] - sim_c["p3_h_pv"][si, n_ctrl_hab:][c_xx])))
        h_sst_go.append(float(np.mean(sim_m["p4_h_sst"][si, n_hab:][m_go] - sim_m["p3_h_sst"][si, n_hab:][m_go]) - np.mean(sim_c["p4_h_sst"][si, n_ctrl_hab:][c_xx] - sim_c["p3_h_sst"][si, n_ctrl_hab:][c_xx])))

        all_h_go_m.append(np.mean(dh_mgo, axis=0).T)
        all_h_go_c.append(np.mean(dh_cgo, axis=0).T)
        all_v1_lo_m.append(np.mean(dv1_mlo, axis=0).T)
        all_v1_lo_c.append(np.mean(dv1_clo, axis=0).T)

        def _u_lat(ma: np.ndarray, ca: np.ndarray) -> tuple[float, float | None]:
            ls = []
            for ui in range(ma.shape[2]):
                l = extract_onset_latency_ms(ma[:, :, ui], ca[:, :, ui], dt_ms=10.0, min_contiguous_ms=20.0)
                if l is not None:
                    ls.append(l)
            return float(len(ls) / ma.shape[2]), (float(np.mean(ls)) if ls else None)

        f1, l1 = _u_lat(dv1_mlo, dv1_clo)
        f2, l2 = _u_lat(dh_mlo, dh_clo)
        f3, l3 = _u_lat(dv1_mgo, dv1_cgo)
        f4, l4 = _u_lat(dh_mgo, dh_cgo)
        v1_lo_f.append(f1)
        h_lo_f.append(f2)
        v1_go_f.append(f3)
        h_go_f.append(f4)
        if l1 is not None: lat_lo_v1.append(l1)
        if l2 is not None: lat_lo_h.append(l2)
        if l3 is not None: lat_go_v1.append(l3)
        if l4 is not None: lat_go_h.append(l4)

    cl_lo = cluster_permutation_test_1d(np.concatenate(all_v1_lo_m, axis=0), np.concatenate(all_v1_lo_c, axis=0), n_perm=n_perm, seed=11)
    cl_go = cluster_permutation_test_1d(np.concatenate(all_h_go_m, axis=0), np.concatenate(all_h_go_c, axis=0), n_perm=n_perm, seed=12)
    return {
        "protocol": protocol_name,
        "mean_rates_hz": {
            "V1_E": float(np.mean(sim_m["p4_v1_e"])),
            "H_E": float(np.mean(sim_m["p4_h_e"])),
            "V1_PV": float(np.mean(sim_m["p4_v1_pv"])),
            "V1_SST": float(np.mean(sim_m["p4_v1_sst"])),
        },
        "V1_E_LO": _seed_inference(v1_lo),
        "H_E_LO": _seed_inference(h_lo),
        "V1_E_GO": _seed_inference(v1_go),
        "H_E_GO": _seed_inference(h_go),
        "V1_E_GO_p4_direct": _seed_inference(v1_go_p4d),
        "H_E_GO_p4_direct": _seed_inference(h_go_p4d),
        "V1_PV_GO": _seed_inference(v1_pv_go),
        "V1_SST_GO": _seed_inference(v1_sst_go),
        "H_PV_GO": _seed_inference(h_pv_go),
        "H_SST_GO": _seed_inference(h_sst_go),
        "unit_fraction_LO": {"V1": _mean_sem(v1_lo_f), "H": _mean_sem(h_lo_f)},
        "unit_fraction_GO": {"V1": _mean_sem(v1_go_f), "H": _mean_sem(h_go_f)},
        "onset_latency_ms": {
            "LO_V1": _mean_sem(lat_lo_v1) if lat_lo_v1 else None,
            "LO_H": _mean_sem(lat_lo_h) if lat_lo_h else None,
            "GO_V1": _mean_sem(lat_go_v1) if lat_go_v1 else None,
            "GO_H": _mean_sem(lat_go_h) if lat_go_h else None,
        },
        "cluster_perm_V1_LO_sig": bool(cl_lo["any_significant"]),
        "cluster_perm_H_GO_sig": bool(cl_go["any_significant"]),
        "timecourse_V1_LO_mean": np.mean(np.concatenate(all_v1_lo_m, axis=0) - np.concatenate(all_v1_lo_c, axis=0), axis=0).tolist(),
        "timecourse_H_GO_mean": np.mean(np.concatenate(all_h_go_m, axis=0) - np.concatenate(all_h_go_c, axis=0), axis=0).tolist(),
    }


def _run_spiking_8x8_reversal(protocol_name: str, seeds: list[int], *, n_ep: int = 80) -> dict[str, Any]:
    S = len(seeds)
    streams_per_seed, ep_labels_per_seed = [], []
    for si, s_val in enumerate(seeds):
        rng_seq = np.random.default_rng(91000 + s_val)
        ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(n_ep)]
        ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(n_ep)]
        ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(n_ep)]
        if si % 2 == 0:
            streams_per_seed.append(ep1 + ep2 + ep3)
            ep_labels_per_seed.append(["ep1"] * n_ep + ["ep2"] * n_ep + ["ep3"] * n_ep)
        else:
            streams_per_seed.append(ep3 + ep1 + ep2)
            ep_labels_per_seed.append(["ep3"] * n_ep + ["ep1"] * n_ep + ["ep2"] * n_ep)

    def _eval_arm(*, plastic: bool, fb_gain: float) -> dict[str, Any]:
        sim = _simulate_batched_spiking_streams(streams_per_seed, protocol_name, seeds=seeds, plastic=plastic, fb_gain=fb_gain)
        mh_hz, v1_late_go, tr_sd, prev_a, prev_b, cv_ev, cv_cross = [], [], [], [], [], [], []
        for si in range(S):
            re_p4 = np.mean(sim["p4_h_e"][si], axis=1)  # [240, N_HE]
            pop_m = np.mean(re_p4, axis=1)
            v1_late = np.mean(sim["p4_v1_e"][si, :, 12:, :], axis=(1, 2))
            tr_sd.append(float(np.std(pop_m, ddof=1)))
            ep_l = ep_labels_per_seed[si]
            sq_l = sim["sequences"][si]
            burn = 10 if n_ep < 60 else 15
            ep1_i = [i for i, e in enumerate(ep_l) if e == "ep1"][burn:]
            ep2_i = [i for i, e in enumerate(ep_l) if e == "ep2"][burn:]
            aaab_1 = [i for i in ep1_i if sq_l[i] == "AAAB"]
            aaaa_1 = [i for i in ep1_i if sq_l[i] == "AAAA"]
            aaaa_2 = [i for i in ep2_i if sq_l[i] == "AAAA"]
            aaab_2 = [i for i in ep2_i if sq_l[i] == "AAAB"]

            mh_hz.append(0.5 * ((float(np.mean(pop_m[aaaa_1]) - np.mean(pop_m[aaab_1]))) + (float(np.mean(pop_m[aaab_2]) - np.mean(pop_m[aaaa_2])))))
            v1_late_go.append(float(np.mean(v1_late[aaaa_1]) - np.mean(v1_late[aaaa_2])))

            pa1 = [i for i in aaaa_1 if i >= 1 and sq_l[i - 1][3] == "A"]
            pa0 = [i for i in aaab_1 if i >= 1 and sq_l[i - 1][3] == "A"]
            pb1 = [i for i in aaaa_1 if i >= 1 and sq_l[i - 1][3] == "B"]
            pb0 = [i for i in aaab_1 if i >= 1 and sq_l[i - 1][3] == "B"]
            if pa1 and pa0: prev_a.append(float(np.mean(pop_m[pa1]) - np.mean(pop_m[pa0])))
            if pb1 and pb0: prev_b.append(float(np.mean(pop_m[pb1]) - np.mean(pop_m[pb0])))

            odd_go = np.mean(np.concatenate([re_p4[aaaa_1[::2]], re_p4[aaab_2[::2]]], axis=0), axis=0)
            odd_st = np.mean(np.concatenate([re_p4[aaab_1[::2]], re_p4[aaaa_2[::2]]], axis=0), axis=0)
            ev_go = np.mean(np.concatenate([re_p4[aaaa_1[1::2]], re_p4[aaab_2[1::2]]], axis=0), axis=0)
            ev_st = np.mean(np.concatenate([re_p4[aaab_1[1::2]], re_p4[aaaa_2[1::2]]], axis=0), axis=0)
            cv_ev.append(float(np.mean(np.sign(odd_go - odd_st) * (ev_go - ev_st))))

            tr_d = np.mean(re_p4[aaaa_1], axis=0) - np.mean(re_p4[aaaa_2], axis=0)
            te_d = np.mean(re_p4[aaab_2], axis=0) - np.mean(re_p4[aaab_1], axis=0)
            cv_cross.append(float(np.mean(np.sign(tr_d) * te_d)))

        return {
            "trial_to_trial_sd_hz": _mean_sem(tr_sd),
            "counterbalanced_go_minus_std_hz": _seed_inference(mh_hz),
            "v1_late_120_500ms_go_hz": _seed_inference(v1_late_go),
            "one_trial_back_prevA": _seed_inference(prev_a) if len(prev_a) == S else _mean_sem(prev_a),
            "one_trial_back_prevB": _seed_inference(prev_b) if len(prev_b) == S else _mean_sem(prev_b),
            "strict_even_pop_sign_cv": _seed_inference(cv_ev),
            "cross_epoch_pop_sign_cv": _seed_inference(cv_cross),
        }

    m2 = _eval_arm(plastic=True, fb_gain=1.0)
    m3c = _eval_arm(plastic=False, fb_gain=1.0)
    m2_nofb = _eval_arm(plastic=True, fb_gain=0.0)
    diff_vs_m3c = _seed_inference([a - b for a, b in zip(m2["counterbalanced_go_minus_std_hz"]["per_seed_deltas"], m3c["counterbalanced_go_minus_std_hz"]["per_seed_deltas"])])
    return {
        "protocol": protocol_name,
        "M2_spiking_emergent": m2,
        "M3c_static_control": m3c,
        "M2_topdown_fb_ablated": m2_nofb,
        "M2_minus_M3c_go_hz": diff_vs_m3c,
    }


def _run_ed7_lo_deviance(protocol_name: str, seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p_lo in (1.00, 0.80, 0.125):
        m_st = [generate_glo_block_sequences("habituation", 40, seed=s + 4100) + generate_glo_block_sequences("main", 80, seed=s + 4200 + int(round(p_lo * 1000)), lo_prob=p_lo) for s in seeds]
        c_st = [generate_glo_block_sequences("xxxx_yyyy_50_50", 120, seed=s + 4300) for s in seeds]
        sm = _simulate_batched_spiking_streams(m_st, protocol_name, seeds=seeds, plastic=True, fb_gain=1.0, noise_seed_offset=0)
        sc = _simulate_batched_spiking_streams(c_st, protocol_name, seeds=seeds, plastic=True, fb_gain=1.0, noise_seed_offset=50000)
        v1_v, h_v = [], []
        for si in range(len(seeds)):
            mlo = np.array([q == "AAAB" for q in sm["sequences"][si][40:]])
            cyy = np.array([q == "BBBB" for q in sc["sequences"][si][60:]])
            v1_v.append(float(np.mean(sm["p4_v1_e"][si, 40:][mlo] - sm["p3_v1_e"][si, 40:][mlo]) - np.mean(sc["p4_v1_e"][si, 60:][cyy] - sc["p3_v1_e"][si, 60:][cyy])))
            h_v.append(float(np.mean(sm["p4_h_e"][si, 40:][mlo] - sm["p3_h_e"][si, 40:][mlo]) - np.mean(sc["p4_h_e"][si, 60:][cyy] - sc["p3_h_e"][si, 60:][cyy])))
        out[f"p_lo_{p_lo:.3f}"] = {"lo_prob": p_lo, "V1_E_LO_hz": _seed_inference(v1_v), "H_E_LO_hz": _seed_inference(h_v)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO P1-B: GPU-Vectorized Spiking LIF Emergent Context")
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = DEV_SEEDS_8[:2] if args.smoke else DEV_SEEDS_8
    for s in seeds:
        _guard_seed(s)
    print(f"[P1-B GLO] JAX backend: {jax.default_backend()}, n={len(seeds)} seeds (seed 2026 locked)", flush=True)

    n_h_tr = 30 if args.smoke else 80
    n_c_tr = 30 if args.smoke else 60
    n_perm = 100 if args.smoke else 500
    wx500 = _eval_wx_spiking_protocol("westerberg_xiong_500ms", seeds, n_hab=n_h_tr, n_main=n_h_tr, n_ctrl=n_c_tr, n_perm=n_perm)
    wx531 = _eval_wx_spiking_protocol("canonical_531ms", seeds, n_hab=n_h_tr, n_main=n_h_tr, n_ctrl=n_c_tr, n_perm=n_perm)
    print(
        f"  [500ms] rates={wx500['mean_rates_hz']} | V1_LO={wx500['V1_E_LO']['mean']:+.2f}Hz (p={wx500['V1_E_LO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"H_GO={wx500['H_E_GO']['mean']:+.2f}Hz (p={wx500['H_E_GO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"V1_GO={wx500['V1_E_GO']['mean']:+.2f}Hz, H_GO_p4dir={wx500['H_E_GO_p4_direct']['mean']:+.2f}Hz | "
        f"lat_GO_H={(wx500['onset_latency_ms']['GO_H'] or {}).get('mean')}ms vs GO_V1={(wx500['onset_latency_ms']['GO_V1'] or {}).get('mean')}ms",
        flush=True,
    )
    print(
        f"  [531ms] V1_LO={wx531['V1_E_LO']['mean']:+.2f}Hz (p={wx531['V1_E_LO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"H_GO={wx531['H_E_GO']['mean']:+.2f}Hz (p={wx531['H_E_GO']['exact_sign_flip_p_two_sided']:.4f}), "
        f"V1_GO={wx531['V1_E_GO']['mean']:+.2f}Hz | "
        f"lat_GO_H={(wx531['onset_latency_ms']['GO_H'] or {}).get('mean')}ms vs GO_V1={(wx531['onset_latency_ms']['GO_V1'] or {}).get('mean')}ms",
        flush=True,
    )

    rev531 = _run_spiking_8x8_reversal("canonical_531ms", seeds, n_ep=50 if args.smoke else 80)
    m2 = rev531["M2_spiking_emergent"]
    print(
        f"  [8x8 Spiking Reversal] M2_GO={m2['counterbalanced_go_minus_std_hz']['mean']:+.2f}Hz (p={m2['counterbalanced_go_minus_std_hz']['exact_sign_flip_p_two_sided']:.4f}), "
        f"tr_SD={m2['trial_to_trial_sd_hz']['mean']:.2f}Hz, V1_late_GO={m2['v1_late_120_500ms_go_hz']['mean']:+.2f}Hz, "
        f"cross_CV={m2['cross_epoch_pop_sign_cv']['mean']:+.2f} (p={m2['cross_epoch_pop_sign_cv']['exact_sign_flip_p_two_sided']:.4f}) vs "
        f"M3c={rev531['M3c_static_control']['counterbalanced_go_minus_std_hz']['mean']:+.2f}Hz | "
        f"FB_ablated V1_late_GO={rev531['M2_topdown_fb_ablated']['v1_late_120_500ms_go_hz']['mean']:+.2f}Hz",
        flush=True,
    )

    if args.smoke:
        print(f"[P1-B GLO] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    ed7 = _run_ed7_lo_deviance("westerberg_xiong_500ms", seeds)
    from run_fixation_glo_p1_emergent_context import _run_active_fixation_t2_check  # noqa: E402
    t2_fix = _run_active_fixation_t2_check()

    out = {
        "schema_version": "fixation_glo_p1b_spiking_emergent_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "dev_seeds_8": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "dual_protocol_westerberg_xiong": {"westerberg_xiong_500ms": wx500, "canonical_531ms": wx531},
        "deconfounded_8x8_reversal_and_ablations": rev531,
        "lo_deviance_probability_scaling": ed7,
        "active_fixation_t2_compatibility": t2_fix,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P1-B GLO] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
