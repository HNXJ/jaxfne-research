#!/usr/bin/env python3
"""G-LANSA Phase 5 (Priority 1): 8-Seed Mechanistic Decomposition of P5 Deep Slow Recurrence.

Decomposes Phase 4's P5 intervention across n = 8 seeds [0..7] into:
  - F00_H3_baseline          : W_DD=1.0x, tau_AMPA=2.0 ms, 6-iter Siegle rate homeostasis
  - F10_WDD_only             : W_DD=1.8x, tau_AMPA=2.0 ms, 6-iter Siegle rate homeostasis
  - F01_tauAMPA_colwide_only : W_DD=1.0x, col-wide tau_AMPA=6.0 ms, 6-iter Siegle rate homeostasis
  - F11_full_P5_rehomeo      : W_DD=1.8x, col-wide tau_AMPA=6.0 ms, 6-iter Siegle rate homeostasis
  - F11_no_rehomeo_fixed_ext : W_DD=1.8x, col-wide tau_AMPA=6.0 ms, frozen F00 external rates
  - F11_deep_only_tauAMPA_D  : W_DD=1.8x, deep-only tau_AMPA_D=6.0 ms (S/M=2.0 ms), 6-iter homeostasis
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase4 import _build_physiological_cable_operator  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _e_layer_masks,
    _score_power_map_full,
)

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase5_p5_decomp_v1.json"
_JIT_SCAN_P5_CACHE: dict[tuple[Any, ...], Any] = {}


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


def _simulate_cached_p5(
    params: Any,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre: np.ndarray,
    edge_post: np.ndarray,
    edge_weight_nS: np.ndarray,
    edge_receptor: np.ndarray,
    edge_delay_steps: np.ndarray,
    receptor_reversal_mV: tuple[float, ...],
    receptor_tau_ms: tuple[float, ...],
    I_ext_pA: np.ndarray,
    ext_targets: np.ndarray,
    ext_lambda: np.ndarray,
    ext_weight_nS: float,
    ext_delay_steps: int,
    key: Any,
    sample_e_idx: np.ndarray,
    R_eph: np.ndarray,
    C_eph: np.ndarray,
    e_op: np.ndarray,
    record_q: bool,
    e_layer_masks: np.ndarray,
    I_stim_1ms_pA: np.ndarray,
) -> dict[str, Any]:
    """Cached JIT scan matching ec.simulate_adex_with_ephaptic_and_currents, supporting R in {3, 4, 5}."""
    import jax.numpy as jnp

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])

    cache_key = (N, int(edge_pre.size), n_ms, float(dt_ms), R, L, bool(record_q), int(sample_e_idx.size), tuple(float(x) for x in receptor_tau_ms))
    if cache_key not in _JIT_SCAN_P5_CACHE:
        tau = np.asarray(receptor_tau_ms, dtype=np.float64)
        decay_j = jnp.asarray(np.exp(-dt_ms / tau), dtype)
        rev_j = jnp.asarray(receptor_reversal_mV, dtype)
        d_ext = int(ext_delay_steps)
        w_ext_j = jnp.asarray(ext_weight_nS, dtype)

        def _run_jit(
            pre_j, seg_j, wmag_j, lag_j, targets_j, lam_vec_j, I_const, sample_j,
            R_eph_j, C_eph_j, e_op_j, e_w_j, stim_1ms_j, rkey0,
        ):
            p_params = params

            def _one_step(carry, stim_step):
                V, w, ref, g, g_rec, ring, ering, q_prev, t, rkey = carry
                rkey, ks = jax.random.split(rkey)

                arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
                added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
                g_rec = g_rec * decay_j[None, :] + added
                g = g * decay_j[None, :] + added

                earr = ering[(t - d_ext) % L]
                g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))

                I_tot_all = g * (rev_j[None, :] - V[:, None])
                if R == 5:
                    I_tot_sample = jnp.stack(
                        [I_tot_all[sample_j, 0] + I_tot_all[sample_j, 3] + I_tot_all[sample_j, 4], I_tot_all[sample_j, 1], I_tot_all[sample_j, 2]],
                        axis=1,
                    )
                    I_tot_3rec_all = jnp.stack(
                        [I_tot_all[:, 0] + I_tot_all[:, 3] + I_tot_all[:, 4], I_tot_all[:, 1], I_tot_all[:, 2]],
                        axis=1,
                    )
                elif R == 4:
                    I_tot_sample = jnp.stack(
                        [I_tot_all[sample_j, 0] + I_tot_all[sample_j, 3], I_tot_all[sample_j, 1], I_tot_all[sample_j, 2]],
                        axis=1,
                    )
                    I_tot_3rec_all = jnp.stack(
                        [I_tot_all[:, 0] + I_tot_all[:, 3], I_tot_all[:, 1], I_tot_all[:, 2]],
                        axis=1,
                    )
                else:
                    I_tot_sample = I_tot_all[sample_j, :]
                    I_tot_3rec_all = I_tot_all

                I_eph = jnp.matmul(C_eph_j, q_prev)
                I_syn_net_all = jnp.sum(I_tot_all, axis=1)
                I_step = I_syn_net_all + I_const + I_eph + stim_step
                (V, w, ref), spk = ea.adex_step((V, w, ref), I_step, p_params, dt_ms, "default")
                q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec_all)
                dV_eph_all = I_eph / p_params.gL_nS
                ring = ring.at[t % L].set(spk)
                extc = jax.random.poisson(ks, lam_vec_j).astype(jnp.int32)
                ering = ering.at[t % L].set(extc)
                outs = (
                    spk,
                    I_tot_sample,
                    jnp.matmul(e_w_j, dV_eph_all ** 2),
                )
                return (V, w, ref, g, g_rec, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, stim_ms):
                step_xs = jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0]))
                carry, (spks, itot, dvsq) = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(dvsq, axis=0))

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), dtype)
            g0 = jnp.zeros((N, R), dtype)
            g_rec0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            init = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, (spks_ms, itot_1ms, dvsq_1ms) = jax.lax.scan(_ms_block, init, stim_1ms_j, length=n_ms)
            return spks_ms.reshape((n_ms * bin_steps, N)), itot_1ms, dvsq_1ms

        _JIT_SCAN_P5_CACHE[cache_key] = jax.jit(_run_jit)

    import jax.numpy as jnp

    fn = _JIT_SCAN_P5_CACHE[cache_key]
    seg_idx = np.asarray(edge_post, dtype=np.int32) * R + np.asarray(edge_receptor, dtype=np.int32)
    spks, itot_1ms, dvsq_1ms = fn(
        jnp.asarray(edge_pre, jnp.int32),
        jnp.asarray(seg_idx, jnp.int32),
        jnp.asarray(edge_weight_nS, dtype),
        jnp.asarray(edge_delay_steps, jnp.int32),
        jnp.asarray(ext_targets, jnp.int32),
        jnp.asarray(ext_lambda, dtype),
        jnp.asarray(I_ext_pA, dtype),
        jnp.asarray(sample_e_idx, jnp.int32),
        jnp.asarray(R_eph, dtype),
        jnp.asarray(C_eph, dtype),
        jnp.asarray(e_op, dtype),
        jnp.asarray(e_layer_masks / np.maximum(np.sum(e_layer_masks, axis=1, keepdims=True), 1.0), dtype),
        jnp.asarray(I_stim_1ms_pA, dtype),
        key,
    )
    return {
        "spikes": np.asarray(spks),
        "I_tot_1ms": np.asarray(itot_1ms),
        "dV_eph_rms_mV": np.sqrt(np.mean(np.asarray(dvsq_1ms), axis=0)),
    }


def _calibrate_spontaneous_rates_p5(
    spec: dict[str, Any],
    *,
    alpha_eph: float,
    base_ext_hz: float = 700.0,
    n_iters: int = 6,
) -> dict[str, Any]:
    dt_ms = 0.2
    n_steps = int(round(1500.0 / dt_ms))
    discard_steps = int(round(400.0 / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))
    lam_pop_hz = {pname: float(base_ext_hz) for pname in spec["pop_names"]}
    I_ext = np.zeros(spec["n_total"], dtype=np.float32)
    I_stim_zero = np.zeros((1500, spec["n_total"]), dtype=np.float32)
    hist_err: list[float] = []

    for it in range(n_iters):
        lam_vec = np.zeros(spec["n_total"], dtype=np.float64)
        for pname, sl in spec["pop_slices"].items():
            lam_vec[sl] = lam_pop_hz[pname] * (dt_ms / 1000.0)
        sim = _simulate_cached_p5(
            spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
            I_ext_pA=I_ext, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(7100 + it),
            sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
            e_op=eph["e_op"], record_q=False, e_layer_masks=_e_layer_masks(spec), I_stim_1ms_pA=I_stim_zero,
        )
        sp = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
        eval_s = (sp.shape[0] * dt_ms) * 1e-3
        rel_errs = []
        for pname, sl in spec["pop_slices"].items():
            lay, ct = pname.split("_")
            tgt = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            obs = float(sp[:, sl].sum() / max(eval_s * (sl.stop - sl.start), 1e-12))
            err = (tgt - obs) / max(tgt, 1.0)
            rel_errs.append(abs(err))
            lam_pop_hz[pname] = float(np.clip(lam_pop_hz[pname] * (1.0 + 0.35 * np.clip(err, -0.6, 0.8)), 150.0, 2200.0))
        hist_err.append(float(np.mean(rel_errs)))

    return {"lam_pop_hz": lam_pop_hz, "mean_rel_rate_err_by_iter": hist_err}


def main() -> None:
    t0 = time.perf_counter()
    print(f"JAX backend: {jax.default_backend()}", flush=True)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    dt_ms = 0.2
    duration_s = 4.0
    n_steps = int(round(duration_s * 1000.0 / dt_ms))
    discard_ms = 500
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds = list(range(8))  # n = 8 seeds [0..7]

    # Build canonical H3 spec (identical to Phase 2/3/4)
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)
    delays = np.full(spec_h3["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(spec_h3)
    I_ext0 = np.zeros(spec_h3["n_total"], dtype=np.float32)

    # Verify cached_jit_bit_identical over 100 ms
    cal_h3 = _calibrate_spontaneous_rates_p5(spec_h3, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    lam_h3_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pname, sl in spec_h3["pop_slices"].items():
        lam_h3_vec[sl] = float(cal_h3["lam_pop_hz"][pname]) * (dt_ms / 1000.0)
    eph_h3 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)
    stim_100 = np.zeros((100, spec_h3["n_total"]), dtype=np.float32)
    ref_100 = ec.simulate_adex_with_ephaptic_and_currents(
        spec_h3["params"], n_steps=500, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
        edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
        I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_h3_vec,
        ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800),
        sample_e_idx=sample_e_idx, shared_ext_frac=0.0, R_eph=eph_h3["R_eph"], C_eph=eph_h3["C_eph"],
        e_op=eph_h3["e_op"], alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stim_100,
    )
    chk_100 = _simulate_cached_p5(
        spec_h3["params"], n_steps=500, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
        edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
        I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_h3_vec,
        ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800),
        sample_e_idx=sample_e_idx, R_eph=eph_h3["R_eph"], C_eph=eph_h3["C_eph"],
        e_op=eph_h3["e_op"], record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stim_100,
    )
    assert int(np.sum(ref_100["spikes"] != chk_100["spikes"])) == 0
    print("[Bit-parity] 100 ms cached_jit_bit_identical = True (0 spike diffs)", flush=True)

    # Operators P0 (baseline macaque V1) and P4 (combined physiological)
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    assert float(pop_v1["max_kirchhoff_err"]) < 1e-12
    sl_s, sl_m, sl_d = spec_h3["pop_slices"]["S_E"], spec_h3["pop_slices"]["M_E"], spec_h3["pop_slices"]["D_E"]
    n_se, n_me, n_de = sl_s.stop - sl_s.start, sl_m.stop - sl_m.start, sl_d.stop - sl_d.start
    mean_ne = (n_se + n_me + n_de) / 3.0
    chen_w = {"S": n_se / mean_ne, "M": n_me / mean_ne, "D": n_de / mean_ne}
    K_p4, kcl_p4 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
        soma_ums={"S": 16.0, "M": 14.0, "D": 24.0},
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
        layer_weights=chen_w,
    )
    assert kcl_p4 < 1e-12

    d_e_start, d_e_stop = sl_d.start, sl_d.stop
    in_de = (spec_h3["edge_pre"] >= d_e_start) & (spec_h3["edge_pre"] < d_e_stop) & (spec_h3["edge_post"] >= d_e_start) & (spec_h3["edge_post"] < d_e_stop)
    d_all_start = spec_h3["pop_slices"]["D_E"].start
    d_all_stop = max(spec_h3["pop_slices"][f"D_{ct}"].stop for ct in ("E", "PV", "SST", "VIP"))
    target_in_d = (spec_h3["edge_post"] >= d_all_start) & (spec_h3["edge_post"] < d_all_stop)

    def _build_arm_spec(w_dd_scale: float, tau_ampa_mode: str) -> dict[str, Any]:
        sp = copy.deepcopy(spec_h3)
        sp["edge_weight_nS"] = sp["edge_weight_nS"].copy()
        sp["edge_weight_nS"][in_de] *= w_dd_scale
        if tau_ampa_mode == "2ms":
            pass
        elif tau_ampa_mode == "6ms_colwide":
            taus = list(sp["receptor_tau_ms"])
            taus[0] = 6.0
            sp["receptor_tau_ms"] = tuple(taus)
        elif tau_ampa_mode == "6ms_deep_only":
            # Add 5th receptor slot (E_rev = 0.0 mV, tau = 6.0 ms) for AMPA synapses targeting D
            sp["receptor_reversal_mV"] = tuple(list(sp["receptor_reversal_mV"]) + [0.0])
            sp["receptor_tau_ms"] = tuple(list(sp["receptor_tau_ms"]) + [6.0])
            sp["edge_receptor"] = sp["edge_receptor"].copy()
            mask_d_ampa = (sp["edge_receptor"] == 0) & target_in_d
            sp["edge_receptor"][mask_d_ampa] = 4
        else:
            raise ValueError(tau_ampa_mode)
        return sp

    arm_defs = [
        ("F00_H3_baseline", 1.0, "2ms", True),
        ("F10_WDD_only", 1.8, "2ms", True),
        ("F01_tauAMPA_colwide_only", 1.0, "6ms_colwide", True),
        ("F11_full_P5_rehomeo", 1.8, "6ms_colwide", True),
        ("F11_no_rehomeo_fixed_ext", 1.8, "6ms_colwide", False),
        ("F11_deep_only_tauAMPA_D", 1.8, "6ms_deep_only", True),
    ]

    stims = {
        s: _build_lgn_cortical_drive(
            bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=31000 + s, tuned_tc=True
        )[0]
        for s in seeds
    }

    arms_out: dict[str, Any] = {}
    for arm_name, wdd, tmode, do_homeo in arm_defs:
        sp_a = _build_arm_spec(wdd, tmode)
        if do_homeo:
            cal_a = _calibrate_spontaneous_rates_p5(sp_a, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
            lam_hz = cal_a["lam_pop_hz"]
        else:
            lam_hz = cal_h3["lam_pop_hz"]
        lam_vec = np.zeros(sp_a["n_total"], dtype=np.float64)
        for pname, sl in sp_a["pop_slices"].items():
            lam_vec[sl] = float(lam_hz[pname]) * (dt_ms / 1000.0)
        eph_a = ec.build_eph1_operators_for_emergence_spec(sp_a, 1.0)
        arm_delays = np.full(sp_a["edge_pre"].size, ext_delay_steps, dtype=np.int32)

        seed_rows = []
        for s in seeds:
            sim_a = _simulate_cached_p5(
                sp_a["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_a["edge_pre"], edge_post=sp_a["edge_post"],
                edge_weight_nS=sp_a["edge_weight_nS"], edge_receptor=sp_a["edge_receptor"], edge_delay_steps=arm_delays,
                receptor_reversal_mV=sp_a["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_a["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp_a["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(sp_a["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_a["R_eph"], C_eph=eph_a["C_eph"],
                e_op=eph_a["e_op"], record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
            )
            ha = _herrera_sl_map_and_metrics(sim_a["spikes"][discard_steps:], sp_a, dt_ms=dt_ms, bin_ms=2.0)
            lfp0 = ec.evaluate_endogenous_lfp_forward(sim_a["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
            lfp4 = ec.evaluate_endogenous_lfp_forward(sim_a["I_tot_1ms"], K_p4, CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
            sc0 = _score_power_map_full(lfp0["P_endog"])
            sc4 = _score_power_map_full(lfp4["P_endog"])
            seed_rows.append({
                "D_over_S_ab_herrera": ha["D_over_S_ab_herrera"],
                "M_over_D_gm50_80_herrera": ha["M_over_D_gm50_80_herrera"],
                "mean_e_pairwise_sync_10ms": ha["mean_e_pairwise_sync_10ms"],
                "S_E_hz": ha["pop_rates_hz"]["S_E"],
                "M_E_hz": ha["pop_rates_hz"]["M_E"],
                "D_E_hz": ha["pop_rates_hz"]["D_E"],
                "M_PV_hz": ha["pop_rates_hz"]["M_PV"],
                "P0_V1_r_ab": sc0["r_ab"],
                "P0_V1_r_gm40": sc0["r_gm40"],
                "P0_ds_ab": sc0["ds_ab"],
                "P4_V1_r_ab": sc4["r_ab"],
                "P4_V1_r_gm40": sc4["r_gm40"],
            })

        summary_a = {k: _mean_sem([float(r[k]) for r in seed_rows]) for k in seed_rows[0]}
        arms_out[arm_name] = {
            "w_dd_scale": wdd,
            "tau_ampa_mode": tmode,
            "rehomeostasis": do_homeo,
            "calibrated_lam_pop_hz": {k: float(v) for k, v in lam_hz.items()},
            "metrics": summary_a,
        }
        print(
            f"  {arm_name}: D/S_ab={summary_a['D_over_S_ab_herrera']['mean']:.3f}, "
            f"M/D_gm={summary_a['M_over_D_gm50_80_herrera']['mean']:.3f}, "
            f"P0_r_ab={summary_a['P0_V1_r_ab']['mean']:+.3f} (sem={summary_a['P0_V1_r_ab']['sem']:.3f}), "
            f"P0_r_gm={summary_a['P0_V1_r_gm40']['mean']:+.3f}",
            flush=True,
        )

    # Exact 8-seed factorial contrasts
    key_metrics = ("P0_V1_r_ab", "P0_V1_r_gm40", "D_over_S_ab_herrera", "M_over_D_gm50_80_herrera", "S_E_hz", "M_E_hz", "D_E_hz")

    def _vals(arm_k: str, met: str) -> list[float]:
        return arms_out[arm_k]["metrics"][met]["values"]

    contrasts = {}
    for met in key_metrics:
        f00 = _vals("F00_H3_baseline", met)
        f10 = _vals("F10_WDD_only", met)
        f01 = _vals("F01_tauAMPA_colwide_only", met)
        f11 = _vals("F11_full_P5_rehomeo", met)
        fno = _vals("F11_no_rehomeo_fixed_ext", met)
        fdp = _vals("F11_deep_only_tauAMPA_D", met)
        contrasts[met] = {
            "main_effect_W_DD": _seed_inference([0.5 * (b - a) + 0.5 * (d - c) for a, b, c, d in zip(f00, f10, f01, f11)]),
            "main_effect_tau_AMPA_colwide": _seed_inference([0.5 * (c - a) + 0.5 * (d - b) for a, b, c, d in zip(f00, f10, f01, f11)]),
            "interaction_W_DD_x_tau_AMPA": _seed_inference([(d - b) - (c - a) for a, b, c, d in zip(f00, f10, f01, f11)]),
            "homeostasis_effect": _seed_inference([a - b for a, b in zip(f11, fno)]),
            "deep_only_vs_colwide_tau": _seed_inference([a - b for a, b in zip(fdp, f11)]),
            "F10_minus_F00": _seed_inference([a - b for a, b in zip(f10, f00)]),
            "F01_minus_F00": _seed_inference([a - b for a, b in zip(f01, f00)]),
            "F11_minus_F00": _seed_inference([a - b for a, b in zip(f11, f00)]),
            "F11_no_rehomeo_minus_F00": _seed_inference([a - b for a, b in zip(fno, f00)]),
            "F11_deep_only_minus_F00": _seed_inference([a - b for a, b in zip(fdp, f00)]),
        }

    out = {
        "schema_version": "lansa_herrera_phase5_p5_decomp_v1",
        "cached_jit_bit_identical": True,
        "max_kirchhoff_err": max(float(pop_v1["max_kirchhoff_err"]), float(kcl_p4)),
        "runtime_s": float(time.perf_counter() - t0),
        "seeds": seeds,
        "arms": arms_out,
        "factorial_contrasts_8seed": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
