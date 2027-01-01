#!/usr/bin/env python3
"""Phase 8 (P0 + P3): Fractional-Cycle Window Causality & De-Confounded Graded Ephaptic Sweep.

Pre-sealed specification: docs/laminar_motif/SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md
Outputs: results/lansa_divergence/lansa_phase8_p0_p3_window_and_ephaptic_v1.json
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
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402
from diagnose_phase7_negative_dprime import _build_tuned_w_tc  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _phase_randomize_q_surrogate,
    _simulate_cached_p6,
    _with_5th_ext_slot,
)
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
    _seed_inference,
)
from scipy import stats  # noqa: E402

SPEC_PATH = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase8_p0_p3_window_and_ephaptic_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _build_drive_with_phase(
    bank: Any,
    W_tc: np.ndarray,
    *,
    duration_ms: float,
    theta_deg: float,
    contrast: float,
    tf_hz: float,
    phase_rad: float,
) -> np.ndarray:
    frames = generate_grating_frames(
        bank,
        duration_ms=duration_ms,
        theta_deg=theta_deg,
        contrast=contrast,
        sf_cpd=0.04,
        tf_hz=tf_hz,
        phase_rad=phase_rad,
    )
    lgn_rates = generate_lgn_rates(bank, frames)
    return ((lgn_rates - bank.r_base_hz) @ W_tc).astype(np.float32)


def _dprime_and_acc(s0_tr: np.ndarray, s90_tr: np.ndarray, s0_te: np.ndarray, s90_te: np.ndarray) -> dict[str, float]:
    thr = 0.5 * (float(np.mean(s0_tr)) + float(np.mean(s90_tr)))
    mu0, mu90 = float(np.mean(s0_te)), float(np.mean(s90_te))
    n_c = int(s0_te.size)
    if n_c > 1:
        pooled_sd = float(math.sqrt(0.5 * (float(np.var(s0_te, ddof=1)) + float(np.var(s90_te, ddof=1)))))
    else:
        pooled_sd = 1e-12
    dp = float((mu0 - mu90) / max(pooled_sd, 1e-12))
    se_dp = float(math.sqrt(2.0 / n_c + (dp ** 2) / (4.0 * n_c)))
    acc = float(0.5 * (float(np.mean(s0_te > thr)) + float(np.mean(s90_te < thr))))
    return {"d_prime": dp, "se_d_prime": se_dp, "accuracy": acc, "mu0": mu0, "mu90": mu90}


def _eval_protocol_decoding(
    spec: dict[str, Any],
    lam_vec: np.ndarray,
    bank: Any,
    W_tc: np.ndarray,
    *,
    duration_ms: float,
    discard_ms: float,
    phase_mode: str,
    alpha_eph: float,
    n_per_class: int,
    q_replay_bank: list[np.ndarray] | None = None,
    record_q: bool = False,
) -> dict[str, Any]:
    dt_ms = 0.2
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_ms = int(round(duration_ms - discard_ms))
    eval_s = eval_ms * 1e-3
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    e_indices = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].stop, dtype=np.int32)
        for lay in em.LAYERS
    ])
    pref_deg = np.asarray(spec["neuron_theta_deg"], dtype=np.float64)[e_indices]
    w_ori = np.cos(2.0 * np.deg2rad(pref_deg))
    em_masks = _e_layer_masks(spec)
    I_ext0 = np.zeros(spec["n_total"], dtype=np.float32)
    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))

    t_1ms = np.arange(eval_ms, dtype=np.float64) * 1e-3
    exp_f1 = np.exp(-1j * 2.0 * math.pi * 2.0 * t_1ms)

    def _run_trial(tid: int, theta_deg: float, key_off: int, q_rep: np.ndarray | None) -> tuple[float, float, np.ndarray, float, float, float, np.ndarray | None]:
        if phase_mode == "phi0":
            ph = 0.0
        elif phase_mode == "phiPi":
            ph = math.pi
        elif phase_mode == "randPhi":
            ph = float(np.random.default_rng(120000 + tid + int(theta_deg) * 1000).uniform(0.0, 2.0 * math.pi))
        else:
            raise ValueError(phase_mode)
        st_arr = _build_drive_with_phase(
            bank, W_tc, duration_ms=duration_ms, theta_deg=theta_deg, contrast=0.15, tf_hz=2.0, phase_rad=ph
        )
        sim = _simulate_cached_p6(
            spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(key_off + tid),
            sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
            e_op=eph["e_op"], alpha_eph=float(alpha_eph if q_rep is None else 1.0),
            q_replay=q_rep, record_q=record_q, e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
        )
        sp_e = np.asarray(sim["spikes"][discard_steps:, e_indices], dtype=np.float64)
        rates_e = np.sum(sp_e, axis=0) / max(eval_s, 1e-12)
        dc_score = float(np.mean(rates_e * w_ori))
        # Bin to 1 ms for 2 Hz F1 amplitude readout
        sp_1ms = sp_e.reshape(eval_ms, 5, e_indices.size).sum(axis=1) * 1000.0
        f1_amp = 2.0 * np.abs(np.mean(sp_1ms * exp_f1[:, None], axis=0))
        f1_score = float(np.mean(f1_amp * w_ori))
        e_rate = float(np.mean(rates_e))
        if not np.isfinite(e_rate) or e_rate <= 0.0 or e_rate > 50.0:
            raise RuntimeError(f"STOP rule triggered: e_rate={e_rate}")
        e_rms = float(np.mean(sim["E_rms_mV_per_mm"]))
        dv_rms = float(np.mean(sim["dV_eph_rms_mV"]))
        qh = np.asarray(sim["q_hist"], dtype=np.float32) if record_q else None
        return dc_score, f1_score, rates_e, e_rate, e_rms, dv_rms, qh

    dc_0_tr, dc_90_tr, f1_0_tr, f1_90_tr = [], [], [], []
    dc_0_te, dc_90_te, f1_0_te, f1_90_te = [], [], [], []
    X_tr, y_tr, X_te, y_te = [], [], [], []
    rates_all, e_rms_all, dv_rms_all = [], [], []
    q_bank_out: list[np.ndarray] = []

    for i in range(n_per_class):
        q0 = None if q_replay_bank is None else q_replay_bank[2 * i]
        q90 = None if q_replay_bank is None else q_replay_bank[2 * i + 1]
        d0, f0, r0, er0, em0, dv0, qh0 = _run_trial(i, 0.0, 500000, q0)
        d9, f9, r9, er9, em9, dv9, qh9 = _run_trial(i, 90.0, 900000, q90)
        dc_0_tr.append(d0)
        dc_90_tr.append(d9)
        f1_0_tr.append(f0)
        f1_90_tr.append(f9)
        X_tr.extend([r0, r9])
        y_tr.extend([1.0, -1.0])
        if record_q and qh0 is not None and qh9 is not None:
            q_bank_out.extend([qh0, qh9])

    for i in range(n_per_class, 2 * n_per_class):
        idx_te = i - n_per_class
        q0 = None if q_replay_bank is None else q_replay_bank[2 * (n_per_class + idx_te)]
        q90 = None if q_replay_bank is None else q_replay_bank[2 * (n_per_class + idx_te) + 1]
        d0, f0, r0, er0, em0, dv0, qh0 = _run_trial(i, 0.0, 500000, q0)
        d9, f9, r9, er9, em9, dv9, qh9 = _run_trial(i, 90.0, 900000, q90)
        dc_0_te.append(d0)
        dc_90_te.append(d9)
        f1_0_te.append(f0)
        f1_90_te.append(f9)
        X_te.extend([r0, r9])
        y_te.extend([1.0, -1.0])
        rates_all.extend([er0, er9])
        e_rms_all.extend([em0, em9])
        dv_rms_all.extend([dv0, dv9])
        if record_q and qh0 is not None and qh9 is not None:
            q_bank_out.extend([qh0, qh9])

    # Ridge linear readout fitted strictly on train trials 0..n_per_class-1
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    mu_x = np.mean(Xtr, axis=0)
    sd_x = np.maximum(np.std(Xtr, axis=0), 1e-6)
    Ztr = (Xtr - mu_x) / sd_x
    Zte = (Xte - mu_x) / sd_x
    # Primal/dual ridge with lambda = 10.0 * n_features
    lam_reg = 10.0 * Ztr.shape[1]
    w_ridge = Ztr.T @ np.linalg.solve(Ztr @ Ztr.T + lam_reg * np.eye(Ztr.shape[0]), ytr)
    r_tr_proj = Ztr @ w_ridge
    r_te_proj = Zte @ w_ridge

    res = {
        "n_trials_per_class": n_per_class,
        "duration_ms": duration_ms,
        "discard_ms": discard_ms,
        "phase_mode": phase_mode,
        "alpha_eph": float(alpha_eph),
        "mean_E_rate_hz": float(np.mean(rates_all)),
        "E_rms_mV_per_mm": float(np.mean(e_rms_all)),
        "dV_eph_rms_mV": float(np.mean(dv_rms_all)),
        "dc_untrained": _dprime_and_acc(
            np.asarray(dc_0_tr), np.asarray(dc_90_tr), np.asarray(dc_0_te), np.asarray(dc_90_te)
        ),
        "f1_quadrature": _dprime_and_acc(
            np.asarray(f1_0_tr), np.asarray(f1_90_tr), np.asarray(f1_0_te), np.asarray(f1_90_te)
        ),
        "ridge_train_fit": _dprime_and_acc(
            r_tr_proj[0::2], r_tr_proj[1::2], r_te_proj[0::2], r_te_proj[1::2]
        ),
    }
    if record_q:
        res["_q_bank"] = q_bank_out
    return res


def _eval_8seed_spectral(
    spec: dict[str, Any],
    lam_vec: np.ndarray,
    bank: Any,
    *,
    alpha_eph: float,
    seeds: list[int],
    q_surr_seed_offset: int | None = None,
) -> dict[str, Any]:
    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(spec)
    I_ext0 = np.zeros(spec["n_total"], dtype=np.float32)
    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))

    per_seed = []
    for s in seeds:
        st_arr = _build_lgn_cortical_drive(
            bank, spec, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s
        )[0]
        q_rep = None
        if q_surr_seed_offset is not None:
            sim_ref = _simulate_cached_p6(
                spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
                edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(50000 + s),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=float(alpha_eph), q_replay=None, record_q=True,
                e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            q_rep = _phase_randomize_q_surrogate(np.asarray(sim_ref["q_hist"]), q_surr_seed_offset + s)
        sim = _simulate_cached_p6(
            spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(50000 + s),
            sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
            e_op=eph["e_op"], alpha_eph=float(alpha_eph), q_replay=q_rep, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
        )
        sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
        met = _herrera_sl_map_and_metrics(sp_eval, spec, dt_ms=dt_ms)
        bp = _layer_band_powers(sp_eval, spec, dt_ms=dt_ms)
        surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=70000 + s)
        per_seed.append({
            "seed": s,
            "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
            "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
            "rate_norm_M_over_D_gm": float(surr["rate_norm_M_over_D_gm"]),
            "band_specificity_crossover_poisson": float(surr["band_specificity_crossover_poisson"]),
        })
    return {
        "summary": {
            k: _mean_sem([r[k] for r in per_seed])
            for k in ("raw_D_over_S_ab", "rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "band_specificity_crossover_poisson")
        },
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 P0+P3: Window causality and graded ephaptic sweep")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (3 trials/class, 1 seed)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[Phase 8 P0+P3] JAX backend: {jax.default_backend()}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)

    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
    W_tc = _build_tuned_w_tc(bank, spec_h3)

    lam_dict = p6["arms"]["Ref_H3_Baseline_WDD1"]["calibrated_lam_pop_hz"]
    lam_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pn, sl in spec_h3["pop_slices"].items():
        lam_vec[sl] = float(lam_dict[pn]) * (0.2 / 1000.0)

    n_per_class = 3 if args.smoke else 30
    seeds = [0] if args.smoke else list(range(8))

    # P0: 5 window/phase protocols at alpha_eph = 0.0
    p0_cfgs = [
        ("W_P7_800ms_phi0", 800.0, 200.0, "phi0"),
        ("W_P7_800ms_phiPi", 800.0, 200.0, "phiPi"),
        ("W_Int_700ms_phi0", 700.0, 200.0, "phi0"),
        ("W_Int_1200ms_phi0", 1200.0, 200.0, "phi0"),
        ("W_Int_1200ms_randPhi", 1200.0, 200.0, "randPhi"),
    ]
    p0_results: dict[str, Any] = {}
    for name, dur, disc, pmode in p0_cfgs:
        r = _eval_protocol_decoding(
            spec_h3, lam_vec, bank, W_tc,
            duration_ms=dur, discard_ms=disc, phase_mode=pmode, alpha_eph=0.0, n_per_class=n_per_class,
        )
        p0_results[name] = r
        print(
            f"  [P0] {name}: dc_d'={r['dc_untrained']['d_prime']:+.3f} (acc={r['dc_untrained']['accuracy']:.3f}), "
            f"f1_d'={r['f1_quadrature']['d_prime']:+.3f}, ridge_d'={r['ridge_train_fit']['d_prime']:+.3f}",
            flush=True,
        )

    if args.smoke:
        print(f"[Phase 8 P0+P3] Smoke P0 PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    # Causal adjudication rule per spec
    dp_phi0 = p0_results["W_P7_800ms_phi0"]["dc_untrained"]["d_prime"]
    dp_phipi = p0_results["W_P7_800ms_phiPi"]["dc_untrained"]["d_prime"]
    dp_int700 = p0_results["W_Int_700ms_phi0"]["dc_untrained"]["d_prime"]
    dp_int1200 = p0_results["W_Int_1200ms_phi0"]["dc_untrained"]["d_prime"]
    p0_causal_confirmed = bool(dp_phi0 < -0.5 and dp_phipi > 0.5 and dp_int700 > -0.5 and dp_int1200 > -0.5)

    # P3: Graded ephaptic sweep under de-confounded W_Int_1200ms_randPhi
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 18.10]
    p3_decoding: dict[str, Any] = {}
    p3_spectral: dict[str, Any] = {}
    q_banks: dict[str, list[np.ndarray]] = {}
    for al in alphas:
        akey = f"alpha_{al:.2f}" if al != 18.10 else "alpha_18.10"
        rec_q = al in (1.0, 18.10)
        if al == 0.0:
            dec = dict(p0_results["W_Int_1200ms_randPhi"])
        else:
            dec = _eval_protocol_decoding(
                spec_h3, lam_vec, bank, W_tc,
                duration_ms=1200.0, discard_ms=200.0, phase_mode="randPhi",
                alpha_eph=al, n_per_class=n_per_class, record_q=rec_q,
            )
            if rec_q:
                q_banks[akey] = dec.pop("_q_bank")
        sp = _eval_8seed_spectral(spec_h3, lam_vec, bank, alpha_eph=al, seeds=seeds)
        p3_decoding[akey] = dec
        p3_spectral[akey] = sp
        print(
            f"  [P3] {akey}: dc_d'={dec['dc_untrained']['d_prime']:+.3f}, "
            f"f1_d'={dec['f1_quadrature']['d_prime']:+.3f}, ridge_d'={dec['ridge_train_fit']['d_prime']:+.3f}, "
            f"rate_norm_D/S={sp['summary']['rate_norm_D_over_S_ab']['mean']:.3f}, "
            f"crossover={sp['summary']['band_specificity_crossover_poisson']['mean']:.3f}",
            flush=True,
        )

    # Active phase-randomized surrogates at alpha=1.0 and 18.10
    for al, akey, skey in ((1.0, "alpha_1.00", "surrogate_alpha_1.00"), (18.10, "alpha_18.10", "surrogate_alpha_18.10")):
        q_rand = [
            _phase_randomize_q_surrogate(qh, 88000 + idx)
            for idx, qh in enumerate(q_banks[akey])
        ]
        dec_s = _eval_protocol_decoding(
            spec_h3, lam_vec, bank, W_tc,
            duration_ms=1200.0, discard_ms=200.0, phase_mode="randPhi",
            alpha_eph=al, n_per_class=n_per_class, q_replay_bank=q_rand,
        )
        sp_s = _eval_8seed_spectral(spec_h3, lam_vec, bank, alpha_eph=al, seeds=seeds, q_surr_seed_offset=91000)
        p3_decoding[skey] = dec_s
        p3_spectral[skey] = sp_s

    # Holm-adjusted spectral contrasts vs alpha_0.00
    base_sp = p3_spectral["alpha_0.00"]["per_seed"]
    arm_keys_cmp = [k for k in p3_spectral if k != "alpha_0.00"]
    spectral_contrasts: dict[str, Any] = {}
    for metric in ("rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "band_specificity_crossover_poisson"):
        raw_p_sf = []
        raw_p_w = []
        rows = {}
        for ak in arm_keys_cmp:
            deltas = [a[metric] - b[metric] for a, b in zip(p3_spectral[ak]["per_seed"], base_sp)]
            inf = _seed_inference(deltas)
            w_res = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
            inf["wilcoxon_stat"] = float(w_res.statistic)
            inf["wilcoxon_p"] = float(w_res.pvalue)
            raw_p_sf.append(float(inf["exact_sign_flip_p_two_sided"]))
            raw_p_w.append(float(inf["wilcoxon_p"]))
            rows[ak] = inf
        holm_sf = _holm_adjust(raw_p_sf)
        holm_w = _holm_adjust(raw_p_w)
        for idx, ak in enumerate(arm_keys_cmp):
            rows[ak]["holm_p_sf"] = holm_sf[idx]
            rows[ak]["holm_p_wilcoxon"] = holm_w[idx]
        spectral_contrasts[metric] = rows

    out = {
        "schema_version": "lansa_phase8_p0_p3_window_and_ephaptic_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "jax_backend": jax.default_backend(),
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "part_p0_window_causality": {
            "protocols": p0_results,
            "causal_rule_confirmed": p0_causal_confirmed,
        },
        "part_p3_graded_ephaptic_sweep": {
            "protocol": "W_Int_1200ms_randPhi (n=30 trials/class) + n=8 seeds [0..7] 0.8-contrast spectral",
            "decoding": p3_decoding,
            "spectral": p3_spectral,
            "spectral_contrasts_vs_alpha0_holm": spectral_contrasts,
        },
        "runtime_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Phase 8 P0+P3 in {out['runtime_s']:.2f}s (p0_causal={p0_causal_confirmed}) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
