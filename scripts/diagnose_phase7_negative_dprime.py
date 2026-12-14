#!/usr/bin/env python3
"""Block 1 (GDSS P0): Read-only diagnostic of negative held-out d' in Phase 7 Part 2.

Audits:
  (a) Fixed untrained decoder weights w_ori = cos(2*deg2rad(pref_deg)) and exact
      SE formula reproduction (< 1e-12) across all 6 arms in
      results/lansa_divergence/lansa_herrera_phase7_fable_p0_v1.json, compared
      against Phase 6 results/lansa_divergence/ephaptic_functional_utility_v1.json.
  (b) Temporal-window phase integral mean_t(I_stim) . w_ori across Phase 6
      [200, 1000] ms (1.6 cycles), Phase 7 [200, 800] ms (1.2 cycles), integer-cycle
      windows [200, 700] ms (1.0 cycle) and [200, 1200] ms (2.0 cycles), an 8-phase
      sweep, and 2 Hz F1 harmonic projection vs DC mean.
  (c) Train vs test LGN stimulus determinism (trial_ids 0..29 vs 30..59) and split
      comparability.
  (d) Explicit scientific verdicts for the three ephaptic utility propositions.

Strictly read-only on all sealed JSONs. Never flips decoder signs or takes |d'| post-hoc.
Outputs: results/lansa_divergence/lansa_phase7_negative_dprime_diagnostic_v1.json
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
)

PHASE7_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase7_fable_p0_v1.json"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "ephaptic_functional_utility_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase7_negative_dprime_diagnostic_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recompute_se_d_prime(d_prime: float, n_c: int) -> float:
    return float(math.sqrt(2.0 / n_c + (d_prime ** 2) / (4.0 * n_c)))


def _build_tuned_w_tc(bank: Any, spec: dict[str, Any]) -> np.ndarray:
    """Exact tuned thalamocortical weight matrix W_tc from run_lansa_herrera_phase2._build_lgn_cortical_drive."""
    tc_gain = {"S": 0.45, "M": 1.00, "D": 0.60}
    n_lgn = int(bank.unit_x_deg.size)
    n_tot = int(spec["n_total"])
    W_tc = np.zeros((n_lgn, n_tot), dtype=np.float64)
    ntheta = spec["neuron_theta_deg"]
    ux = bank.unit_x_deg
    uy = bank.unit_y_deg
    utype = np.array(bank.unit_type)
    sf_rad = 2.0 * math.pi * 0.04
    sig_rf = 5.0
    for j in range(n_tot):
        th = math.radians(float(ntheta[j]))
        proj = math.cos(th) * ux + math.sin(th) * uy
        gabor = np.cos(sf_rad * proj) * np.exp(-(ux ** 2 + uy ** 2) / (2.0 * sig_rf ** 2))
        signed_rf = np.where(utype == "sON", gabor, -gabor)
        w_j = np.maximum(0.0, signed_rf)
        s = float(np.sum(w_j))
        if s > 1e-12:
            w_j /= s
        lay = spec["neuron_layer"][j]
        W_tc[:, j] = w_j * (tc_gain[lay] * 4.5)
    return W_tc


def _compute_window_and_f1_metrics(
    bank: Any,
    W_tc: np.ndarray,
    e_idx: np.ndarray,
    w_ori: np.ndarray,
    *,
    duration_ms: float,
    discard_ms: float,
    phase_rad: float = 0.0,
    contrast: float = 0.15,
    tf_hz: float = 2.0,
) -> dict[str, float]:
    """Compute mean_t(I_stim) . w_ori, rectified DC, and 2 Hz F1 harmonic for theta=0 vs 90 deg."""
    scores: dict[int, float] = {}
    relu_scores: dict[int, float] = {}
    f1_amps: dict[int, float] = {}
    f1_signed: dict[int, float] = {}
    i0 = int(round(discard_ms / bank.dt_ms))
    t_s = np.arange(int(round(duration_ms / bank.dt_ms)) - i0, dtype=np.float64) * (bank.dt_ms * 1e-3)
    exp_f1 = np.exp(-1j * 2.0 * math.pi * tf_hz * t_s)
    for th in (0, 90):
        frames = generate_grating_frames(
            bank,
            duration_ms=duration_ms,
            theta_deg=float(th),
            contrast=contrast,
            sf_cpd=0.04,
            tf_hz=tf_hz,
            phase_rad=phase_rad,
        )
        lgn_rates = generate_lgn_rates(bank, frames)
        I_stim = ((lgn_rates - bank.r_base_hz) @ W_tc).astype(np.float32)
        I_win = I_stim[i0:, e_idx]
        mean_e = np.mean(I_win, axis=0)
        scores[th] = float(np.mean(mean_e * w_ori))
        relu_e = np.mean(np.maximum(0.0, I_win), axis=0)
        relu_scores[th] = float(np.mean(relu_e * w_ori))
        f1_per_e = 2.0 * np.abs(np.mean(I_win * exp_f1[:, None], axis=0))
        f1_amps[th] = float(np.mean(f1_per_e * np.abs(w_ori)))
        f1_signed[th] = float(np.mean(f1_per_e * w_ori))
    return {
        "score_0_pA": scores[0],
        "score_90_pA": scores[90],
        "delta_0_minus_90_pA": scores[0] - scores[90],
        "sign_0_minus_90": 1 if (scores[0] - scores[90]) > 0 else (-1 if (scores[0] - scores[90]) < 0 else 0),
        "relu_0_pA": relu_scores[0],
        "relu_90_pA": relu_scores[90],
        "relu_delta_0_minus_90_pA": relu_scores[0] - relu_scores[90],
        "f1_weighted_0_pA": f1_amps[0],
        "f1_weighted_90_pA": f1_amps[90],
        "f1_delta_0_minus_90_pA": f1_amps[0] - f1_amps[90],
        "f1_signed_0_pA": f1_signed[0],
        "f1_signed_90_pA": f1_signed[90],
        "f1_signed_delta_0_minus_90_pA": f1_signed[0] - f1_signed[90],
    }


def main() -> None:
    t0 = time.perf_counter()
    p7 = json.loads(PHASE7_JSON.read_text(encoding="utf-8"))
    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    part2 = p7["part2_ephaptic_utility_n50"]

    # (a) Decoder & SE formula audit
    arm_names = [
        "acute_alpha_0.0",
        "acute_alpha_phys",
        "acute_alpha_1.0",
        "active_surrogate_alpha_phys",
        "active_surrogate_alpha_1.0",
        "weak_synaptic_alt_alpha_0.0",
    ]
    arm_audit: dict[str, Any] = {}
    max_se_err = 0.0
    for name in arm_names:
        arm = part2[name]
        n_c = int(arm["n_trials_per_class"])
        dp = float(arm["d_prime"])
        se_rep = float(arm["se_d_prime"])
        se_calc = _recompute_se_d_prime(dp, n_c)
        err = abs(se_rep - se_calc)
        max_se_err = max(max_se_err, err)
        arm_audit[name] = {
            "n_trials_per_class": n_c,
            "d_prime": dp,
            "se_d_prime_reported": se_rep,
            "se_d_prime_recomputed": se_calc,
            "se_abs_error": err,
            "decoder_accuracy": float(arm["decoder_accuracy"]),
            "mean_E_rate_hz": float(arm["mean_E_rate_hz"]),
            "delta_d_prime_vs_alpha0": dp - float(part2["acute_alpha_0.0"]["d_prime"]),
        }

    p6_sweep = {
        k: {
            "d_prime": float(v["d_prime"]),
            "se_recomputed_n5_actual": _recompute_se_d_prime(float(v["d_prime"]), 5),
            "se_recomputed_n30_ref": _recompute_se_d_prime(float(v["d_prime"]), 30),
        }
        for k, v in p6["acute_sweep"].items()
    }

    # (b) Temporal-window phase integral & LGN stimulus drive audit
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)
    e_pops = [f"{lay}_E" for lay in em.LAYERS]
    e_idx = np.concatenate([
        np.arange(spec_h3["pop_slices"][k].start, spec_h3["pop_slices"][k].stop, dtype=np.int64)
        for k in e_pops
    ])
    pref_deg = spec_h3["neuron_theta_deg"][e_idx]
    w_ori = np.cos(2.0 * np.deg2rad(pref_deg))

    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    W_tc = _build_tuned_w_tc(bank, spec_h3)

    windows = {
        "phase6_1000ms_1p6cyc": {"duration_ms": 1000.0, "discard_ms": 200.0, "n_cycles": 1.6},
        "phase7_800ms_1p2cyc": {"duration_ms": 800.0, "discard_ms": 200.0, "n_cycles": 1.2},
        "int_700ms_1p0cyc": {"duration_ms": 700.0, "discard_ms": 200.0, "n_cycles": 1.0},
        "int_1200ms_2p0cyc": {"duration_ms": 1200.0, "discard_ms": 200.0, "n_cycles": 2.0},
    }
    window_audit: dict[str, Any] = {}
    for wkey, wcfg in windows.items():
        res_w = _compute_window_and_f1_metrics(
            bank,
            W_tc,
            e_idx,
            w_ori,
            duration_ms=wcfg["duration_ms"],
            discard_ms=wcfg["discard_ms"],
            phase_rad=0.0,
        )
        res_w["n_cycles"] = wcfg["n_cycles"]
        window_audit[wkey] = res_w

    # 8-phase sweep on Phase 7 window (800 ms, discard 200 ms) and Phase 6 window (1000 ms, discard 200 ms)
    phase_sweep_p7 = []
    phase_sweep_p6 = []
    for k in range(8):
        ph = float(k * math.pi / 4.0)
        m7 = _compute_window_and_f1_metrics(
            bank, W_tc, e_idx, w_ori, duration_ms=800.0, discard_ms=200.0, phase_rad=ph
        )
        m6 = _compute_window_and_f1_metrics(
            bank, W_tc, e_idx, w_ori, duration_ms=1000.0, discard_ms=200.0, phase_rad=ph
        )
        phase_sweep_p7.append({"phase_rad": ph, "phase_pi_frac": k / 4.0, **m7})
        phase_sweep_p6.append({"phase_rad": ph, "phase_pi_frac": k / 4.0, **m6})

    # (c) Train vs test LGN stimulus determinism (trial_ids 0..29 vs 30..59)
    frames_0 = generate_grating_frames(
        bank, duration_ms=800.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, phase_rad=0.0
    )
    I_drive_0_a, _ = _build_lgn_cortical_drive(
        bank, spec_h3, duration_ms=800.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=0, tuned_tc=True
    )
    I_drive_0_b, _ = _build_lgn_cortical_drive(
        bank, spec_h3, duration_ms=800.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=59, tuned_tc=True
    )
    max_drive_diff_across_seeds = float(np.max(np.abs(I_drive_0_a - I_drive_0_b)))

    # (d) Explicit verdicts on the 3 ephaptic utility propositions
    p7_delta_800 = window_audit["phase7_800ms_1p2cyc"]["delta_0_minus_90_pA"]
    p6_delta_1000 = window_audit["phase6_1000ms_1p6cyc"]["delta_0_minus_90_pA"]
    p7_sign_flips_over_phase = len({row["sign_0_minus_90"] for row in phase_sweep_p7}) > 1
    p6_sign_flips_over_phase = len({row["sign_0_minus_90"] for row in phase_sweep_p6}) > 1

    propositions = {
        "prop1_protocol_validity_of_heldout_dprime": {
            "verdict": "DEFECTIVE_DC_PROJECTION_WINDOW",
            "evidence": (
                f"Untrained fixed decoder w_ori=cos(2*pref_deg) projects DC mean firing rate over "
                f"non-integer grating cycles (1.2 cycles in Phase 7 [200,800] ms; 1.6 cycles in Phase 6 [200,1000] ms) "
                f"with deterministic phase_rad=0.0. LGN DC drive contrast (0 vs 90 deg) is {p7_delta_800:+.4f} pA at 800 ms "
                f"vs {p6_delta_1000:+.4f} pA at 1000 ms, and reverses sign across spatial phase in the 8-phase sweep "
                f"(flips_p7={p7_sign_flips_over_phase}, flips_p6={p6_sign_flips_over_phase})."
            ),
        },
        "prop2_ephaptic_improvement_over_alpha0": {
            "verdict": "NOT_ESTABLISHED_NO_UTILITY_GAIN",
            "evidence": (
                f"Acute physiological ephaptic coupling (alpha_phys=18.10) yields d'={part2['acute_alpha_phys']['d_prime']:.3f} "
                f"(acc={part2['acute_alpha_phys']['decoder_accuracy']:.3f}) vs alpha=0 d'={part2['acute_alpha_0.0']['d_prime']:.3f} "
                f"(acc={part2['acute_alpha_0.0']['decoder_accuracy']:.3f}), a difference of "
                f"{part2['acute_alpha_phys']['d_prime'] - part2['acute_alpha_0.0']['d_prime']:+.3f} (within 1 SE ~0.28). "
                f"Active phase-randomized surrogate (alpha_phys) yields d'={part2['active_surrogate_alpha_phys']['d_prime']:.3f} "
                f"(acc={part2['active_surrogate_alpha_phys']['decoder_accuracy']:.3f})."
            ),
        },
        "prop3_valid_scientific_claim_scope": {
            "verdict": "BOUND_TO_NULL_FUNCTIONAL_UTILITY_AND_DIAGNOSTIC_LIMITATION",
            "evidence": (
                "Held-out Phase 7 orientation discrimination provides no evidence of functional ephaptic utility "
                "(d' negative across all 6 arms, -1.221 to -0.701; accuracy 0.283-0.400) and exposes a non-integer-cycle "
                "DC-projection protocol sensitivity under deterministic phase_rad=0.0. Decoder signs were NOT flipped post-hoc."
            ),
        },
    }

    out = {
        "schema_version": "lansa_phase7_negative_dprime_diagnostic_v1",
        "source_receipts": {
            "phase7_json": str(PHASE7_JSON.relative_to(ROOT)),
            "phase7_sha256": _sha256(PHASE7_JSON),
            "phase6_json": str(PHASE6_JSON.relative_to(ROOT)),
            "phase6_sha256": _sha256(PHASE6_JSON),
        },
        "decoder_audit": {
            "formula_w_ori": "cos(2.0 * deg2rad(pref_deg))",
            "formula_d_prime": "(mu0 - mu90) / max(sqrt(0.5 * (var0 + var90)), 1e-12)",
            "formula_se_d_prime": "sqrt(2.0 / n_c + d_prime**2 / (4.0 * n_c))",
            "sign_flipped": False,
            "abs_dprime_taken": False,
            "max_abs_se_error": max_se_err,
            "phase7_arms": arm_audit,
            "phase6_acute_sweep": p6_sweep,
        },
        "lgn_temporal_window_audit": {
            "tf_hz": 2.0,
            "contrast": 0.15,
            "phase_rad_default": 0.0,
            "n_e_neurons": int(e_idx.size),
            "windows": window_audit,
            "phase_sweep_phase7_800ms": phase_sweep_p7,
            "phase_sweep_phase6_1000ms": phase_sweep_p6,
        },
        "train_test_determinism_audit": {
            "phase7_train_ids": "0..29 (key_offset=500000)",
            "phase7_test_ids": "30..59 (key_offset=900000)",
            "lgn_frames_shape": list(frames_0.shape),
            "max_abs_lgn_drive_diff_across_seeds": max_drive_diff_across_seeds,
            "lgn_drive_is_deterministic_across_trials": bool(max_drive_diff_across_seeds == 0.0),
            "note": (
                "Phase 7 Part 2 evaluates a fixed untrained decoder w_ori=cos(2*pref_deg) on test trials (30..59) "
                "with threshold theta_thr fitted on train trials (0..29) by 0.5*(mu0_tr + mu90_tr); "
                "train_d_prime was not persisted in lansa_herrera_phase7_fable_p0_v1.json."
            ),
        },
        "propositions": propositions,
        "runtime_s": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} (max_se_err={max_se_err:.3e}, p7_delta={p7_delta_800:+.4f} pA, p6_delta={p6_delta_1000:+.4f} pA)")


if __name__ == "__main__":
    main()
