#!/usr/bin/env python3
"""Block 3 (PREE P2): Matched-Kinetics (12/8 ms) AMPA Surrogate Control.

Pre-sealed specification: docs/laminar_motif/SPEC_PHASE7B_MATCHED_KINETICS_AMPA_2026-12-14.md
Executes A01_Matched12_8 (tau_AMPA=6.0 ms, w_exc *= w6/w2) vs
A10_Matched12_8 (tau_AMPA=2.0 ms, w_exc *= R_A) under matched inhibitory kinetics
(tau_PV=5.0 ms, tau_SST=12.0 ms, tau_VIP=8.0 ms, tau_ext=2.0 ms) and w_dd_scale=1.8,
with independent spontaneous rate calibration and 20 Poisson + 20 25 ms jitter
surrogates per seed across n=8 development seeds [0..7].

Outputs:
  results/lansa_divergence/lansa_phase7b_matched_kinetics_ampa_v1.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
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

import jaxfne  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _calibrate_spontaneous_rates_p6,
    _simulate_cached_p6,
    _with_5th_ext_slot,
)
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
    _seed_inference,
)

SPEC_PATH = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE7B_MATCHED_KINETICS_AMPA_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
PHASE7_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase7_fable_p0_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase7b_matched_kinetics_ampa_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lam_vec(sp: dict[str, Any], ld: dict[str, float], dt_ms: float) -> np.ndarray:
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ld[pn]) * (dt_ms / 1000.0)
    return lv


def _mean_e_rate_hz(sp_eval: np.ndarray, spec: dict[str, Any], eval_s: float) -> float:
    e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].stop, dtype=np.int64)
        for lay in em.LAYERS
    ])
    return float(np.mean(np.sum(sp_eval[:, e_idx], axis=0)) / max(eval_s, 1e-12))


def _contrast_with_wilcoxon(deltas: list[float]) -> dict[str, Any]:
    res = _seed_inference(deltas)
    w_res = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
    res["wilcoxon_stat"] = float(w_res.statistic)
    res["wilcoxon_p"] = float(w_res.pvalue)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7B matched-kinetics (12/8 ms) AMPA surrogate control")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke check (seed 0) without overwriting OUT_JSON")
    parser.add_argument("--add-wilcoxon-only", action="store_true", help="Add Wilcoxon signed-rank stats to existing OUT_JSON contrasts without re-simulating")
    args = parser.parse_args()

    if args.add_wilcoxon_only:
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for k, c in existing["contrasts_8seed"].items():
            w_res = stats.wilcoxon(c["per_seed_deltas"], zero_method="wilcox", alternative="two-sided")
            c["wilcoxon_stat"] = float(w_res.statistic)
            c["wilcoxon_p"] = float(w_res.pvalue)
        OUT_JSON.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"Updated Wilcoxon stats in {OUT_JSON}")
        return

    t0 = time.perf_counter()
    backend = jax.default_backend()
    print(f"[Phase 7B] JAX backend: {backend}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)

    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    p7 = json.loads(PHASE7_JSON.read_text(encoding="utf-8"))
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    eval_s = (duration_ms - discard_ms) * 1e-3
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds = [0] if args.smoke else list(range(8))

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)

    w_dd_mask = (
        (np.asarray([spec_h3["neuron_layer"][i] for i in spec_h3["edge_pre"]]) == "D")
        & (np.asarray([spec_h3["neuron_layer"][i] for i in spec_h3["edge_post"]]) == "D")
        & (spec_h3["edge_receptor"] == 0)
    )

    spec_a01 = copy.deepcopy(spec_h3)
    spec_a01["edge_weight_nS"] = spec_a01["edge_weight_nS"].copy()
    spec_a01["edge_weight_nS"][w_dd_mask] *= 1.8
    spec_a01["edge_weight_nS"][spec_a01["edge_receptor"] == 0] *= float(p6["area_preserving_weight_ratio_w6_over_w2"])
    spec_a01["receptor_tau_ms"] = (6.0, 5.0, 12.0, 8.0, 2.0)

    spec_a10 = copy.deepcopy(spec_h3)
    spec_a10["edge_weight_nS"] = spec_a10["edge_weight_nS"].copy()
    spec_a10["edge_weight_nS"][w_dd_mask] *= 1.8
    spec_a10["edge_weight_nS"][spec_a10["edge_receptor"] == 0] *= float(p6["conductance_integral_ratio_R_A"])
    spec_a10["receptor_tau_ms"] = (2.0, 5.0, 12.0, 8.0, 2.0)

    print("[Phase 7B] Calibrating spontaneous rates for A01_Matched12_8 and A10_Matched12_8...", flush=True)
    cal_a01 = _calibrate_spontaneous_rates_p6(spec_a01, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    cal_a10 = _calibrate_spontaneous_rates_p6(spec_a10, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)

    arm_defs = [
        ("A01_Matched12_8", spec_a01, _lam_vec(spec_a01, cal_a01["lam_pop_hz"], dt_ms), cal_a01),
        ("A10_Matched12_8", spec_a10, _lam_vec(spec_a10, cal_a10["lam_pop_hz"], dt_ms), cal_a10),
    ]

    stims_c8 = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0]
        for s in seeds
    ]

    arm_results: dict[str, Any] = {}
    for arm_name, sp, lv, cal_info in arm_defs:
        delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
            for lay in em.LAYERS
        ])
        em_masks = _e_layer_masks(sp)
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
        eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)

        per_seed = []
        for idx, s in enumerate(seeds):
            sim = _simulate_cached_p6(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(50000 + s),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
                e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx],
            )
            sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            e_rate_hz = _mean_e_rate_hz(sp_eval, sp, eval_s)
            if not np.isfinite(e_rate_hz) or e_rate_hz <= 0.0 or e_rate_hz > 50.0:
                raise RuntimeError(f"STOP rule triggered for {arm_name} seed={s}: mean_E_rate_hz={e_rate_hz}")

            met = _herrera_sl_map_and_metrics(sp_eval, sp, dt_ms=dt_ms)
            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(
                bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"],
                n_surr=20, jitter_ms=25.0, seed=70000 + s,
            )
            row = {
                "seed": s,
                "mean_E_rate_hz": e_rate_hz,
                "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
                "raw_M_over_D_gm": float(met["M_over_D_gm50_80_herrera"]),
                "raw_S_over_D_gm": float(met["S_over_D_gm50_80_herrera"]),
                **surr,
            }
            for k, v in row.items():
                if isinstance(v, (int, float)) and not np.isfinite(v):
                    raise RuntimeError(f"Non-finite {k}={v} for {arm_name} seed={s}")
            per_seed.append(row)

        summary = {
            "mean_E_rate_hz": _mean_sem([r["mean_E_rate_hz"] for r in per_seed]),
            "raw_D_over_S_ab": _mean_sem([r["raw_D_over_S_ab"] for r in per_seed]),
            "raw_M_over_D_gm": _mean_sem([r["raw_M_over_D_gm"] for r in per_seed]),
            "raw_S_over_D_gm": _mean_sem([r["raw_S_over_D_gm"] for r in per_seed]),
            "rate_norm_D_over_S_ab": _mean_sem([r["rate_norm_D_over_S_ab"] for r in per_seed]),
            "rate_norm_M_over_D_gm": _mean_sem([r["rate_norm_M_over_D_gm"] for r in per_seed]),
            "rate_norm_S_over_D_gm": _mean_sem([r["rate_norm_S_over_D_gm"] for r in per_seed]),
            "jitter_norm_D_over_S_ab": _mean_sem([r["jitter_norm_D_over_S_ab"] for r in per_seed]),
            "jitter_norm_M_over_D_gm": _mean_sem([r["jitter_norm_M_over_D_gm"] for r in per_seed]),
            "band_specificity_crossover_poisson": _mean_sem([r["band_specificity_crossover_poisson"] for r in per_seed]),
            "excess_ab_vs_poisson_S": _mean_sem([r["excess_ab_vs_poisson"][0] for r in per_seed]),
            "excess_ab_vs_poisson_M": _mean_sem([r["excess_ab_vs_poisson"][1] for r in per_seed]),
            "excess_ab_vs_poisson_D": _mean_sem([r["excess_ab_vs_poisson"][2] for r in per_seed]),
            "excess_gm_vs_poisson_S": _mean_sem([r["excess_gm_vs_poisson"][0] for r in per_seed]),
            "excess_gm_vs_poisson_M": _mean_sem([r["excess_gm_vs_poisson"][1] for r in per_seed]),
            "excess_gm_vs_poisson_D": _mean_sem([r["excess_gm_vs_poisson"][2] for r in per_seed]),
        }
        arm_results[arm_name] = {
            "receptor_tau_ms": list(sp["receptor_tau_ms"]),
            "calibrated_lam_pop_hz": {k: float(v) for k, v in cal_info["lam_pop_hz"].items()},
            "summary": summary,
            "per_seed": per_seed,
        }
        print(
            f"  {arm_name}: E_rate={summary['mean_E_rate_hz']['mean']:.2f} Hz, "
            f"raw D/S={summary['raw_D_over_S_ab']['mean']:.3f}, "
            f"rate_norm D/S={summary['rate_norm_D_over_S_ab']['mean']:.3f}, "
            f"rate_norm M/D_gm={summary['rate_norm_M_over_D_gm']['mean']:.3f}, "
            f"crossover={summary['band_specificity_crossover_poisson']['mean']:.3f}",
            flush=True,
        )

    if args.smoke:
        print(f"SMOKE PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    a01_ps = arm_results["A01_Matched12_8"]["per_seed"]
    a10_ps = arm_results["A10_Matched12_8"]["per_seed"]
    contrasts = {
        "A01_minus_A10_raw_DS_ab": _contrast_with_wilcoxon([a["raw_D_over_S_ab"] - b["raw_D_over_S_ab"] for a, b in zip(a01_ps, a10_ps)]),
        "A01_minus_A10_rate_norm_DS_ab": _contrast_with_wilcoxon([a["rate_norm_D_over_S_ab"] - b["rate_norm_D_over_S_ab"] for a, b in zip(a01_ps, a10_ps)]),
        "A01_minus_A10_rate_norm_MD_gm": _contrast_with_wilcoxon([a["rate_norm_M_over_D_gm"] - b["rate_norm_M_over_D_gm"] for a, b in zip(a01_ps, a10_ps)]),
        "A01_minus_A10_jitter_norm_DS_ab": _contrast_with_wilcoxon([a["jitter_norm_D_over_S_ab"] - b["jitter_norm_D_over_S_ab"] for a, b in zip(a01_ps, a10_ps)]),
        "A01_minus_A10_crossover_poisson": _contrast_with_wilcoxon([a["band_specificity_crossover_poisson"] - b["band_specificity_crossover_poisson"] for a, b in zip(a01_ps, a10_ps)]),
    }

    p7_p1 = p7["part1_surrogates_8seed"]["arms"]
    out = {
        "schema_version": "lansa_phase7b_matched_kinetics_ampa_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "source_receipts": {
            "phase6_json": str(PHASE6_JSON.relative_to(ROOT)),
            "phase6_sha256": _sha256(PHASE6_JSON),
            "phase7_json": str(PHASE7_JSON.relative_to(ROOT)),
            "phase7_sha256": _sha256(PHASE7_JSON),
        },
        "jax_backend": backend,
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "seeds_8": seeds,
        "n_surrogates_per_seed": 20,
        "jitter_ms": 25.0,
        "w_dd_scale": 1.8,
        "inhibitory_tau_ms_matched": {"PV": 5.0, "SST": 12.0, "VIP": 8.0, "ext": 2.0},
        "arms": arm_results,
        "contrasts_8seed": contrasts,
        "phase7_15_10_reference": {
            "A01_KineticsOnly_tau6_w0p3445": p7_p1["A01_KineticsOnly_tau6_w0p3445"]["summary"],
            "A10_ConductanceOnly_tau2_w2p903": p7_p1["A10_ConductanceOnly_tau2_w2p903"]["summary"],
        },
        "runtime_s": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Phase 7B in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
