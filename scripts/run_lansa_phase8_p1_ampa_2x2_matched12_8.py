#!/usr/bin/env python3
"""Phase 8 (P1): Complete 2x2 AMPA Kinetics x Conductance Factorial under Matched 12/8 ms Inhibition.

Pre-sealed specification: docs/laminar_motif/SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md
Outputs: results/lansa_divergence/lansa_phase8_p1_ampa_2x2_matched12_8_v1.json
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
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase4 import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _build_physiological_cable_operator,
    _score_power_map_full,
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

SPEC_PATH = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
PHASE7B_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase7b_matched_kinetics_ampa_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase8_p1_ampa_2x2_matched12_8_v1.json"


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
    parser = argparse.ArgumentParser(description="Phase 8 P1: 2x2 AMPA Kinetics x Conductance Factorial (12/8 ms)")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[Phase 8 P1] JAX backend: {jax.default_backend()}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)

    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    p7b = json.loads(PHASE7B_JSON.read_text(encoding="utf-8"))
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

    # LFP operators P0 and P2 (matching Phase 6)
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    assert float(pop_v1["max_kirchhoff_err"]) < 1e-12
    unit_w = {"S": 1.0, "M": 1.0, "D": 1.0}
    K_p2, kcl_p2 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 0.60},
        d_means={"S": 2.0, "M": 1.5, "D": 3.0},
        soma_ums={"S": 16.0, "M": 14.0, "D": 20.0},
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
        layer_weights=unit_w,
    )
    assert kcl_p2 < 1e-12
    operators = {"P0": pop_v1["K_pop"], "P2": K_p2}

    w6_over_w2 = float(p6["area_preserving_weight_ratio_w6_over_w2"])
    r_a = float(p6["conductance_integral_ratio_R_A"])

    arm_specs = [
        ("A00_Matched12_8", 2.0, 1.0),
        ("A01_Matched12_8", 6.0, w6_over_w2),
        ("A10_Matched12_8", 2.0, r_a),
        ("A11_Matched12_8", 6.0, 1.0),
    ]

    stims_c8 = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0]
        for s in seeds
    ]

    arms_out: dict[str, Any] = {}
    for arm_name, tau_ampa, w_scale in arm_specs:
        sp = copy.deepcopy(spec_h3)
        sp["edge_weight_nS"] = sp["edge_weight_nS"].copy()
        sp["edge_weight_nS"][w_dd_mask] *= 1.8
        sp["edge_weight_nS"][sp["edge_receptor"] == 0] *= float(w_scale)
        sp["receptor_tau_ms"] = (float(tau_ampa), 5.0, 12.0, 8.0, 2.0)

        cal_info = _calibrate_spontaneous_rates_p6(sp, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
        lv = _lam_vec(sp, cal_info["lam_pop_hz"], dt_ms)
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
                raise RuntimeError(f"STOP rule triggered for {arm_name} seed={s}: e_rate={e_rate_hz}")

            met = _herrera_sl_map_and_metrics(sp_eval, sp, dt_ms=dt_ms)
            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(
                bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"],
                n_surr=20, jitter_ms=25.0, seed=70000 + s,
            )
            lfp_scores = {}
            for op_name, K_op in operators.items():
                lfp = ec.evaluate_endogenous_lfp_forward(
                    sim["I_tot_1ms"], K_op, CHANNEL_ORDER, 50, FREQS, discard_ms=int(discard_ms), m_eff_extrap=500
                )
                sc = _score_power_map_full(lfp["P_endog"])
                lfp_scores[f"{op_name}_r_ab"] = float(sc["r_ab"])
                lfp_scores[f"{op_name}_r_gm40"] = float(sc["r_gm40"])

            row = {
                "seed": s,
                "mean_E_rate_hz": e_rate_hz,
                "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
                "raw_M_over_D_gm": float(met["M_over_D_gm50_80_herrera"]),
                "raw_S_over_D_gm": float(met["S_over_D_gm50_80_herrera"]),
                **surr,
                **lfp_scores,
            }
            per_seed.append(row)

        summary_keys = [
            "mean_E_rate_hz", "raw_D_over_S_ab", "raw_M_over_D_gm", "raw_S_over_D_gm",
            "rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "rate_norm_S_over_D_gm",
            "jitter_norm_D_over_S_ab", "jitter_norm_M_over_D_gm", "band_specificity_crossover_poisson",
            "P0_r_ab", "P0_r_gm40", "P2_r_ab", "P2_r_gm40",
        ]
        summary = {k: _mean_sem([float(r[k]) for r in per_seed]) for k in summary_keys}
        summary["excess_ab_vs_poisson_S"] = _mean_sem([r["excess_ab_vs_poisson"][0] for r in per_seed])
        summary["excess_ab_vs_poisson_M"] = _mean_sem([r["excess_ab_vs_poisson"][1] for r in per_seed])
        summary["excess_ab_vs_poisson_D"] = _mean_sem([r["excess_ab_vs_poisson"][2] for r in per_seed])
        summary["excess_gm_vs_poisson_M"] = _mean_sem([r["excess_gm_vs_poisson"][1] for r in per_seed])

        arms_out[arm_name] = {
            "tau_ampa_ms": float(tau_ampa),
            "exc_weight_scale": float(w_scale),
            "receptor_tau_ms": list(sp["receptor_tau_ms"]),
            "calibrated_lam_pop_hz": {k: float(v) for k, v in cal_info["lam_pop_hz"].items()},
            "summary": summary,
            "per_seed": per_seed,
        }
        print(
            f"  [P1] {arm_name}: E={summary['mean_E_rate_hz']['mean']:.2f}Hz, "
            f"rn_D/S={summary['rate_norm_D_over_S_ab']['mean']:.3f}, "
            f"jn_D/S={summary['jitter_norm_D_over_S_ab']['mean']:.3f}, "
            f"xover={summary['band_specificity_crossover_poisson']['mean']:.3f}, "
            f"P0_ab={summary['P0_r_ab']['mean']:+.3f}, P2_gm={summary['P2_r_gm40']['mean']:+.3f}",
            flush=True,
        )

    if args.smoke:
        print(f"[Phase 8 P1] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    # Parity check against sealed Phase 7B JSON
    parity_max_diff = 0.0
    for arm_name in ("A01_Matched12_8", "A10_Matched12_8"):
        s_new = arms_out[arm_name]["summary"]
        s_old = p7b["arms"][arm_name]["summary"]
        for k in ("raw_D_over_S_ab", "rate_norm_D_over_S_ab", "jitter_norm_D_over_S_ab", "band_specificity_crossover_poisson"):
            parity_max_diff = max(parity_max_diff, abs(float(s_new[k]["mean"]) - float(s_old[k]["mean"])))

    # Orthogonal 2x2 contrasts + Holm correction within prespecified families
    spiking_family = [
        "band_specificity_crossover_poisson",
        "rate_norm_D_over_S_ab",
        "jitter_norm_D_over_S_ab",
        "rate_norm_M_over_D_gm",
        "raw_D_over_S_ab",
    ]
    lfp_family = ["P0_r_ab", "P2_r_ab", "P2_r_gm40"]

    def _compute_family_contrasts(metrics: list[str]) -> dict[str, Any]:
        out_c: dict[str, Any] = {"Conductance_Main": {}, "Kinetics_Main": {}, "Interaction": {}}
        for m in metrics:
            a00 = [r[m] for r in arms_out["A00_Matched12_8"]["per_seed"]]
            a01 = [r[m] for r in arms_out["A01_Matched12_8"]["per_seed"]]
            a10 = [r[m] for r in arms_out["A10_Matched12_8"]["per_seed"]]
            a11 = [r[m] for r in arms_out["A11_Matched12_8"]["per_seed"]]
            out_c["Conductance_Main"][m] = _contrast_with_wilcoxon([0.5 * (c - a) + 0.5 * (d - b) for a, b, c, d in zip(a00, a01, a10, a11)])
            out_c["Kinetics_Main"][m] = _contrast_with_wilcoxon([0.5 * (b - a) + 0.5 * (d - c) for a, b, c, d in zip(a00, a01, a10, a11)])
            out_c["Interaction"][m] = _contrast_with_wilcoxon([(d - c) - (b - a) for a, b, c, d in zip(a00, a01, a10, a11)])
        for cname in out_c:
            h_sf = _holm_adjust([out_c[cname][m]["exact_sign_flip_p_two_sided"] for m in metrics])
            h_w = _holm_adjust([out_c[cname][m]["wilcoxon_p"] for m in metrics])
            for idx, m in enumerate(metrics):
                out_c[cname][m]["holm_p_sf"] = h_sf[idx]
                out_c[cname][m]["holm_p_wilcoxon"] = h_w[idx]
        return out_c

    out = {
        "schema_version": "lansa_phase8_p1_ampa_2x2_matched12_8_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "jax_backend": jax.default_backend(),
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "seeds_8": seeds,
        "phase7b_parity_max_abs_diff": parity_max_diff,
        "arms": arms_out,
        "orthogonal_contrasts_spiking_holm": _compute_family_contrasts(spiking_family),
        "orthogonal_contrasts_lfp_holm": _compute_family_contrasts(lfp_family),
        "runtime_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Phase 8 P1 in {out['runtime_s']:.2f}s (parity_diff={parity_max_diff:.3e}) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
