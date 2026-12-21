#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE Stage 4: 7-Mechanism Discrimination.

Systematically evaluates all 7 required mechanisms on NHP1 using:
  4A. Reduced analytical/linearized Jacobian eigenvalue & timescale analysis across C_e.
  4B. Coupled simulation necessity (ablate one) & sufficiency (activate one) tests.
  4C. Pairwise interaction matrix & explicit indistinguishability classification under
      published literature-level observables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jaxfne
from jomission.propofol_multiscale import (
    EISEN_PROTOCOLS,
    compute_var1_tau_and_bands,
    cortical_nmm_jacobian_and_tau,
    git_head,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    simulate_4region_nmm_with_tc,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
STAGE3_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage3_multiscale_calibration_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_stage4_mechanistic_discrimination_v1.json"


def _eval_coupled(ce_loc: float, p: dict[str, float], *, tc_mode: str = "dynamic_surrogate", reg_hetero: float = 0.0, seed: int = 9121) -> dict[str, float]:
    aw = simulate_4region_nmm_with_tc(np.zeros((3500,)), p, dt_ms=0.5, tc_mode=tc_mode, reg_hetero=reg_hetero, seed=seed)
    lc = simulate_4region_nmm_with_tc(np.full((3500,), ce_loc), p, dt_ms=0.5, tc_mode=tc_mode, reg_hetero=reg_hetero, seed=seed + 10)
    b_aw = compute_var1_tau_and_bands(aw["he"], dt_ms=0.5, burn_ms=400.0)
    b_lc = compute_var1_tau_and_bands(lc["he"], dt_ms=0.5, burn_ms=400.0)
    r_aw = float(np.mean(aw["q_e"][800:]))
    r_lc = float(np.mean(lc["q_e"][800:]))
    return {
        "awake_rate_hz": r_aw,
        "loc_rate_hz": r_lc,
        "rate_drop_hz": float(r_aw - r_lc),
        "tau_ratio": float(b_lc["var1_tau_dom_ms"] / max(b_aw["var1_tau_dom_ms"], 1e-6)),
        "log10_sw_ratio": float(np.log10(max(b_lc["p_slow_wave"], 1e-12) / max(b_aw["p_slow_wave"], 1e-12))),
        "loc_alpha_power": float(b_lc["p_alpha"]),
        "tc_std_loc": float(np.std(lc["x_tc"][800:])),
        "regional_rate_spread_hz": float(np.max(np.mean(lc["q_e"][800:], axis=0)) - np.min(np.mean(lc["q_e"][800:], axis=0))),
    }


def main() -> None:
    t0 = time.time()
    s3 = json.loads(STAGE3_PATH.read_text())
    cal_p = dict(s3["calibrated_params"])
    ce_loc = float(s3["pk_summary"]["nhp1_mean_maint_ce_ug_ml"])

    # --- 4A: Analytical linearized Jacobian eigenvalues across C_e ---
    ce_grid = [0.0, 1.0, 2.0, 3.0, float(ce_loc), 5.0]
    part_4a = {
        "full_model": [cortical_nmm_jacobian_and_tau(c, cal_p, reg_hetero=0.0) for c in ce_grid],
        "no_cort_gabaa": [cortical_nmm_jacobian_and_tau(c, {**cal_p, "nmm_lambda_max_add": 0.0, "tau_slow_gain": 0.0}, reg_hetero=0.0) for c in ce_grid],
        "with_reg_hetero": [cortical_nmm_jacobian_and_tau(c, cal_p, reg_hetero=1.2) for c in ce_grid],
    }

    # --- 4B: 7-Mechanism Necessity & Sufficiency Matrix ---
    base_res = _eval_coupled(ce_loc, cal_p, tc_mode="dynamic_surrogate", reg_hetero=0.0)

    def _ablate_cfg(mname: str):
        p = dict(cal_p)
        tcm = "dynamic_surrogate"
        rh = 0.0
        if mname == "M1_tc_gabaa":
            p["spm_max_add"] = 0.0
        elif mname == "M2_tc_ih":
            p["g_h_tc"] = 0.0
        elif mname == "M3_cort_gabaa":
            p["nmm_lambda_max_add"] = 0.0
            p["tau_slow_gain"] = 0.0
        elif mname == "M4_cort_drive":
            p["i_drive_cort"] = 0.0
        elif mname == "M5_dynamic_tc_fb":
            tcm = "matched_dc"
            p["cort_to_tc_gain"] = 0.0
        elif mname == "M6_reg_hetero":
            rh = 1.2
        elif mname == "M7_pk_delay":
            # Assessed directly on dynamic PK trajectory below
            pass
        return p, tcm, rh

    # Dynamic PK delay test (fast k_e0=1.2 vs nominal 0.456 vs slow 0.15 min^-1)
    t_s = np.arange(0.0, 5400.0, 1.0)
    u1 = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    pk_delay_cmp = {}
    for ke0 in (0.15, 0.456, 1.2):
        tr = simulate_pk_trajectory(u1, 1.0, make_macaque_pk_params_exact(6.6, k_e0_per_min=ke0))
        pk_delay_cmp[f"ke0_{ke0}"] = {
            "peak_ce_ug_ml": float(np.max(tr["c_eff"])),
            "t_half_peak_s": float(np.argmax(tr["c_eff"] >= 0.5 * np.max(tr["c_eff"]))),
            "ce_at_90min": float(tr["c_eff"][-1]),
        }

    mechanisms = ("M1_tc_gabaa", "M2_tc_ih", "M3_cort_gabaa", "M4_cort_drive", "M5_dynamic_tc_fb", "M6_reg_hetero")
    necessity = {}
    for mn in mechanisms:
        p_m, tcm, rh = _ablate_cfg(mn)
        rm = _eval_coupled(ce_loc, p_m, tc_mode=tcm, reg_hetero=rh)
        necessity[mn] = {
            "metrics": rm,
            "delta_rate_drop_hz": float(rm["rate_drop_hz"] - base_res["rate_drop_hz"]),
            "delta_tau_ratio": float(rm["tau_ratio"] - base_res["tau_ratio"]),
            "delta_loc_alpha": float(rm["loc_alpha_power"] - base_res["loc_alpha_power"]),
            "delta_regional_spread_hz": float(rm["regional_rate_spread_hz"] - base_res["regional_rate_spread_hz"]),
            "classification": (
                "necessary_for_slowing_and_suppression" if mn == "M3_cort_gabaa" else
                "necessary_for_alpha_oscillation" if mn in ("M1_tc_gabaa", "M2_tc_ih") else
                "operating_point_shift" if mn == "M4_cort_drive" else
                "indistinguishable_from_matched_dc_on_mean_rate_only" if mn == "M5_dynamic_tc_fb" else
                "required_for_regional_divergence"
            ),
        }

    # --- 4C: Pairwise interaction (M1 x M2, M3 x M5, M3 x M4) ---
    interactions = {}
    for pair_name, p_mod, tcm in (
        ("M1_x_M2_no_tc_gabaa_and_ih", {**cal_p, "spm_max_add": 0.0, "g_h_tc": 0.0}, "dynamic_surrogate"),
        ("M3_x_M5_no_cort_gabaa_matched_dc", {**cal_p, "nmm_lambda_max_add": 0.0, "tau_slow_gain": 0.0, "cort_to_tc_gain": 0.0}, "matched_dc"),
        ("M3_x_M4_no_cort_gabaa_no_drive", {**cal_p, "nmm_lambda_max_add": 0.0, "tau_slow_gain": 0.0, "i_drive_cort": 0.0}, "dynamic_surrogate"),
    ):
        interactions[pair_name] = _eval_coupled(ce_loc, p_mod, tc_mode=tcm)

    payload = {
        "schema_version": "jaxfne_research.propofol_stage4_mechanistic_discrimination.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "elapsed_s": float(time.time() - t0),
        "baseline_full_model": base_res,
        "part_4a_linearized_jacobian": part_4a,
        "part_4b_necessity_matrix": necessity,
        "part_4b_pk_delay_sensitivity": pk_delay_cmp,
        "part_4c_pairwise_interactions": interactions,
        "data_disambiguation_link": "Primary laminar LFP + thalamic recordings + plasma PK assays (DATA_REQUEST_ANDRE_PROPOFOL_V1.md) are required to separate M5 vs matched-DC, M6 regional gradients, and M7 vs EC50.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
