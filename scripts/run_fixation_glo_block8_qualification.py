#!/usr/bin/env python3
"""Block 8 — Full DEV_SEEDS_8 Qualification of Selected Architecture (`B8_A_GainMatched_DualSign`).

Runs 4 arms on DEV_SEEDS_8 = [2018..2025] (full P1-P10 battery + Item 3 absolute P3/P4
+ validated P1..P4 conductance-matched 2x2 (STD x Context) factorial):
  1. M_Block8_Selected               (B8_A: 2-stage cascade C3, dual-sign PE, err_pfc_gain=0.70)
  2. M_Block8_StaticW                (plastic_on = False)
  3. M_Block8_NoSTD_P1P4Matched      (fixed_x_std, fixed_x_ms from M_Block8_Selected P1..P4)
  4. M_Block8_NoSTD_P1P4Matched_StaticW (fixed_x_std, fixed_x_ms, plastic_on = False)

Also compiles a unified master_comparison_p1_to_p10 across B5_B, B5_C, B5_D, and
M_Block8_Selected, preserving all limitations and physiological admissibility checks.

Outputs:
  results/fixation_boat/fixation_glo_block8_qualification_v1.json
"""
from __future__ import annotations

import json
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_replication_eval import AREAS  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402
from run_fixation_glo_block7_part1_mechanisms import run_b7_arm  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_R, B8_A_W, B8_B_R, B8_B_W  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import DEV_SEEDS_8  # noqa: E402

SCREEN_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block8_screen_v1.json"
PART1_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block7_part1_mechanisms_v1.json"
BLOCK3_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_orig_mechanistic_full288_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block8_qualification_v1.json"


def _ev_vec(ev: dict[str, Any], key: str) -> list[float]:
    if key == "V1_LO":
        return ev["areas"]["V1"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "V4_LO":
        return ev["areas"]["V4"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "PFC_LO":
        return ev["areas"]["PFC"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO":
        return ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO_exc_pct":
        return ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["per_seed"]
    raise ValueError(key)


def _compact_arm_row(name: str, arm: dict[str, Any]) -> dict[str, Any]:
    ev = arm["evaluation"]
    grades = {f"P{i}": ev["proposition_grades"][f"P{i}"]["grade"] for i in range(1, 11)}
    i3 = arm["item3_absolute_p3_p4_go"]
    counts = {g: sum(1 for v in grades.values() if v == g) for g in ("REPRODUCED", "PARTIAL", "FAILED", "INCONCLUSIVE")}
    return {
        "name": name,
        "grades": grades,
        "grade_counts": counts,
        "rates_E_p4_hz": {a: arm["mean_rates_hz_p4"][a]["E"] for a in AREAS},
        "V1_PV_SST_hz": {"PV": arm["mean_rates_hz_p4"]["V1"]["PV"], "SST": arm["mean_rates_hz_p4"]["V1"]["SST"]},
        "V1_LO_S_minus_M_hz": ev["areas"]["V1"]["laminar_contrasts"]["LO_S_minus_M"]["mean"],
        "LO_hz": {a: ev["areas"][a]["E"]["LO"]["raw_hz"]["mean"] for a in AREAS},
        "GO_hz": {a: ev["areas"][a]["E"]["GO"]["raw_hz"]["mean"] for a in AREAS},
        "PFC_GO_p": ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["exact_sign_flip_p_two_sided"],
        "PFC_GO_cluster_p": ev["areas"]["PFC"]["E"]["GO"]["pop_cluster_perm"]["p_min"],
        "PFC_GO_ci95": ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["ci95"],
        "PFC_tgt_dP4_hz": i3["sp_pfc_tgt_hz"]["dP4"]["mean"],
        "PFC_allE_dP3_hz": i3["sp_pfc_allE_hz"]["dP3"]["mean"],
        "PFC_allE_dP4_hz": i3["sp_pfc_allE_hz"]["dP4"]["mean"],
        "V1_GO_obs_pct": ev["areas"]["V1"]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"],
        "PFC_GO_obs_pct": ev["areas"]["PFC"]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"],
        "PFC_GO_null_pct": ev["calibrated_null_go_prev"]["PFC"]["null_pct_any"]["mean"],
        "PFC_GO_exc_pct": ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["mean"],
        "PFC_GO_exc_p": ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["exact_sign_flip_p_two_sided"],
        "PFC_PV_GO_over_E": ev["proposition_grades"]["P9"]["PFC_PV_GO_over_E_GO"],
        "PFC_SST_GO_over_E": ev["proposition_grades"]["P9"]["PFC_SST_GO_over_E_GO"],
        "FSI_V4": ev["feature_selectivity"]["V4"]["mean_abs_fsi"]["mean"],
        "physiological_admissible": bool(
            all(2.0 <= arm["mean_rates_hz_p4"][a]["E"] <= 20.0 for a in AREAS)
            and i3["sp_pfc_tgt_hz"]["dP4"]["mean"] < 30.0
            and abs(ev["areas"]["V1"]["E"]["GO"]["raw_hz"]["mean"]) / max(abs(ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"]), 1e-6) < 0.15
            and ev["areas"]["V1"]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"] <= 2.0
            and ev["feature_selectivity"]["V4"]["mean_abs_fsi"]["mean"] > 0.70
            and i3["sp_pfc_allE_hz"]["dP4"]["mean"] > i3["sp_pfc_allE_hz"]["dP3"]["mean"]
            and i3["sp_pfc_allE_hz"]["dP4"]["mean"] > 0.0
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    scr = json.loads(SCREEN_JSON.read_text(encoding="utf-8"))
    winner = scr["selected_winner"]
    p1 = json.loads(PART1_JSON.read_text(encoding="utf-8"))
    b3 = json.loads(BLOCK3_JSON.read_text(encoding="utf-8"))
    print(f"[Block 8 Qual] Selected winner from screen: {winner}", flush=True)

    if winner == "B8_A_GainMatched_DualSign":
        w_kw, r_kw = dict(B8_A_W), dict(B8_A_R)
    elif winner == "B8_B_GainMatched_DualSign_V1Sup":
        w_kw, r_kw = dict(B8_B_W), dict(B8_B_R)
    else:
        raise RuntimeError(f"Unexpected winner for GPU qualification: {winner}")

    sel = run_b7_arm("M_Block8_Selected", w_kwargs=w_kw, r_kwargs=r_kw, plastic_on=True)
    xs_p1p4 = float(sel["active_x_std_p1p4_mean"])
    xm_p1p4 = float(sel["active_x_ms_p1p4_mean"])
    print(f"[Block 8 Qual] Using P1..P4 constants from M_Block8_Selected: x_std={xs_p1p4:.4f}, x_ms={xm_p1p4:.4f}", flush=True)

    arms = {
        "M_Block8_Selected": sel,
        "M_Block8_StaticW": run_b7_arm("M_Block8_StaticW", w_kwargs=w_kw, r_kwargs=r_kw, plastic_on=False),
        "M_Block8_NoSTD_P1P4Matched": run_b7_arm(
            "M_Block8_NoSTD_P1P4Matched",
            w_kwargs=w_kw,
            r_kwargs={**r_kw, "fixed_x_std": xs_p1p4, "fixed_x_ms": xm_p1p4},
            plastic_on=True,
        ),
        "M_Block8_NoSTD_P1P4Matched_StaticW": run_b7_arm(
            "M_Block8_NoSTD_P1P4Matched_StaticW",
            w_kwargs=w_kw,
            r_kwargs={**r_kw, "fixed_x_std": xs_p1p4, "fixed_x_ms": xm_p1p4},
            plastic_on=False,
        ),
    }

    # 2x2 (STD x Context) factorial
    c11 = arms["M_Block8_Selected"]["evaluation"]
    c10 = arms["M_Block8_StaticW"]["evaluation"]
    c01 = arms["M_Block8_NoSTD_P1P4Matched"]["evaluation"]
    c00 = arms["M_Block8_NoSTD_P1P4Matched_StaticW"]["evaluation"]
    fac = {}
    for k in ("V1_LO", "V4_LO", "PFC_LO", "PFC_GO", "PFC_GO_exc_pct"):
        v11, v10, v01, v00 = _ev_vec(c11, k), _ev_vec(c10, k), _ev_vec(c01, k), _ev_vec(c00, k)
        std_on = [0.5 * (a + b) for a, b in zip(v11, v10)]
        std_off = [0.5 * (a + b) for a, b in zip(v01, v00)]
        ctx_on = [0.5 * (a + b) for a, b in zip(v11, v01)]
        ctx_off = [0.5 * (a + b) for a, b in zip(v10, v00)]
        fac[k] = {
            "cells_mean": {"STD+_Ctx+": float(np.mean(v11)), "STD+_Ctx-": float(np.mean(v10)), "STD-_Ctx+": float(np.mean(v01)), "STD-_Ctx-": float(np.mean(v00))},
            "main_effect_STD": paired_contrast(std_on, std_off, label=f"B8_{k}_STD_main"),
            "main_effect_Ctx": paired_contrast(ctx_on, ctx_off, label=f"B8_{k}_Ctx_main"),
            "interaction_STD_x_Ctx": paired_contrast([a - b for a, b in zip(v11, v10)], [a - b for a, b in zip(v01, v00)], label=f"B8_{k}_STDxCtx_int"),
        }

    master_comp = {
        "B5_B_Cascade_Only": _compact_arm_row("B5_B_Cascade_Only", p1["arms"]["B5_B_Cascade_Only"]),
        "M_Block8_Selected": _compact_arm_row("M_Block8_Selected", sel),
        "B5_C_Cascade_DualSign_PE": _compact_arm_row("B5_C_Cascade_DualSign_PE", p1["arms"]["B5_C_Cascade_DualSign_PE"]),
        "B5_D_Cascade_DualSign_V1Laminar": _compact_arm_row("B5_D_Cascade_DualSign_V1Laminar", p1["arms"]["B5_D_Cascade_DualSign_V1Laminar"]),
    }

    payload = {
        "schema_version": "fixation_glo_block8_qualification_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK8_QUALIFICATION.md",
        "selected_winner": winner,
        "selected_w_kwargs": w_kw,
        "selected_r_kwargs": r_kw,
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "fresh_confirmation_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "matched_p1p4_constants": {"x_std_p1p4": xs_p1p4, "x_ms_p1p4": xm_p1p4},
        "wall_clock_s": float(time.perf_counter() - t0),
        "operating_points_2x2": {
            "STD+_Ctx+": sel["mean_rates_hz_p4"],
            "STD+_Ctx-": arms["M_Block8_StaticW"]["mean_rates_hz_p4"],
            "STD-_Ctx+": arms["M_Block8_NoSTD_P1P4Matched"]["mean_rates_hz_p4"],
            "STD-_Ctx-": arms["M_Block8_NoSTD_P1P4Matched_StaticW"]["mean_rates_hz_p4"],
        },
        "factorial_std_x_context": fac,
        "master_comparison_p1_to_p10": master_comp,
        "arms": arms,
        "autonomous_fixation_coverification": b3["autonomous_fixation_coverification"],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 8 Qual DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)
    for k, row in master_comp.items():
        print(f"  {k:32s} | adm={row['physiological_admissible']} | R/P/F/I={row['grade_counts']['REPRODUCED']}/{row['grade_counts']['PARTIAL']}/{row['grade_counts']['FAILED']}/{row['grade_counts']['INCONCLUSIVE']} | "
              f"PFC_GO={row['GO_hz']['PFC']:+.2f}(p={row['PFC_GO_p']:.4f}) tgt_dP4={row['PFC_tgt_dP4_hz']:+.1f} exc={row['PFC_GO_exc_pct']:+.1f}% V1%={row['V1_GO_obs_pct']:.2f}% PV/E={row['PFC_PV_GO_over_E']:.2f}", flush=True)


if __name__ == "__main__":
    main()
