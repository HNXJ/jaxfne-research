#!/usr/bin/env python3
"""Block 7 Part 2 — Repaired P1..P4 Conductance-Matched No-STD, 2x2 (STD x Context), & Paired FB Ablations.

Reads exact P1..P4 active-channel stimulus-on means from Block 7 Part 1
(fixation_glo_block7_part1_mechanisms_v1.json) and runs 4 arms on DEV_SEEDS_8:
  1. B5_B_NoSTD_P1P4Matched
  2. B5_B_NoSTD_P1P4Matched_StaticW
  3. B5_C_Ablate_PFC_to_V4_FB
  4. B5_C_Ablate_V4_to_V1_FB

Outputs:
  results/fixation_boat/fixation_glo_block7_part2_factorial_fb_v1.json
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

from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402
from run_fixation_glo_block7_part1_mechanisms import run_b7_arm  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import DEV_SEEDS_8  # noqa: E402

PART1_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block7_part1_mechanisms_v1.json"
BLOCK6_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block6_replication_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block7_part2_factorial_fb_v1.json"


def _ev_vec(ev: dict[str, Any], key: str) -> list[float]:
    if key == "V1_LO":
        return ev["areas"]["V1"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "V4_LO":
        return ev["areas"]["V4"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "PFC_LO":
        return ev["areas"]["PFC"]["E"]["LO"]["raw_hz"]["per_seed"]
    if key == "V1_GO":
        return ev["areas"]["V1"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "V4_GO":
        return ev["areas"]["V4"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO":
        return ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["per_seed"]
    if key == "PFC_GO_exc_pct":
        return ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["per_seed"]
    if key == "PFC_XG_minus_M_GO":
        return ev["areas"]["PFC"]["laminar_contrasts"]["GO_XG_minus_M"]["per_seed"]
    if key == "GC_LO_early":
        return ev["granger_causality"]["LO"]["early_minus_base"]["per_seed"]
    if key == "GC_GO_early":
        return ev["granger_causality"]["GO"]["early_minus_base"]["per_seed"]
    raise ValueError(key)


def _paired_fb_table(intact_ev: dict[str, Any], ablate_ev: dict[str, Any], tag: str) -> dict[str, Any]:
    out = {}
    for k in ("V1_LO", "V4_LO", "PFC_LO", "V1_GO", "V4_GO", "PFC_GO", "PFC_GO_exc_pct", "PFC_XG_minus_M_GO", "GC_LO_early", "GC_GO_early"):
        out[k] = paired_contrast(_ev_vec(intact_ev, k), _ev_vec(ablate_ev, k), label=f"{tag}_{k}")
    return out


def main() -> None:
    t0 = time.perf_counter()
    p1 = json.loads(PART1_JSON.read_text(encoding="utf-8"))
    b6 = json.loads(BLOCK6_JSON.read_text(encoding="utf-8"))

    x_std_p1p4 = float(p1["matched_B5_B_p1p4_constants"]["x_std_p1p4"])
    x_ms_p1p4 = float(p1["matched_B5_B_p1p4_constants"]["x_ms_p1p4"])
    print(f"[Block 7 Part 2] Using validated P1..P4 constants from Part 1: x_std={x_std_p1p4:.4f}, x_ms={x_ms_p1p4:.4f}", flush=True)

    arms = {
        "B5_B_NoSTD_P1P4Matched": run_b7_arm(
            "B5_B_NoSTD_P1P4Matched",
            r_kwargs={"use_cascade": True, "use_dual_sign_pe": False, "fixed_x_std": x_std_p1p4, "fixed_x_ms": x_ms_p1p4},
            plastic_on=True,
        ),
        "B5_B_NoSTD_P1P4Matched_StaticW": run_b7_arm(
            "B5_B_NoSTD_P1P4Matched_StaticW",
            r_kwargs={"use_cascade": True, "use_dual_sign_pe": False, "fixed_x_std": x_std_p1p4, "fixed_x_ms": x_ms_p1p4},
            plastic_on=False,
        ),
        "B5_C_Ablate_PFC_to_V4_FB": run_b7_arm(
            "B5_C_Ablate_PFC_to_V4_FB",
            w_kwargs={"fb_pfc_v4_scale": 0.0},
            r_kwargs={"use_cascade": True, "use_dual_sign_pe": True},
            plastic_on=True,
        ),
        "B5_C_Ablate_V4_to_V1_FB": run_b7_arm(
            "B5_C_Ablate_V4_to_V1_FB",
            w_kwargs={"fb_v4_v1_scale": 0.0},
            r_kwargs={"use_cascade": True, "use_dual_sign_pe": True},
            plastic_on=True,
        ),
    }

    # 2x2 (STD x Context) Factorial table
    c_11 = p1["arms"]["B5_B_Cascade_Only"]["evaluation"]             # STD+, Ctx+
    c_10 = b6["arms"]["Static_W_pred"]["evaluation"]                 # STD+, Ctx-
    c_01 = arms["B5_B_NoSTD_P1P4Matched"]["evaluation"]              # STD-, Ctx+
    c_00 = arms["B5_B_NoSTD_P1P4Matched_StaticW"]["evaluation"]      # STD-, Ctx-

    factorial_std_ctx: dict[str, Any] = {}
    for k in ("V1_LO", "V4_LO", "PFC_LO", "PFC_GO", "PFC_GO_exc_pct"):
        v11, v10, v01, v00 = _ev_vec(c_11, k), _ev_vec(c_10, k), _ev_vec(c_01, k), _ev_vec(c_00, k)
        std_on = [0.5 * (a + b) for a, b in zip(v11, v10)]
        std_off = [0.5 * (a + b) for a, b in zip(v01, v00)]
        ctx_on = [0.5 * (a + b) for a, b in zip(v11, v01)]
        ctx_off = [0.5 * (a + b) for a, b in zip(v10, v00)]
        diff_ctx_std_on = [a - b for a, b in zip(v11, v10)]
        diff_ctx_std_off = [a - b for a, b in zip(v01, v00)]
        factorial_std_ctx[k] = {
            "cells_mean": {"STD+_Ctx+": float(np.mean(v11)), "STD+_Ctx-": float(np.mean(v10)), "STD-_Ctx+": float(np.mean(v01)), "STD-_Ctx-": float(np.mean(v00))},
            "main_effect_STD": paired_contrast(std_on, std_off, label=f"{k}_STD_main"),
            "main_effect_Ctx": paired_contrast(ctx_on, ctx_off, label=f"{k}_Ctx_main"),
            "interaction_STD_x_Ctx": paired_contrast(diff_ctx_std_on, diff_ctx_std_off, label=f"{k}_STDxCtx_int"),
        }

    operating_points = {
        "STD+_Ctx+": p1["arms"]["B5_B_Cascade_Only"]["mean_rates_hz_p4"],
        "STD+_Ctx-": b6["arms"]["Static_W_pred"]["mean_rates_hz_p4"],
        "STD-_Ctx+": arms["B5_B_NoSTD_P1P4Matched"]["mean_rates_hz_p4"],
        "STD-_Ctx-": arms["B5_B_NoSTD_P1P4Matched_StaticW"]["mean_rates_hz_p4"],
    }

    # Direct paired feedback-ablation contrasts on BOTH B5_B and B5_C
    b5b_int = p1["arms"]["B5_B_Cascade_Only"]["evaluation"]
    b5c_int = p1["arms"]["B5_C_Cascade_DualSign_PE"]["evaluation"]
    fb_paired = {
        "B5_B_Intact_minus_Ablate_PFC_to_V4": _paired_fb_table(b5b_int, b6["arms"]["Ablate_PFC_to_V4_FB"]["evaluation"], "B5B_noPFCV4"),
        "B5_B_Intact_minus_Ablate_V4_to_V1": _paired_fb_table(b5b_int, b6["arms"]["Ablate_V4_to_V1_FB"]["evaluation"], "B5B_noV4V1"),
        "B5_C_Intact_minus_Ablate_PFC_to_V4": _paired_fb_table(b5c_int, arms["B5_C_Ablate_PFC_to_V4_FB"]["evaluation"], "B5C_noPFCV4"),
        "B5_C_Intact_minus_Ablate_V4_to_V1": _paired_fb_table(b5c_int, arms["B5_C_Ablate_V4_to_V1_FB"]["evaluation"], "B5C_noV4V1"),
    }

    payload = {
        "schema_version": "fixation_glo_block7_part2_factorial_fb_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK7_QUALIFICATION.md",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "matched_p1p4_constants": {"x_std_p1p4": x_std_p1p4, "x_ms_p1p4": x_ms_p1p4},
        "wall_clock_s": float(time.perf_counter() - t0),
        "operating_points_2x2": operating_points,
        "factorial_std_x_context": factorial_std_ctx,
        "paired_feedback_ablations": fb_paired,
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 7 Part 2 DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
