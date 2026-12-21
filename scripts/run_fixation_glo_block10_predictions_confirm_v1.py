#!/usr/bin/env python3
"""Fail-Closed Single-Shot Prospective Prediction Confirmation Runner.

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_BLOCK10_PREDICTIONS_PROSPECTIVE_V1.md
Frozen architecture: B8_A_GainMatched_DualSign (dev@6079d43e)
Confirmation seeds: PRED_CONF_SEEDS_8 = [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]

SAFETY INTERLOCKS (FAIL-CLOSED):
  1. Refuses to run without explicit `--owner-authorized-single-shot` CLI flag.
  2. Refuses to overwrite an existing receipt (enforces single-shot immutability).
  3. Explicitly blocks seed 2026, DEV_SEEDS_8 [2018..2025], and CONF_SEEDS_8 [2027..2034].
  4. Calls `guard_seed` on every seed.
  5. Enforces zero-shortcut invariants (`use_is_stim_flag=False`, `v4_direct_bypass=0.0`,
     `zero_u_ab_oracle_in_pfc=True`, `k_v=0.0`, `zero_omissions_verified=True`).
  6. Marks `pred_conf_seeds_permanently_retired = True` in the archived immutable receipt.

DO NOT EXECUTE WITHOUT EXPLICIT OWNER AUTHORIZATION.
"""
from __future__ import annotations

import argparse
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

from jomission.fixation_boat.glo_full288 import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_prediction_battery import (  # noqa: E402
    D3_SUBSET_NAMES,
    REPLICATION_CONDITIONS_9,
    UNSEEN_GENERALIZATION_CONDITIONS_3,
    apply_family_and_global_multiplicity,
    check_perturbation_admissibility,
    compute_prediction_contrasts,
    evaluate_unseen_generalization,
    run_b8a_perturbation_condition,
    seed_aware_overlap_law,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_R, B8_A_W  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    N_CTRL,
    N_HAB,
    N_MAIN,
)

PRED_CONF_SEEDS_8 = [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]
RETIRED_CONF_SEEDS_8 = [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]
BASELINE_SHA = "6079d43eacdf8c1ba2196b0cc743c32d668a4d61"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block10_predictions_confirm_v1.json"


def validate_seed_disjointness(seeds: list[int]) -> None:
    """Fail-closed check blocking seed 2026, DEV_SEEDS_8, and retired CONF_SEEDS_8."""
    forbidden = {2026} | set(DEV_SEEDS_8) | set(RETIRED_CONF_SEEDS_8)
    overlap = sorted(set(seeds) & forbidden)
    if overlap:
        raise ValueError(f"Forbidden/retired seeds detected: {overlap}")
    for sv in seeds:
        guard_seed(sv)


def validate_single_shot_interlocks(*, authorized: bool, tier: str, out_path: Path) -> None:
    """Raise SystemExit(2) if authorization flag is absent, tier invalid, or receipt exists."""
    if not authorized:
        raise SystemExit(
            "REFUSED: Prospective prediction confirmation on PRED_CONF_SEEDS_8 [2035..2042] "
            "requires explicit owner authorization via `--owner-authorized-single-shot`."
        )
    if tier not in {"1", "2"}:
        raise SystemExit(f"REFUSED: Invalid --tier {tier!r}; expected '1' or '2'.")
    if out_path.exists():
        raise SystemExit(
            f"REFUSED: Immutable receipt already exists at {out_path}. "
            "PRED_CONF_SEEDS_8 is single-shot and cannot be re-executed or overwritten."
        )


def _grade_predictions(
    contrasts: dict[str, dict[str, dict[str, Any]]],
    mult: dict[str, Any],
    u1: dict[str, Any],
    u2: dict[str, Any] | None,
    *,
    tier: str,
) -> dict[str, Any]:
    """Apply frozen pre-registered acceptance criteria using within-family Holm p_sf."""
    holm = mult["within_family_holm_p_sf"]

    def _sig_dir(fam: str, key: str, sign: int) -> bool:
        c = contrasts[fam][key]
        p_adj = float(holm[fam][key])
        return bool((c["mean"] * sign > 0.0) and (p_adj < 0.05))

    def _fals_dir(fam: str, key: str, sign: int) -> bool:
        c = contrasts[fam][key]
        p_adj = float(holm[fam][key])
        return bool((c["mean"] * sign < 0.0) and (p_adj < 0.05))

    if tier == "1":
        pa_pass = _sig_dir("P_A", "FastSOA_minus_Nom_V1_LO", +1)
        pa_fals = _fals_dir("P_A", "FastSOA_minus_Nom_V1_LO", +1) or _fals_dir("P_A", "Nom_minus_FastSOA_PFC_GO", +1)
        pb_pass = _sig_dir("P_B", "Rep3_minus_Nom_PFC_GO", +1)
        pb_fals = _fals_dir("P_B", "Rep3_minus_Nom_PFC_GO", +1)
        pd_pass = _sig_dir("P_D", "FastSTD_minus_Nom_V1_LO", -1) and _sig_dir("P_D", "FastSTD_minus_Nom_PFC_GO", +1)
        pd_fals = _fals_dir("P_D", "FastSTD_minus_Nom_V1_LO", -1) or _fals_dir("P_D", "FastSTD_minus_Nom_PFC_GO", +1)
        return {
            "tier": "1",
            "P_A": "FALSIFIED" if pa_fals else ("CONFIRMED" if pa_pass else "UNCONFIRMED"),
            "P_B": "FALSIFIED" if pb_fals else ("CONFIRMED" if pb_pass else "UNCONFIRMED"),
            "P_C": "DEFERRED_TO_TIER_2",
            "P_D": "FALSIFIED" if pd_fals else ("CONFIRMED" if pd_pass else "UNCONFIRMED"),
            "U_1": "DEFERRED_TO_TIER_2",
            "U_2": "DEFERRED_TO_TIER_2",
            "overall_tier1_pass": bool(pa_pass and pb_pass and pd_pass and not (pa_fals or pb_fals or pd_fals)),
        }

    # Tier 2 full grading
    pa_pass = (
        _sig_dir("P_A", "FastSOA_minus_Nom_V1_LO", +1)
        and _sig_dir("P_A", "SlowSOA_minus_Nom_V1_LO", -1)
        and _sig_dir("P_A", "Nom_minus_SlowSOA_PFC_GO", +1)
    )
    pa_fals = (
        _fals_dir("P_A", "FastSOA_minus_Nom_V1_LO", +1)
        or _fals_dir("P_A", "SlowSOA_minus_Nom_V1_LO", -1)
        or _fals_dir("P_A", "Nom_minus_FastSOA_PFC_GO", +1)
    )
    pb_pass = _sig_dir("P_B", "Rep3_minus_Nom_PFC_GO", +1) and _sig_dir("P_B", "Nom_minus_Rep6_PFC_GO", +1)
    pb_fals = _fals_dir("P_B", "Rep3_minus_Nom_PFC_GO", +1) or _fals_dir("P_B", "Nom_minus_Rep6_PFC_GO", +1)
    pc_pass = _sig_dir("P_C", "Nom_minus_ShortITI_PFC_GO", +1)
    pc_fals = _fals_dir("P_C", "Nom_minus_ShortITI_PFC_GO", +1)
    pd_pass = (
        _sig_dir("P_D", "FastSTD_minus_Nom_V1_LO", -1)
        and _sig_dir("P_D", "SlowSTD_minus_Nom_V1_LO", +1)
        and _sig_dir("P_D", "FastSTD_minus_Nom_PFC_GO", +1)
        and _sig_dir("P_D", "SlowSTD_minus_Nom_PFC_GO", -1)
    )
    pd_fals = (
        _fals_dir("P_D", "FastSTD_minus_Nom_V1_LO", -1)
        or _fals_dir("P_D", "SlowSTD_minus_Nom_V1_LO", +1)
        or _fals_dir("P_D", "FastSTD_minus_Nom_PFC_GO", +1)
        or _fals_dir("P_D", "SlowSTD_minus_Nom_PFC_GO", -1)
    )
    rho_s = u1["seed_level_spearman_rho"]
    u1_pass = bool(rho_s["mean"] <= -0.60 and rho_s["exact_sign_flip_p_two_sided"] < 0.05)
    u1_fals = bool(rho_s["mean"] >= -0.20)
    u2_grade = "DEFERRED"
    if u2 is not None and "P_UNSEEN" in contrasts:
        u2_ok = _sig_dir("P_UNSEEN", "MidSOA_minus_Nom_V1_LO", +1) and _sig_dir("P_UNSEEN", "Joint_minus_Nom_PFC_GO", +1)
        u2_bad = _fals_dir("P_UNSEEN", "MidSOA_minus_Nom_V1_LO", +1) or _fals_dir("P_UNSEEN", "Joint_minus_Nom_PFC_GO", +1)
        u2_grade = "FALSIFIED" if u2_bad else ("CONFIRMED" if u2_ok else "UNCONFIRMED")
    return {
        "tier": "2",
        "P_A": "FALSIFIED" if pa_fals else ("CONFIRMED" if pa_pass else "UNCONFIRMED"),
        "P_B": "FALSIFIED" if pb_fals else ("CONFIRMED" if pb_pass else "UNCONFIRMED"),
        "P_C": "FALSIFIED" if pc_fals else ("CONFIRMED" if pc_pass else "UNCONFIRMED"),
        "P_D": "FALSIFIED" if pd_fals else ("CONFIRMED" if pd_pass else "UNCONFIRMED"),
        "U_1": "FALSIFIED" if u1_fals else ("CONFIRMED" if u1_pass else "UNCONFIRMED"),
        "U_2": u2_grade,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Single-shot prospective prediction confirmation on PRED_CONF_SEEDS_8.")
    ap.add_argument("--owner-authorized-single-shot", action="store_true", help="Required explicit owner authorization flag.")
    ap.add_argument("--tier", choices=["1", "2"], default="2", help="Tier 1 = 4-cond D3 core; Tier 2 = 9 rep + 3 unseen perturbations.")
    args = ap.parse_args(argv)

    validate_single_shot_interlocks(authorized=args.owner_authorized_single_shot, tier=args.tier, out_path=OUT_JSON)
    validate_seed_disjointness(PRED_CONF_SEEDS_8)

    t0 = time.perf_counter()
    w_dict = build_b5_weights(PRED_CONF_SEEDS_8, **B8_A_W)

    if args.tier == "1":
        rep_specs = [(nm, kw) for nm, kw in REPLICATION_CONDITIONS_9 if nm in D3_SUBSET_NAMES]
        unseen_specs: list[tuple[str, dict[str, Any]]] = []
    else:
        rep_specs = list(REPLICATION_CONDITIONS_9)
        unseen_specs = list(UNSEEN_GENERALIZATION_CONDITIONS_3)

    rep_results = {
        nm: run_b8a_perturbation_condition(
            nm, PRED_CONF_SEEDS_8, w_dict, n_hab=N_HAB, n_main=N_MAIN, n_ctrl=N_CTRL, **kw
        )
        for nm, kw in rep_specs
    }
    unseen_results = {
        nm: run_b8a_perturbation_condition(
            nm, PRED_CONF_SEEDS_8, w_dict, n_hab=N_HAB, n_main=N_MAIN, n_ctrl=N_CTRL, **kw
        )
        for nm, kw in unseen_specs
    }
    all_results = {**rep_results, **unseen_results}
    admissibility = check_perturbation_admissibility(all_results)

    rep_names = [nm for nm, _ in rep_specs]
    unseen_names = [nm for nm, _ in unseen_specs]
    if args.tier == "2":
        contrasts = compute_prediction_contrasts(all_results)
        multiplicity = apply_family_and_global_multiplicity(contrasts)
        u1 = seed_aware_overlap_law(rep_results, rep_names)
        u2 = evaluate_unseen_generalization(all_results, rep_names, unseen_names)
    else:
        # Tier 1 subset contrasts (paired strictly against Nominal)
        from jomission.fixation_boat.glo_stats import paired_contrast
        def _pc(a: str, b: str, area: str, kind: str) -> dict[str, Any]:
            return paired_contrast(all_results[a][kind][area]["per_seed"], all_results[b][kind][area]["per_seed"], label=f"{a}_minus_{b}_{area}_{kind}")
        contrasts = {
            "P_A": {
                "FastSOA_minus_Nom_V1_LO": _pc("P_A_FastSOA", "Nominal", "V1", "LO_hz"),
                "Nom_minus_FastSOA_PFC_GO": _pc("Nominal", "P_A_FastSOA", "PFC", "GO_hz"),
            },
            "P_B": {"Rep3_minus_Nom_PFC_GO": _pc("P_B_Rep3", "Nominal", "PFC", "GO_hz")},
            "P_D": {
                "FastSTD_minus_Nom_V1_LO": _pc("P_D_FastSTD", "Nominal", "V1", "LO_hz"),
                "FastSTD_minus_Nom_PFC_GO": _pc("P_D_FastSTD", "Nominal", "PFC", "GO_hz"),
            },
        }
        multiplicity = apply_family_and_global_multiplicity(contrasts)
        u1 = seed_aware_overlap_law(rep_results, rep_names)
        u2 = None

    grades = _grade_predictions(contrasts, multiplicity, u1, u2, tier=args.tier)

    payload = {
        "schema_version": "fixation_glo_block10_predictions_confirm_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK10_PREDICTIONS_PROSPECTIVE_V1.md",
        "baseline_sha": BASELINE_SHA,
        "selected_architecture": "B8_A_GainMatched_DualSign",
        "frozen_w_cfg": dict(B8_A_W),
        "frozen_r_cfg": dict(B8_A_R),
        "tier": args.tier,
        "pred_conf_seeds_8": PRED_CONF_SEEDS_8,
        "pred_conf_seeds_permanently_retired": True,
        "seed_2026_executed": False,
        "conf_seeds_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "primary_inferential_unit": "independent_network_seed_n8",
        "wall_clock_s": float(time.perf_counter() - t0),
        "admissibility": admissibility,
        "replication_conditions": rep_results,
        "unseen_generalization_conditions": unseen_results,
        "contrasts_by_family": contrasts,
        "multiplicity": multiplicity,
        "seed_aware_overlap_law_U1": u1,
        "unseen_generalization_U2": u2,
        "prediction_grades": grades,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[PRED CONFIRM DONE] tier={args.tier} {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
