#!/usr/bin/env python3
"""Fail-Closed Single-Shot Prospective Confirmation Runner for Fixation-OGLO.

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md
Frozen architecture: S3_C_RelEnv_DivNormH_Quad (dev@b2562e94)
Confirmation seeds: OGLO_CONF_SEEDS_8 = [3027, 3028, 3029, 3030, 3031, 3032, 3033, 3034]

SAFETY INTERLOCKS (FAIL-CLOSED):
  1. Refuses to run without explicit `--owner-authorized-single-shot` CLI flag.
  2. Refuses to overwrite an existing receipt (enforces single-shot immutability).
  3. Explicitly blocks OGLO_DEV_SEEDS_8 [3018..3025] and ALL Fixation-GLO seeds [2018..2042].
  4. Marks `oglo_conf_seeds_permanently_retired = True` and
     `empirical_omission_data_accessed = False` in the archived immutable receipt.

DO NOT EXECUTE WITHOUT EXPLICIT SEPARATE OWNER AUTHORIZATION.
"""
from __future__ import annotations

import argparse
import json
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_prediction_battery import (  # noqa: E402
    benjamini_hochberg_fdr,
    holm_bonferroni_adjust,
)
from jomission.fixation_oglo.oglo_paradigm import (  # noqa: E402
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    _FORBIDDEN_GLO_SEEDS,
)
from jomission.fixation_oglo.oglo_stage2 import (  # noqa: E402
    STATIC_X_MS,
    STATIC_X_STD,
)

BASELINE_SHA = "b2562e949601f6ac545bd82075ae0e70cb86342a"
OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_prospective_confirm_v1.json"


def validate_oglo_confirm_seeds(seeds: list[int]) -> None:
    """Fail-closed check blocking dev seeds and all Fixation-GLO locked/retired seeds."""
    forbidden = set(OGLO_DEV_SEEDS_8) | set(_FORBIDDEN_GLO_SEEDS)
    overlap = sorted(set(seeds) & forbidden)
    if overlap:
        raise ValueError(f"Forbidden dev/Fixation-GLO seeds detected: {overlap}")
    if list(seeds) != list(OGLO_CONF_SEEDS_8):
        raise ValueError(
            f"Confirmation requires exact OGLO_CONF_SEEDS_8={OGLO_CONF_SEEDS_8}; got {seeds}"
        )


def validate_single_shot_interlocks(*, authorized: bool, out_path: Path) -> None:
    """Raise SystemExit(2) if authorization flag is absent or receipt already exists."""
    if not authorized:
        raise SystemExit(
            "REFUSED: Prospective confirmation on OGLO_CONF_SEEDS_8 [3027..3034] "
            "requires explicit owner authorization via `--owner-authorized-single-shot`."
        )
    if out_path.exists():
        raise SystemExit(
            f"REFUSED: Immutable receipt already exists at {out_path}. "
            "OGLO_CONF_SEEDS_8 is single-shot and cannot be re-executed or overwritten."
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Single-shot blind confirmation on OGLO_CONF_SEEDS_8.")
    ap.add_argument(
        "--owner-authorized-single-shot",
        action="store_true",
        help="Required explicit owner authorization flag.",
    )
    args = ap.parse_args(argv)

    validate_single_shot_interlocks(authorized=args.owner_authorized_single_shot, out_path=OUT_JSON)
    validate_oglo_confirm_seeds(OGLO_CONF_SEEDS_8)

    # Deferred heavy imports so interlock checks never touch JAX/GPU.
    from jomission.fixation_oglo import oglo_stage4
    from run_fixation_glo_block5_screen import build_b5_weights
    from run_fixation_glo_block8_screen import B8_A_W

    # Temporarily scope dev-seed guard ONLY inside this owner-authorized single-shot entrypoint.
    orig_validator = oglo_stage4.validate_oglo_dev_seeds
    oglo_stage4.validate_oglo_dev_seeds = validate_oglo_confirm_seeds  # type: ignore[assignment]
    t0 = time.perf_counter()
    try:
        w_dict = build_b5_weights(OGLO_CONF_SEEDS_8, **B8_A_W)
        arms_out: dict[str, Any] = {}
        arms_out["S4_A_Ref_S3C"] = oglo_stage4.run_oglo_stage4_arm_full288(
            "S4_A_Ref_S3C", OGLO_CONF_SEEDS_8, w_dict, iti_s=2.0
        )
        for arm in (
            "S4_B_MatchedStaticSTD",
            "S4_C_Freq_0p75Hz",
            "S4_D_Freq_1p25Hz",
            "S4_E_Freq_1p50Hz",
            "S4_F_AmpMatched_NoPhase",
            "S4_G_Grid531ms",
        ):
            kw = (
                {"static_x_std": STATIC_X_STD, "static_x_ms": STATIC_X_MS}
                if arm == "S4_B_MatchedStaticSTD"
                else {}
            )
            arms_out[arm] = oglo_stage4.run_oglo_stage4_arm_full288(
                arm, OGLO_CONF_SEEDS_8, w_dict, iti_s=2.0, **kw
            )
    finally:
        oglo_stage4.validate_oglo_dev_seeds = orig_validator  # type: ignore[assignment]

    contrasts = oglo_stage4.compute_stage4_contrasts(arms_out)
    # 4-family multiplicity adjustment (Holm within family + global BH FDR)
    families: dict[str, dict[str, float]] = {
        "F1_TemporalOmission": {
            "O_temp_vs_fx_PFC": float(arms_out["S4_A_Ref_S3C"]["O_temp_vs_fx_hz"]["PFC"]["exact_sign_flip_p_two_sided"]),
            "O_temp_vs_delay_PFC": float(arms_out["S4_A_Ref_S3C"]["O_temp_vs_delay_hz"]["PFC"]["exact_sign_flip_p_two_sided"]),
        },
        "F2_IdentityOmission": {
            "O_ident_p2_PFC": float(arms_out["S4_A_Ref_S3C"]["O_ident_by_pos_hz"]["p2"]["PFC"]["exact_sign_flip_p_two_sided"]),
            "O_ident_p3_PFC": float(arms_out["S4_A_Ref_S3C"]["O_ident_by_pos_hz"]["p3"]["PFC"]["exact_sign_flip_p_two_sided"]),
            "O_ident_p4_PFC": float(arms_out["S4_A_Ref_S3C"]["O_ident_by_pos_hz"]["p4"]["PFC"]["exact_sign_flip_p_two_sided"]),
            "O_ident_pooled_PFC": float(arms_out["S4_A_Ref_S3C"]["O_ident_pooled_hz"]["PFC"]["exact_sign_flip_p_two_sided"]),
        },
        "F3_LocalOddball": {
            "intact_LO_V1": float(arms_out["S4_A_Ref_S3C"]["intact_LO_hz"]["V1"]["exact_sign_flip_p_two_sided"]),
            "intact_LO_V4": float(arms_out["S4_A_Ref_S3C"]["intact_LO_hz"]["V4"]["exact_sign_flip_p_two_sided"]),
            "intact_LO_PFC": float(arms_out["S4_A_Ref_S3C"]["intact_LO_hz"]["PFC"]["exact_sign_flip_p_two_sided"]),
        },
        "F4_MechanisticAblations": {
            k: float(contrasts[k]["exact_sign_flip_p_two_sided"])
            for k in (
                "matched_std_O_ident_p3_PFC",
                "matched_std_O_ident_pooled_PFC",
                "freq_0p75_selectivity",
                "freq_1p25_selectivity",
                "freq_1p50_selectivity",
                "nophase_selectivity",
                "nophase_O_temp_delay_PFC",
            )
        },
    }
    holm_by_fam = {fam: holm_bonferroni_adjust(pdict) for fam, pdict in families.items()}
    global_p = {f"{fam}::{k}": v for fam, pdict in families.items() for k, v in pdict.items()}
    global_bh = benjamini_hochberg_fdr(global_p)

    payload = {
        "schema": "fixation_oglo_prospective_confirm_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md",
        "baseline_sha": BASELINE_SHA,
        "frozen_architecture": "S3_C_RelEnv_DivNormH_Quad",
        "empirical_omission_data_accessed": False,
        "oglo_conf_seeds_8": list(OGLO_CONF_SEEDS_8),
        "oglo_conf_seeds_permanently_retired": True,
        "oglo_dev_seeds_executed": False,
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "symmetric_iti_decay": True,
        "continuous_amp_env_iti_decay": True,
        "static_std_mode": "rate_preserving_S3D_0.7517_0.4361",
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "spiking_arms": arms_out,
        "paired_contrasts": contrasts,
        "multiplicity": {
            "within_family_holm_p_sf": holm_by_fam,
            "global_bh_q_p_sf": global_bh,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote immutable confirmation receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
