#!/usr/bin/env python3
"""Fail-Closed Single-Shot Prospective Confirmation Runner for Fixation-OGLO (5-Area).

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md
Frozen architecture: Stage 5 calibrated Schmitt-IOI (OPT_B_ONTH080_REFR055_FF2P35)
Confirmation seeds: OGLO5_CONF_SEEDS_8 = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]

SAFETY INTERLOCKS (FAIL-CLOSED):
  1. Refuses to run without explicit `--owner-authorized-single-shot` CLI flag.
  2. Refuses to overwrite an existing receipt (enforces single-shot immutability).
  3. Explicitly blocks OGLO5_DEV_SEEDS_8 [4018..4025], 3-area OGLO seeds [3018..3034],
     all Fixation-GLO seeds [2018..2042], and Fixation S1-S8 held-out seed 1377.
  4. Requires exact equality with OGLO5_CONF_SEEDS_8.
  5. Marks `oglo5_conf_seeds_permanently_retired = True`,
     `empirical_omission_data_accessed = False`, `seed_2026_executed = False`,
     and `seed_1377_executed = False` in the archived immutable receipt.

DO NOT EXECUTE WITHOUT EXPLICIT SEPARATE OWNER AUTHORIZATION.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os as _os
import subprocess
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

from jomission.fixation_boat.glo_prediction_battery import holm_bonferroni_adjust  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402
from jomission.fixation_oglo.oglo_5area import (  # noqa: E402
    AREAS_5,
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
)
from jomission.fixation_oglo.oglo_paradigm import (  # noqa: E402
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    _FORBIDDEN_GLO_SEEDS,
)

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md"
OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_prospective_confirm_v1.json"

ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("A5_S3_A1_Fixed1Hz_SOA1200", "A5_C1_Fixed1Hz_SOA1200"),
    ("A5_S3_A2_SchmittIOI_Sin_SOA1000", "A5_C2_CalSchmitt_SOA1000"),
    ("A5_S3_A3_SchmittIOI_Sin_SOA1200", "A5_C3_CalSchmitt_SOA1200"),
    ("A5_S3_A4_SchmittIOI_Sin_SOA1500", "A5_C4_CalSchmitt_SOA1500"),
)

PRIMARY_CONTRAST_KEYS: tuple[str, ...] = (
    "c3_minus_c1_selectivity",
    "c3_minus_c1_O_temp_delay_PFC",
    "c3_minus_c1_O_ident_pooled_PFC",
    "c3_minus_c1_O_temp_delay_FEF",
)


def validate_oglo5_confirm_seeds(seeds: list[int]) -> None:
    """Fail-closed check blocking dev/locked/retired seeds and requiring exact OGLO5_CONF_SEEDS_8."""
    forbidden = (
        set(_FORBIDDEN_GLO_SEEDS)
        | {1377, 2026}
        | set(OGLO_DEV_SEEDS_8)
        | set(OGLO_CONF_SEEDS_8)
        | set(OGLO5_DEV_SEEDS_8)
    )
    overlap = sorted(set(int(s) for s in seeds) & forbidden)
    if overlap:
        raise ValueError(f"Forbidden dev/locked/retired seeds detected: {overlap}")
    if [int(s) for s in seeds] != list(OGLO5_CONF_SEEDS_8):
        raise ValueError(
            f"5-area confirmation requires exact OGLO5_CONF_SEEDS_8={OGLO5_CONF_SEEDS_8}; got {seeds}"
        )


def validate_single_shot_interlocks(*, authorized: bool, out_path: Path) -> None:
    """Raise SystemExit if authorization flag is absent or receipt already exists."""
    if not authorized:
        raise SystemExit(
            "REFUSED: 5-area prospective confirmation on OGLO5_CONF_SEEDS_8 [4027..4034] "
            "requires explicit owner authorization via `--owner-authorized-single-shot`."
        )
    if out_path.exists():
        raise SystemExit(
            f"REFUSED: Immutable receipt already exists at {out_path}. "
            "OGLO5_CONF_SEEDS_8 is single-shot and cannot be re-executed or overwritten."
        )


def summarize_per_seed_p4_e(arms_out: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Summarize per-seed intact p4 PFC E firing rate (min/mean/max/n_gt_20_hz) across arms."""
    out: dict[str, dict[str, Any]] = {}
    for arm_name, arm_data in arms_out.items():
        vals = [float(v) for v in arm_data["p4_intact_E_per_seed_hz"]["PFC"]["per_seed"]]
        out[arm_name] = {
            "per_seed": vals,
            "min": float(min(vals)),
            "mean": float(sum(vals) / len(vals)),
            "max": float(max(vals)),
            "n_gt_20_hz": int(sum(1 for v in vals if v > 20.0)),
        }
    return out


def _git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _spec_sha256() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Single-shot blind 5-area confirmation on OGLO5_CONF_SEEDS_8."
    )
    ap.add_argument(
        "--owner-authorized-single-shot",
        action="store_true",
        help="Required explicit owner authorization flag.",
    )
    args = ap.parse_args(argv)

    validate_single_shot_interlocks(
        authorized=args.owner_authorized_single_shot,
        out_path=OUT_JSON,
    )
    validate_oglo5_confirm_seeds(OGLO5_CONF_SEEDS_8)

    # Deferred heavy imports so interlock checks never touch JAX/GPU.
    import jaxfne
    from jomission.fixation_oglo import oglo_5area, oglo_5area_stage5

    orig_5area_validator = oglo_5area.validate_oglo5_dev_seeds
    orig_s5_validator = oglo_5area_stage5.validate_oglo5_dev_seeds
    oglo_5area.validate_oglo5_dev_seeds = validate_oglo5_confirm_seeds  # type: ignore[assignment]
    oglo_5area_stage5.validate_oglo5_dev_seeds = validate_oglo5_confirm_seeds  # type: ignore[assignment]

    t0 = time.perf_counter()
    try:
        w_ff = oglo_5area.build_5area_weights(
            OGLO5_CONF_SEEDS_8,
            ff_fef_pfc_scale=oglo_5area_stage5.STAGE5_FF_FEF_PFC,
        )
        arms_out: dict[str, Any] = {}
        for base_arm, label in ARM_SPECS:
            arms_out[label] = oglo_5area_stage5.run_oglo_5area_stage5_arm(
                base_arm,
                OGLO5_CONF_SEEDS_8,
                w_ff,
                iti_s=2.0,
                on_th_val=oglo_5area_stage5.STAGE5_ON_TH,
                refr_frac_val=oglo_5area_stage5.STAGE5_REFR_FRAC,
                arm_label_override=label,
            )
    finally:
        oglo_5area.validate_oglo5_dev_seeds = orig_5area_validator  # type: ignore[assignment]
        oglo_5area_stage5.validate_oglo5_dev_seeds = orig_s5_validator  # type: ignore[assignment]

    def _pc(a: str, b: str, getter, label: str) -> dict[str, Any]:
        return paired_contrast(getter(arms_out[a]), getter(arms_out[b]), label=label)

    g_sel = lambda d: d["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["per_seed"]
    g_ot_del_pfc = lambda d: d["O_temp_vs_delay_hz"]["PFC"]["per_seed"]
    g_oid_pfc = lambda d: d["O_ident_pooled_hz"]["PFC"]["per_seed"]
    g_ot_del_fef = lambda d: d["O_temp_vs_delay_hz"]["FEF"]["per_seed"]

    c3, c1 = "A5_C3_CalSchmitt_SOA1200", "A5_C1_Fixed1Hz_SOA1200"
    primary_contrasts = {
        "c3_minus_c1_selectivity": _pc(c3, c1, g_sel, "C3_minus_C1_selectivity"),
        "c3_minus_c1_O_temp_delay_PFC": _pc(c3, c1, g_ot_del_pfc, "C3_minus_C1_O_temp_delay_PFC"),
        "c3_minus_c1_O_ident_pooled_PFC": _pc(c3, c1, g_oid_pfc, "C3_minus_C1_O_ident_pooled_PFC"),
        "c3_minus_c1_O_temp_delay_FEF": _pc(c3, c1, g_ot_del_fef, "C3_minus_C1_O_temp_delay_FEF"),
    }
    primary_holm = holm_bonferroni_adjust(
        {k: float(v["exact_sign_flip_p_two_sided"]) for k, v in primary_contrasts.items()}
    )

    payload = {
        "schema": "fixation_oglo_5area_prospective_confirm_v1",
        "spec": str(SPEC_PATH.relative_to(ROOT).as_posix()),
        "spec_sha256": _spec_sha256(),
        "code_sha": _git_head_sha(),
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "selected_option": "OPT_B_ONTH080_REFR055_FF2P35",
        "areas": list(AREAS_5),
        "n_neurons_total": len(AREAS_5) * 96,
        "on_th": float(oglo_5area_stage5.STAGE5_ON_TH),
        "refr_frac": float(oglo_5area_stage5.STAGE5_REFR_FRAC),
        "ff_fef_pfc_scale": float(oglo_5area_stage5.STAGE5_FF_FEF_PFC),
        "primary_family_size_m": len(primary_contrasts),
        "empirical_omission_data_accessed": False,
        "oglo5_conf_seeds_8": list(OGLO5_CONF_SEEDS_8),
        "oglo5_conf_seeds_permanently_retired": True,
        "oglo5_dev_seeds_executed": False,
        "seed_2026_executed": False,
        "seed_1377_executed": False,
        "use_is_stim_flag": False,
        "symmetric_iti_decay": True,
        "continuous_amp_env_iti_decay": True,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "spiking_arms": arms_out,
        "p4_pfc_e_per_seed_summary": summarize_per_seed_p4_e(arms_out),
        "primary_contrasts_m4": primary_contrasts,
        "primary_holm_p_sf": primary_holm,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote immutable 5-area confirmation receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
