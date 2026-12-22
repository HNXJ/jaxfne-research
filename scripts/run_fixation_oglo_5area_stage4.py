#!/usr/bin/env python3
"""Run Fixation-OGLO 5-Area Stage 4 — Strict-Reset Schmitt-IOI Oscillator (OPT_B).

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE4_STRICT_SCHMITT_V1.md
Automata ledger:    docs/programme/automata_log_fixation_oglo.jsonl
Disjoint seeds:     OGLO5_DEV_SEEDS_8 = [4018..4025] ONLY (OGLO5_CONF_SEEDS_8 locked).
"""
from __future__ import annotations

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

from jomission.fixation_boat.glo_prediction_battery import holm_bonferroni_adjust  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402
from jomission.fixation_oglo.oglo_5area import (  # noqa: E402
    AREAS_5,
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
    build_5area_weights,
    validate_oglo5_dev_seeds,
)
from jomission.fixation_oglo.oglo_5area_stage3 import run_oglo_5area_stage3_arm  # noqa: E402

BASELINE_SHA = "260141dd"
OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage4_v1.json"


def main() -> None:
    validate_oglo5_dev_seeds(OGLO5_DEV_SEEDS_8)
    t0 = time.perf_counter()
    w_ff25 = build_5area_weights(OGLO5_DEV_SEEDS_8, ff_fef_pfc_scale=2.5)

    arm_specs = (
        ("A5_S3_A1_Fixed1Hz_SOA1200", False, "A5_S4_A1_Fixed1Hz_SOA1200"),
        ("A5_S3_A2_SchmittIOI_Sin_SOA1000", True, "A5_S4_A2_StrictSchmitt_SOA1000"),
        ("A5_S3_A3_SchmittIOI_Sin_SOA1200", True, "A5_S4_A3_StrictSchmitt_SOA1200"),
        ("A5_S3_A4_SchmittIOI_Sin_SOA1500", True, "A5_S4_A4_StrictSchmitt_SOA1500"),
    )
    arms_out: dict[str, Any] = {}
    for base_arm, strict_flag, label in arm_specs:
        arms_out[label] = run_oglo_5area_stage3_arm(
            base_arm, OGLO5_DEV_SEEDS_8, w_ff25, iti_s=2.0,
            strict_on_dur_reset=strict_flag, arm_label_override=label,
        )

    def _pc(a: str, b: str, getter, label: str) -> dict[str, Any]:
        return paired_contrast(getter(arms_out[a]), getter(arms_out[b]), label=label)

    g_sel = lambda d: d["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["per_seed"]
    g_ot_del_pfc = lambda d: d["O_temp_vs_delay_hz"]["PFC"]["per_seed"]
    g_oid_pfc = lambda d: d["O_ident_pooled_hz"]["PFC"]["per_seed"]
    g_ot_del_fef = lambda d: d["O_temp_vs_delay_hz"]["FEF"]["per_seed"]

    primary_contrasts = {
        "a3_minus_a1_selectivity": _pc("A5_S4_A3_StrictSchmitt_SOA1200", "A5_S4_A1_Fixed1Hz_SOA1200", g_sel, "A3_minus_A1_selectivity"),
        "a3_minus_a1_O_temp_delay_PFC": _pc("A5_S4_A3_StrictSchmitt_SOA1200", "A5_S4_A1_Fixed1Hz_SOA1200", g_ot_del_pfc, "A3_minus_A1_O_temp_delay_PFC"),
        "a3_minus_a1_O_ident_pooled_PFC": _pc("A5_S4_A3_StrictSchmitt_SOA1200", "A5_S4_A1_Fixed1Hz_SOA1200", g_oid_pfc, "A3_minus_A1_O_ident_pooled_PFC"),
        "a3_minus_a1_O_temp_delay_FEF": _pc("A5_S4_A3_StrictSchmitt_SOA1200", "A5_S4_A1_Fixed1Hz_SOA1200", g_ot_del_fef, "A3_minus_A1_O_temp_delay_FEF"),
    }
    primary_holm = holm_bonferroni_adjust({
        k: float(v["exact_sign_flip_p_two_sided"]) for k, v in primary_contrasts.items()
    })

    payload = {
        "schema": "fixation_oglo_5area_stage4_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE4_STRICT_SCHMITT_V1.md",
        "automata_ledger": "docs/programme/automata_log_fixation_oglo.jsonl",
        "selected_option": "OPT_B_STRICT_SCHMITT_ONLY",
        "baseline_sha": BASELINE_SHA,
        "areas": list(AREAS_5),
        "n_neurons_total": len(AREAS_5) * 96,
        "primary_family_size_m": len(primary_contrasts),
        "empirical_omission_data_accessed": False,
        "oglo5_dev_seeds_8": list(OGLO5_DEV_SEEDS_8),
        "oglo5_conf_seeds_8_locked": list(OGLO5_CONF_SEEDS_8),
        "oglo_dev_or_conf_executed": False,
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "symmetric_iti_decay": True,
        "continuous_amp_env_iti_decay": True,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "spiking_arms": arms_out,
        "primary_contrasts_m4": primary_contrasts,
        "primary_holm_p_sf": primary_holm,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote 5-area Stage 4 receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
