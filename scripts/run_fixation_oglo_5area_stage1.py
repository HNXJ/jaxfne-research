#!/usr/bin/env python3
"""Run Fixation-OGLO 5-Area Stage 1 (Opus-Revised) Blind Screen.

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE1_V1.md
Review record:      docs/programme/OPUS_ARGUMENT_FIXATION_OGLO_5AREA_STAGE1_2026-12-21.md
Disjoint seeds:     OGLO5_DEV_SEEDS_8 = [4018..4025] ONLY (OGLO5_CONF_SEEDS_8 locked).
Strict firewall:    empirical_omission_data_accessed = False.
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
    run_oglo_5area_arm,
    validate_oglo5_dev_seeds,
)

BASELINE_SHA = "f13f72bc49521b21d099f938751711acad8856ec"
OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage1_v1.json"


def main() -> None:
    validate_oglo5_dev_seeds(OGLO5_DEV_SEEDS_8)
    t0 = time.perf_counter()

    w_ff25 = build_5area_weights(OGLO5_DEV_SEEDS_8, ff_fef_pfc_scale=2.5)
    w_base = build_5area_weights(OGLO5_DEV_SEEDS_8)  # FF_SCALES_5[3] = 2.8

    arms_out: dict[str, Any] = {}
    arms_out["A5_S1_A1_M1_FF2p5"] = run_oglo_5area_arm(
        "A5_M1_S3C_1p00Hz", OGLO5_DEV_SEEDS_8, w_ff25,
        slot_dur_s=0.50, iti_s=2.0, arm_label_override="A5_S1_A1_M1_FF2p5",
    )
    arms_out["A5_S1_A2_M0_FF2p5"] = run_oglo_5area_arm(
        "A5_M0_SensoryGated", OGLO5_DEV_SEEDS_8, w_ff25,
        slot_dur_s=0.50, iti_s=2.0, arm_label_override="A5_S1_A2_M0_FF2p5",
    )
    arms_out["A5_S1_A3_M1_INH1p40"] = run_oglo_5area_arm(
        "A5_M1_S3C_1p00Hz", OGLO5_DEV_SEEDS_8, w_base,
        slot_dur_s=0.50, iti_s=2.0, inh_scale_pfc=1.40,
        arm_label_override="A5_S1_A3_M1_INH1p40",
    )
    arms_out["A5_S1_A4_M1_FF2p5_SOA800ms"] = run_oglo_5area_arm(
        "A5_M1_S3C_1p00Hz", OGLO5_DEV_SEEDS_8, w_ff25,
        slot_dur_s=0.40, iti_s=2.0, freq_hz_override=1.00,
        arm_label_override="A5_S1_A4_M1_FF2p5_SOA800ms",
    )

    def _pc(a: str, b: str, getter, label: str) -> dict[str, Any]:
        return paired_contrast(getter(arms_out[a]), getter(arms_out[b]), label=label)

    g_sel = lambda d: d["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["per_seed"]
    g_ot_del_pfc = lambda d: d["O_temp_vs_delay_hz"]["PFC"]["per_seed"]
    g_ot_del_fef = lambda d: d["O_temp_vs_delay_hz"]["FEF"]["per_seed"]
    g_oid_pfc = lambda d: d["O_ident_pooled_hz"]["PFC"]["per_seed"]
    g_ot_del_pfc_norm = lambda d: d["normalized_by_p1p4_E"]["PFC"]["O_temp_vs_delay_norm"]["per_seed"]
    g_e_p1p4_pfc = lambda d: d["mean_rates_active_p1p4_hz"]["PFC"]["per_seed"]

    # Primary family strictly capped at m = 6 (6/128 = 0.046875 < 0.05 under Holm at n = 8).
    primary_contrasts = {
        "a1_minus_a2_selectivity": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A2_M0_FF2p5", g_sel, "A1_minus_A2_selectivity"),
        "a1_minus_a2_O_temp_delay_PFC": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A2_M0_FF2p5", g_ot_del_pfc, "A1_minus_A2_O_temp_delay_PFC"),
        "a1_minus_a2_O_ident_pooled_PFC": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A2_M0_FF2p5", g_oid_pfc, "A1_minus_A2_O_ident_pooled_PFC"),
        "a1_minus_a2_O_temp_delay_FEF": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A2_M0_FF2p5", g_ot_del_fef, "A1_minus_A2_O_temp_delay_FEF"),
        "a1_minus_a4_selectivity": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A4_M1_FF2p5_SOA800ms", g_sel, "A1_minus_A4_selectivity"),
        "a1_minus_a4_O_temp_delay_PFC": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A4_M1_FF2p5_SOA800ms", g_ot_del_pfc, "A1_minus_A4_O_temp_delay_PFC"),
    }
    primary_holm = holm_bonferroni_adjust({
        k: float(v["exact_sign_flip_p_two_sided"]) for k, v in primary_contrasts.items()
    })

    secondary_contrasts = {
        "a3_minus_a1_E_p1p4_PFC": _pc("A5_S1_A3_M1_INH1p40", "A5_S1_A1_M1_FF2p5", g_e_p1p4_pfc, "A3_minus_A1_E_p1p4_PFC"),
        "a3_minus_a1_O_temp_delay_PFC_norm": _pc("A5_S1_A3_M1_INH1p40", "A5_S1_A1_M1_FF2p5", g_ot_del_pfc_norm, "A3_minus_A1_O_temp_delay_PFC_norm"),
        "a1_minus_a2_E_p1p4_PFC": _pc("A5_S1_A1_M1_FF2p5", "A5_S1_A2_M0_FF2p5", g_e_p1p4_pfc, "A1_minus_A2_E_p1p4_PFC"),
    }

    a4 = arms_out["A5_S1_A4_M1_FF2p5_SOA800ms"]
    a4_sel = float(a4["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"])
    a4_odel = float(a4["O_temp_vs_delay_hz"]["PFC"]["mean"])
    tempo_falsifier_triggered = bool(a4_sel <= 0.0 and a4_odel <= 0.0)

    payload = {
        "schema": "fixation_oglo_5area_stage1_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE1_V1.md",
        "review_record": "docs/programme/OPUS_ARGUMENT_FIXATION_OGLO_5AREA_STAGE1_2026-12-21.md",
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
        "fb_scales_deferred": True,
        "tempo_falsifier_triggered": tempo_falsifier_triggered,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "spiking_arms": arms_out,
        "primary_contrasts_m6": primary_contrasts,
        "primary_holm_p_sf": primary_holm,
        "secondary_contrasts": secondary_contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote 5-area Stage 1 receipt: {OUT_JSON} (tempo_falsifier_triggered={tempo_falsifier_triggered})", flush=True)


if __name__ == "__main__":
    main()
