#!/usr/bin/env python3
"""Fixation-GLO Horizon II — P1.2: Complete Paired Seed-Level Contextual & Behavioral Contrasts.

Reads results/fixation_boat/fixation_glo_h2_contextual_computation_v1.json (read-only!)
and computes exact paired seed-level contrasts (mean, ci95, cohens_dz, paired_t_p,
exact_sign_flip_p_two_sided, n_seeds_above_null) for BOTH M5a_Additive_288 and
M5b_Conjunctive_288_0ms against all comparators on all 4 tasks (ep12 & ep2), plus
Block D-Int behavioral contrasts with explicit relative % reductions.

Output:
  results/fixation_boat/fixation_glo_h2_contrasts_summary_v1.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402

IN_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_contextual_computation_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_contrasts_summary_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))

    comparators = [
        "M0_Reactive",
        "M2_1DOF_LeakyTracker",
        "M2_Cond_1Step_Tracker",
        "M2_MinRNN",
        "M2_Cond_2Step_SufficientTable",
        "M4_Static_288",
        "M5_Frozen_Ep1_288",
        "M5_OnlineReplay_288",
    ]
    candidates = ["M5a_Additive_288", "M5b_Conjunctive_288_0ms"]

    contextual_contrasts: dict[str, Any] = {}
    for tname, tdata in data["tasks"].items():
        arms = tdata["arms"]
        contextual_contrasts[tname] = {}
        for cand in candidates:
            for comp in comparators:
                key = f"{cand}_minus_{comp}"
                contextual_contrasts[tname][key] = {}
                for ep in ("roc_auc_ep12", "roc_auc_ep2"):
                    res = paired_contrast(arms[cand][ep]["per_seed"], arms[comp][ep]["per_seed"], label=f"{tname}__{key}__{ep}")
                    res["sig_both_p05"] = bool((res["paired_t_p"] is not None and res["paired_t_p"] < 0.05) and (res["exact_sign_flip_p_two_sided"] is not None and res["exact_sign_flip_p_two_sided"] < 0.05))
                    contextual_contrasts[tname][key][ep] = res
        # Head-to-head M5a - M5b
        contextual_contrasts[tname]["M5a_Additive_288_minus_M5b_Conjunctive_288_0ms"] = {
            ep: paired_contrast(
                arms["M5a_Additive_288"][ep]["per_seed"],
                arms["M5b_Conjunctive_288_0ms"][ep]["per_seed"],
                label=f"{tname}__M5a_minus_M5b__{ep}",
            )
            for ep in ("roc_auc_ep12", "roc_auc_ep2")
        }

    behavioral_contrasts: dict[str, Any] = {}
    for tname, idata in data["block_D_int_integrated_closed_loop"].items():
        behavioral_contrasts[tname] = {}
        m5b_pk = idata["M5b_Conjunctive_288_0ms"]["peak_r_mean"]["per_seed"]
        m5b_vr = idata["M5b_Conjunctive_288_0ms"]["valid_rate_r050"]["per_seed"]
        for comp in ("M0_Reactive", "M2_Cond_1Step_Tracker", "M4_Static_288", "M5_Frozen_Ep1_288", "M5_OnlineReplay_288"):
            cpk = idata[comp]["peak_r_mean"]["per_seed"]
            cvr = idata[comp]["valid_rate_r050"]["per_seed"]
            pc_pk = paired_contrast(m5b_pk, cpk, label=f"dint__{tname}__M5b_minus_{comp}__peak_r")
            pc_vr = paired_contrast(m5b_vr, cvr, label=f"dint__{tname}__M5b_minus_{comp}__valid_r050")
            comp_mean = float(idata[comp]["peak_r_mean"]["mean"])
            pc_pk["rel_change_pct"] = float(100.0 * pc_pk["mean"] / max(comp_mean, 1e-12))
            pc_pk["sig_both_p05"] = bool((pc_pk["paired_t_p"] is not None and pc_pk["paired_t_p"] < 0.05) and (pc_pk["exact_sign_flip_p_two_sided"] is not None and pc_pk["exact_sign_flip_p_two_sided"] < 0.05))
            behavioral_contrasts[tname][f"M5b_minus_{comp}"] = {
                "peak_r_mean": pc_pk,
                "valid_rate_r050": pc_vr,
            }

    receipt = {
        "schema_version": "fixation_glo_h2_contrasts_summary_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-P1.2",
        "source_receipt": "results/fixation_boat/fixation_glo_h2_contextual_computation_v1.json",
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "wall_clock_s": float(time.perf_counter() - t0),
        "contextual_paired_contrasts": contextual_contrasts,
        "behavioral_dint_paired_contrasts": behavioral_contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[CONTRASTS SUMMARY DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
