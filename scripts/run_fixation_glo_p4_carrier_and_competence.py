#!/usr/bin/env python3
"""Run Fixation-GLO P4: Autonomous Spiking Functional Competence & Carrier Dynamics Dissection."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.fixation_boat.glo_p4_carrier_and_competence import eval_p4_carrier_and_competence
from jomission.fixation_boat.glo_uncertainty_and_rf_tradeoff import DEV_SEEDS_8

OUT_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p4_carrier_and_competence_v1.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke test without overwriting canonical receipt.")
    args = parser.parse_args()

    seeds = DEV_SEEDS_8[:2] if args.smoke else list(DEV_SEEDS_8)
    n_trials = 40 if args.smoke else 200
    res = eval_p4_carrier_and_competence(seeds, n_trials_part_a=n_trials)

    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[GLO-P4] Saved canonical receipt -> {OUT_JSON} in {res['runtime_s']:.2f}s")
    else:
        print(f"[GLO-P4] SMOKE PASS (2 seeds) in {res['runtime_s']:.2f}s")

    lad = res["part_a_autonomous_competence"]["ladder"]
    for rname, arms in lad.items():
        print(
            f"  Part A [{rname}]: C2={arms['C2_Causal_Filtered_PD']['valid_rate']['mean']:.3f}, "
            f"C4_Legacy={arms['C4_Legacy_Spiking']['valid_rate']['mean']:.3f}, "
            f"C4a_Sym={arms['C4a_Sym_Spiking']['valid_rate']['mean']:.3f}, "
            f"C4b_Syn={arms['C4b_SynFilter_Spiking']['valid_rate']['mean']:.3f}, "
            f"C4c_Pop20={arms['C4c_Pop20_SynFilter_Spiking']['valid_rate']['mean']:.3f}"
        )
    a22 = res["part_b_carrier_vs_information"]["dose_response"]["p4_22"]
    print(
        f"  Part B [p4=22 ep12]: M0={a22['M0_Reactive_Only']['ep12_valid_rate']['mean']:.3f}, "
        f"M1_Const={a22['M1_Constant_Carrier_NoLearner']['ep12_valid_rate']['mean']:.3f}, "
        f"M2_Leaky={a22['M2_Simple_1DOF_LeakyTracker']['ep12_valid_rate']['mean']:.3f}, "
        f"M4_Static={a22['M4_Static_3Area_PFC']['ep12_valid_rate']['mean']:.3f}, "
        f"M5_A0={a22['M5_Plastic_3Area_PFC_A0_0ms']['ep12_valid_rate']['mean']:.3f}, "
        f"M5a_A1={a22['M5a_Plastic_3Area_PFC_A1_0ms']['ep12_valid_rate']['mean']:.3f}, "
        f"M5a_80ms={a22['M5a_Plastic_3Area_PFC_A1_80ms']['ep12_valid_rate']['mean']:.3f}"
    )


if __name__ == "__main__":
    main()
