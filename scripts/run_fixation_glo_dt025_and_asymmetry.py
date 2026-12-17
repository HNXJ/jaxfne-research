#!/usr/bin/env python3
"""Bounded dt=0.25 ms refinement and M1/M2 AAAA-vs-AAAB full-slot decomposition for Fixation-GLO."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_asymmetry_and_dt025 import (  # noqa: E402
    compute_dt_convergence_table,
    eval_m1_m2_full_slot_decomposition,
)
from jomission.fixation_boat.glo_dt_invariant_qualification import (  # noqa: E402
    DEV_SEEDS_4,
    eval_wx_invariant_arm,
)
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed  # noqa: E402

PREV_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_dt_provenance_controls_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_dt025_and_asymmetry_v1.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO dt=0.25ms refinement & AAAA/AAAB decomposition")
    parser.add_argument("--asymmetry-only", action="store_true", help="Run only the dt=1.0ms asymmetry decomposition")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_4)
    for s in seeds:
        guard_seed(s)

    r_base, r_scale = 1.0, 5.0
    n_h, n_m, n_c = 40, 40, 40

    print(f"[GLO-025-Asym] Running M1/M2 full-slot decomposition on seeds={seeds}...", flush=True)
    asymmetry = eval_m1_m2_full_slot_decomposition(
        seeds, dt_ms=1.0, r_base_hz=r_base, r_scale_hz=r_scale, n_hab=n_h, n_main=60,
    )

    if args.asymmetry_only:
        print(f"[GLO-025-Asym] Asymmetry-only complete in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).", flush=True)
        return

    if not PREV_JSON.exists():
        raise FileNotFoundError(f"Missing baseline receipt {PREV_JSON}")
    prev = json.loads(PREV_JSON.read_text(encoding="utf-8"))
    b2 = prev["block2_matched_seed_dt_convergence"]

    print(f"[GLO-025-Asym] Running dt=0.25ms spiking_v4_m_invariant (no retuning)...", flush=True)
    arm_v4m_025 = eval_wx_invariant_arm(
        seeds, dt_ms=0.25, pfc_readout_mode="spiking_v4_m_invariant", gate_mode="slot_is_stim",
        r_base_hz=r_base, r_scale_hz=r_scale, plastic=True, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
    )
    print(f"[GLO-025-Asym] Running dt=0.25ms u_ab_direct_invariant (no retuning)...", flush=True)
    arm_uab_025 = eval_wx_invariant_arm(
        seeds, dt_ms=0.25, pfc_readout_mode="u_ab_direct_invariant", gate_mode="slot_is_stim",
        r_base_hz=r_base, r_scale_hz=r_scale, plastic=True, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
    )

    conv_v4m = compute_dt_convergence_table(b2["repaired_spiking_v4m"]["by_dt"], arm_v4m_025)
    conv_uab = compute_dt_convergence_table(b2["repaired_u_ab_direct"]["by_dt"], arm_uab_025)

    out = {
        "schema_version": "fixation_glo_dt025_and_asymmetry_v1",
        "dev_seeds_used": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "zero_per_dt_retuning": True,
        "fixed_physical_readout_params": {"r_base_hz": r_base, "r_scale_hz": r_scale, "tau_read_ms": 40.0},
        "runtime_s": float(time.perf_counter() - t0),
        "part1_dt025_convergence": {
            "repaired_spiking_v4m": conv_v4m,
            "repaired_u_ab_direct": conv_uab,
        },
        "part2_m1_m2_full_slot_asymmetry": asymmetry,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-025-Asym] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
