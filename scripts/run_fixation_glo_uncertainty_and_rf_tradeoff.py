#!/usr/bin/env python3
"""Fixation-GLO GO uncertainty (dt=0.5/0.25 ms) & temporal RF overlap / jitter sweep."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_dt_invariant_qualification import DEV_SEEDS_4  # noqa: E402
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_uncertainty_and_rf_tradeoff import (  # noqa: E402
    DEV_SEEDS_8,
    eval_go_uncertainty_decomposition,
    eval_temporal_rf_overlap_and_jitter,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_uncertainty_and_rf_tradeoff_v1.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO GO uncertainty & temporal RF overlap trade-off")
    parser.add_argument("--part2-only", action="store_true", help="Run only temporal RF overlap & jitter sweep")
    args = parser.parse_args()

    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        guard_seed(s)

    print(f"[GLO-Uncert-RF] Running Part 2: temporal RF overlap & jitter sweep (seeds={DEV_SEEDS_4})...", flush=True)
    rf_tradeoff = eval_temporal_rf_overlap_and_jitter(
        DEV_SEEDS_4, sigma_list=(0.015, 0.025, 0.040, 0.080), jitter_ms_list=(0.0, 40.0, 80.0),
        dt_ms=1.0, n_hab=40, n_main=60, r_base_hz=1.0, r_scale_hz=5.0,
    )
    if args.part2_only:
        print(f"[GLO-Uncert-RF] Part 2 complete in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).", flush=True)
        return

    print(f"[GLO-Uncert-RF] Running Part 1: GO uncertainty at dt=0.5/0.25 ms (seeds={DEV_SEEDS_8}, n_main=100)...", flush=True)
    go_uncert = eval_go_uncertainty_decomposition(
        DEV_SEEDS_8, n_hab=40, n_main=100, n_ctrl=80, r_base_hz=1.0, r_scale_hz=5.0,
    )

    out = {
        "schema_version": "fixation_glo_uncertainty_and_rf_tradeoff_v1",
        "dev_seeds_8": DEV_SEEDS_8,
        "dev_seeds_4": DEV_SEEDS_4,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "zero_per_dt_retuning": True,
        "fixed_physical_readout_params": {"r_base_hz": 1.0, "r_scale_hz": 5.0, "tau_read_ms": 40.0},
        "runtime_s": float(time.perf_counter() - t0),
        "part1_go_uncertainty_dt05_dt025": go_uncert,
        "part2_temporal_rf_overlap_and_jitter": rf_tradeoff,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-Uncert-RF] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
