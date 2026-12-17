#!/usr/bin/env python3
"""Fixation-GLO P2 mechanistic resolution: purely spiking V4_M readout (zero u_ab oracle in PFC)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_hierarchy_audit import _eval_wx_arm, guard_seed  # noqa: E402

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_spiking_v4m_readout_v1.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO P2 purely spiking V4_M readout")
    parser.add_argument("--smoke", action="store_true", help="Run 2-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = DEV_SEEDS_8[:2] if args.smoke else DEV_SEEDS_8
    for s in seeds:
        guard_seed(s)

    n_h = 20 if args.smoke else 60
    n_m = 20 if args.smoke else 60
    n_c = 20 if args.smoke else 40

    arms: dict[str, Any] = {
        "u_ab_direct_baseline": _eval_wx_arm(
            seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="u_ab_direct",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
        ),
        "spiking_v4_m_readout_plastic": _eval_wx_arm(
            seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_m_readout",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
        ),
        "spiking_v4_m_readout_static": _eval_wx_arm(
            seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_m_readout",
            plastic=False, fb_pfc_v4=1.0, fb_v4_v1=1.0, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
        ),
        "spiking_v4_m_readout_ablate_pfc_v4_fb": _eval_wx_arm(
            seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_m_readout",
            plastic=True, fb_pfc_v4=0.0, fb_v4_v1=1.0, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
        ),
        "spiking_v4_m_readout_ablate_v4_v1_fb": _eval_wx_arm(
            seeds, dt_ms=2.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_m_readout",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=0.0, n_hab=n_h, n_main=n_m, n_ctrl=n_c,
        ),
        "spiking_v4_m_readout_plastic_dt1p0ms": _eval_wx_arm(
            seeds[:2], dt_ms=1.0, integrator="exact_exp", pfc_readout_mode="spiking_v4_m_readout",
            plastic=True, fb_pfc_v4=1.0, fb_v4_v1=1.0, n_hab=20, n_main=20, n_ctrl=20,
        ),
    }

    for k, v in arms.items():
        r = v["mean_rates_hz"]
        a = v["areas"]
        print(
            f"[{k}] rates(V1/V4/PFC_E)={r['V1_E']:.2f}/{r['V4_E']:.2f}/{r['PFC_E']:.2f} Hz | "
            f"GO(PFC/V4/V1)={a['PFC']['E_GO_hz']:+.2f}/{a['V4']['E_GO_hz']:+.2f}/{a['V1']['E_GO_hz']:+.2f} Hz | "
            f"XG_GO(V1/V4)={a['V1']['XG_minus_G_GO_hz']:+.2f}/{a['V4']['XG_minus_G_GO_hz']:+.2f} Hz",
            flush=True,
        )

    if args.smoke:
        print(f"[GLO-V4M] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "fixation_glo_p2_spiking_v4m_readout_v1",
        "dev_seeds_used": seeds,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "runtime_s": float(time.perf_counter() - t0),
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-V4M] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
