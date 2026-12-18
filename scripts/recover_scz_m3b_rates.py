#!/usr/bin/env python3
"""Recover exact 5-seed realized firing rates for SCZ-M3b from archived seed checkpoints.

Reads untouched checkpoints /home/hamm/.cache/claude-tmp/jomission_scz_m3b/seed_1001..1005.json,
verifies exact parity with results/lansa_scz/scz_m3b_density_factorial_v1.json, and writes
results/lansa_scz/scz_m3b_rates_recovery_v1.json.
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_scz_m3b")
M3B_JSON = ROOT / "results" / "lansa_scz" / "scz_m3b_density_factorial_v1.json"
OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m3b_rates_recovery_v1.json"

SEEDS = [1001, 1002, 1003, 1004, 1005]
ARMS = ["D1_G1_Healthy", "D1_G05_EfficacyLoss", "D05_G1_UncompLoss", "D05_G2_CompLoss"]


def main() -> None:
    m3b = json.loads(M3B_JSON.read_text())
    ckpts = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text()) for s in SEEDS]

    # Verify exact parity of r_gm40 between checkpoints and archived M3b JSON
    max_parity_err = 0.0
    for arm in ARMS:
        m3b_vals = m3b["summary"][arm]["StimDC"]["r_gm40"]["per_seed"]
        ckpt_vals = [c["arms"][arm]["StimDC"]["r_gm40"] for c in ckpts]
        for a, b in zip(m3b_vals, ckpt_vals):
            max_parity_err = max(max_parity_err, abs(a - b))
    if max_parity_err > 1e-12:
        raise RuntimeError(f"M3b checkpoint parity mismatch: {max_parity_err}")

    rates_summary: dict = {}
    for arm in ARMS:
        rates_summary[arm] = {}
        for state in ("Spont", "StimDC"):
            pops = list(ckpts[0]["arms"][arm][state]["rates_hz"].keys())
            rates_summary[arm][state] = {}
            for pop in pops:
                vals = [float(c["arms"][arm][state]["rates_hz"][pop]) for c in ckpts]
                arr = np.asarray(vals, dtype=np.float64)
                rates_summary[arm][state][pop] = {
                    "mean": float(np.mean(arr)),
                    "sem": float(np.std(arr, ddof=1) / math.sqrt(arr.size)),
                    "per_seed": vals,
                }

    # Compute max % deviation of S_E and S_PV from Healthy in Spont and StimDC
    dev_summary: dict = {}
    for state in ("Spont", "StimDC"):
        dev_summary[state] = {}
        h_se = rates_summary["D1_G1_Healthy"][state]["S_E"]["mean"]
        h_pv = rates_summary["D1_G1_Healthy"][state]["S_PV"]["mean"]
        for arm in ARMS:
            a_se = rates_summary[arm][state]["S_E"]["mean"]
            a_pv = rates_summary[arm][state]["S_PV"]["mean"]
            dev_summary[state][arm] = {
                "S_E_hz": a_se,
                "S_E_pct_vs_healthy": float(100.0 * (a_se - h_se) / h_se),
                "S_PV_hz": a_pv,
                "S_PV_pct_vs_healthy": float(100.0 * (a_pv - h_pv) / h_pv),
            }

    payload = {
        "study": "SCZ-M3b-Rates-Recovery",
        "source_checkpoints": str(CKPT_DIR),
        "seeds": SEEDS,
        "max_r_gm40_parity_err": float(max_parity_err),
        "rates_summary": rates_summary,
        "rate_match_deviations": dev_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    for state in ("Spont", "StimDC"):
        print(f"[M3b Rates {state}] parity={max_parity_err:.1e}")
        for arm in ARMS:
            d = dev_summary[state][arm]
            print(f"  {arm:22s}: S_E={d['S_E_hz']:.2f}Hz ({d['S_E_pct_vs_healthy']:+.1f}%), S_PV={d['S_PV_hz']:.2f}Hz ({d['S_PV_pct_vs_healthy']:+.1f}%)")


if __name__ == "__main__":
    main()
