#!/usr/bin/env python3
"""CLI runner for prospective LANSA-SCZ SCZ-P0 to SCZ-P2 analytical pipeline.

Requires the human-downloaded Mulvey et al. (2025, PMC12154732) supplementary
workbook at data/external/mulvey2025/media-2.xlsx (automated fetch is blocked
by a Google reCAPTCHA gate on PMC). Never fabricates Mulvey data.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.lansa_scz import (  # noqa: E402
    DEFAULT_XLSX_PATH,
    POP_NAMES_12,
    VALID_CONSTRUCTS,
    evaluate_pfc_scz_arms,
    fit_hierarchical_lrr,
    load_mulvey_spreadsheet,
    load_pfc_healthy_reference,
    parse_mulvey_records,
    propagate_scz_uncertainty,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LANSA-SCZ SCZ-P0..P2 analytical pipeline.")
    parser.add_argument("--xlsx", type=pathlib.Path, default=DEFAULT_XLSX_PATH, help="Path to Mulvey et al. media-2.xlsx")
    parser.add_argument(
        "--construct",
        choices=VALID_CONSTRUCTS,
        default="cell_density",
        help="Biological construct to extract (enforces strict construct separation)",
    )
    parser.add_argument("--n-draws", type=int, default=100, help="Monte Carlo draws for uncertainty propagation")
    parser.add_argument("--seed", type=int, default=20261216, help="PRNG seed for uncertainty propagation")
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=ROOT / "results" / "lansa_scz" / "lansa_scz_p0_p2_v1.json",
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    try:
        wb = load_mulvey_spreadsheet(args.xlsx)
    except FileNotFoundError as exc:
        print(f"BLOCKED (missing Mulvey workbook): {exc}", file=sys.stderr)
        return 2

    records = parse_mulvey_records(wb, construct=args.construct)
    grouped: dict[str, list] = {}
    for rec in records:
        pop_key = f"{rec.layer}_{rec.cell_type}"
        grouped.setdefault(pop_key, []).append(rec)

    meta_by_pop = {pop: fit_hierarchical_lrr(recs) for pop, recs in sorted(grouped.items())}
    d_by_pop = {p: (meta_by_pop[p]["ratio"] if p in meta_by_pop else 1.0) for p in POP_NAMES_12}
    lrr_by_pop = {
        p: ((meta_by_pop[p]["pooled_lrr"], meta_by_pop[p]["se"]) if p in meta_by_pop else (0.0, 0.0))
        for p in POP_NAMES_12
    }
    s_by_pop = {p: 1.0 for p in POP_NAMES_12}
    s_bounds = {p: (1.0, 1.0) for p in POP_NAMES_12}

    ref_bundle = load_pfc_healthy_reference()
    arms_by_mode = {}
    uncertainty_by_mode = {}
    for mode in ("proportional", "compensated"):
        arms_by_mode[mode] = evaluate_pfc_scz_arms(
            d_by_pop,
            s_by_pop,
            degree_mode=mode,
            ref_bundle=ref_bundle,
        )
        uncertainty_by_mode[mode] = propagate_scz_uncertainty(
            lrr_by_pop,
            s_bounds,
            n_draws=args.n_draws,
            seed=args.seed,
            degree_mode=mode,
            ref_bundle=ref_bundle,
        )

    out = {
        "schema_version": "lansa_scz.p0_p2.v1",
        "construct": args.construct,
        "workbook_provenance": {
            "path": wb["path"],
            "sha256": wb["sha256"],
            "bytes": wb["bytes"],
            "sheet_names": wb["sheet_names"],
        },
        "n_parsed_records": len(records),
        "meta_analysis": meta_by_pop,
        "d_by_pop": d_by_pop,
        "arms_by_degree_mode": arms_by_mode,
        "uncertainty_by_degree_mode": uncertainty_by_mode,
        "healthy_pfc_baseline": arms_by_mode["proportional"]["arms"]["Healthy"]["scores"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
