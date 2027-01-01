#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 5 (fixation oglo)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.harness.compile_cache import enable_xla_cache  # noqa: E402
from jomission.omission_techtree.large_r5_oglo import (  # noqa: E402
    LARGE_R5_DEV_SEEDS_20,
    LARGE_R5_PARAMS,
    run_large_r5_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R5 fixation OGLO qualification.")
    parser.add_argument("--owner-authorized-large-r5", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--n-dt005-seeds", type=int, default=6)
    parser.add_argument("--out-json", type=Path, default=DATA_DIR / "techtree_large_r5_oglo_v1.json")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    enable_xla_cache()
    res = run_large_r5_qualification(
        seeds=LARGE_R5_DEV_SEEDS_20,
        params=LARGE_R5_PARAMS,
        fig_dir=args.fig_dir,
        out_json=args.out_json,
        owner_authorized_large_r5=args.owner_authorized_large_r5,
        max_workers=args.max_workers,
        n_dt005_seeds=args.n_dt005_seeds,
        fig_prefix="large_r5",
        parent_commit="410923ee",
        schema_name="techtree_large_r5_oglo_v1",
    )
    c = res["contrasts"]
    print(
        f"LARGE_R5_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"aborts={res['total_aborts']} leak={res['max_pre_p4_leak_hz']:.6f} "
        f"cache={res['xla_cache_enabled']} om_lag={res['params']['om_lag_steps']} "
        f"pt_AO={res['conditions']['AAAA_omit']['p_temp_om_mean']['mean']:.4f} "
        f"pt_BO={res['conditions']['AAAB_omit']['p_temp_om_mean']['mean']:.4f} "
        f"pt_NS={res['conditions']['NoStim']['p_temp_om_mean']['mean']:.4f} "
        f"AO_NS={c['pfc_aaaa_omit_minus_nostim']['diff']['mean']:.3f} "
        f"BO_NS={c['pfc_aaab_omit_minus_nostim']['diff']['mean']:.3f} "
        f"flip={c['id_flip_aaaa_minus_aaab']['diff']['mean']:.3f} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
