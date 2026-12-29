"""Runner for Lite R6 Fundaid Phase 0 (Full Hybrid) + Phase 1 (LOO) on [14381..14388].

Author: HN
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r6_fundaid import (
    FUNDAID_DIAG_SEEDS_8,
    FundaidConfig,
    run_fundaid_ladder,
)


def main() -> int:
    points = [
        ("BASE_0000", FundaidConfig(0.0, 0.0, 0.0, 0.0)),
        ("P0_HYBRID_1111", FundaidConfig(1.0, 1.0, 1.0, 1.0)),
        ("P1_NO_GAZE_0111", FundaidConfig(0.0, 1.0, 1.0, 1.0)),
        ("P1_NO_MEM_1011", FundaidConfig(1.0, 0.0, 1.0, 1.0)),
        ("P1_NO_MOD_1101", FundaidConfig(1.0, 1.0, 0.0, 1.0)),
        ("P1_NO_STD_1110", FundaidConfig(1.0, 1.0, 1.0, 0.0)),
    ]
    out_path = ROOT / "works/fixation-oglo/data/techtree_lite_r6_fundaid_ladder_v1.json"
    receipt = run_fundaid_ladder(
        points,
        seeds=FUNDAID_DIAG_SEEDS_8,
        receipt_path=out_path,
        max_workers=int(os.environ.get("FUNDAID_WORKERS", "8")),
    )
    print(f"Fundaid Phase 0+1 finished in {receipt['elapsed_s']:.1f}s -> {out_path}\n")
    for p in receipt["points"]:
        c = p["contrasts"]
        print(
            f"{p['tag']:16s} | done={p['n_done']}/{p['n_total']} ab={p['total_aborts']} r50={p['max_r50']:.3f} "
            f"| NS_yh={p['nostim_yh_max_ev']:.3f} e_sum(AB/AA/AC)={p['aaab_e_sum_ev']:.3f}/{p['aaaa_e_sum_ev']:.3f}/{p['aaac_e_sum_ev']:.3f}"
        )
        print(
            f"  LO={c['expch_lo_v1_ch']['mean']:+.2f}(p={c['expch_lo_v1_ch']['p_sf']:.3f}) "
            f"abl={c['expch_lo_sstd_abl']['mean']:+.2f}(p={c['expch_lo_sstd_abl']['p_sf']:.3f}) "
            f"SSA={c['pure_ssa_v1_ch']['mean']:+.2f}(p={c['pure_ssa_v1_ch']['p_sf']:.3f}) "
            f"Tsel={c['t_selectivity']['mean']:+.3f}(p={c['t_selectivity']['p_sf']:.4f}) "
            f"Rep={c['rep_go_pfc']['mean']:+.2f}(p={c['rep_go_pfc']['p_sf']:.3f},abl={c['rep_go_ctx_abl']['mean']:+.2f}) "
            f"Nov={c['nov_go_pfc']['mean']:+.2f}(p={c['nov_go_pfc']['p_sf']:.3f},abl={c['nov_go_ctx_abl']['mean']:+.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
