"""Phase 2 annealing of the surviving Fundaid platform F2 (l_mem, mem_source='v1m').

Tests g_ctx_pA=240.0 (safe under high-SNR V1(M) readout) across l_mem in {1.0, 0.7, 0.4, 0.2, 0.0}
on seeds [14389..14392]. Strict HYBRID_DIAGNOSTIC; R7 stays LOCKED.
Author: HN
"""
from __future__ import annotations

import os
from pathlib import Path

from jomission.omission_techtree.lite_r6_fundaid import FundaidConfig, run_fundaid_ladder

OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "techtree_lite_r6_fundaid_anneal_v1.json"
)
ANNEAL_SEEDS_4 = [14389, 14390, 14391, 14392]


def main() -> None:
    workers = int(os.environ.get("FUNDAID_WORKERS", "8"))
    kw = dict(mem_source="v1m", mem_tau_s=0.08, mem_base_hz=8.0, mem_norm_hz=8.0)
    points = [
        ("A_MEM_1.00", FundaidConfig(l_mem=1.00, **kw)),
        ("A_MEM_0.70", FundaidConfig(l_mem=0.70, **kw)),
        ("A_MEM_0.40", FundaidConfig(l_mem=0.40, **kw)),
        ("A_MEM_0.20", FundaidConfig(l_mem=0.20, **kw)),
        ("A_MEM_0.00", FundaidConfig(l_mem=0.00, **kw)),
    ]
    receipt = run_fundaid_ladder(
        points,
        seeds=ANNEAL_SEEDS_4,
        receipt_path=OUT_PATH,
        max_workers=workers,
        g_ctx_pA=240.0,
    )
    print(f"Fundaid Phase 2 annealing finished in {receipt['elapsed_s']:.1f}s -> {OUT_PATH}")
    for pt in receipt["points"]:
        c = pt["contrasts"]
        print(
            f"{pt['tag']:12s} | done={pt['n_done']}/{pt['n_total']} ab={pt['total_aborts']} r50={pt['max_r50']:.3f} | "
            f"NS_yh={pt['nostim_yh_max_ev']:.3f} e_sum(AB/AA/AC)={pt['aaab_e_sum_ev']:.3f}/{pt['aaaa_e_sum_ev']:.3f}/{pt['aaac_e_sum_ev']:.3f}\n"
            f"  LO={c['expch_lo_v1_ch']['mean']:+.2f}(p={c['expch_lo_v1_ch']['p_sf']:.3f}) "
            f"abl={c['expch_lo_sstd_abl']['mean']:+.2f} "
            f"SSA={c['pure_ssa_v1_ch']['mean']:+.2f} "
            f"Tsel={c['t_selectivity']['mean']:+.3f} "
            f"Rep={c['rep_go_pfc']['mean']:+.2f}(abl={c['rep_go_ctx_abl']['mean']:+.2f}) "
            f"Nov={c['nov_go_pfc']['mean']:+.2f}(abl={c['nov_go_ctx_abl']['mean']:+.2f})"
        )


if __name__ == "__main__":
    main()
