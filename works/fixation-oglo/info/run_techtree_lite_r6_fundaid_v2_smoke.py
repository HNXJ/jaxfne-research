"""Fast 4-seed smoke test for Lite R6 Fundaid v2 (zero-oracle V1(M) readout + bounded F3).

Strict HYBRID_DIAGNOSTIC; seeds [14389..14392] (disjoint from v1 [14381..14388]
and reserved future qualification seeds [14401..14420]).
Author: HN
"""
from __future__ import annotations

import os
from pathlib import Path

from jomission.omission_techtree.lite_r6_fundaid import FundaidConfig, run_fundaid_ladder

OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "techtree_lite_r6_fundaid_v2_smoke.json"
)
SMOKE_SEEDS_4 = [14389, 14390, 14391, 14392]


def main() -> None:
    workers = int(os.environ.get("FUNDAID_WORKERS", "8"))
    v2_kw = dict(
        mem_source="v1m",
        mem_tau_s=0.08,
        mem_base_hz=8.0,
        mem_norm_hz=8.0,
        mod_gain_scale=0.5,
        mod_eneg_scale=1.0,
        std_tone_matched=0.77,
    )
    points = [
        ("V2_BASE_0000", FundaidConfig(**v2_kw)),
        ("V2_MEM_V1M_0100", FundaidConfig(l_mem=1.0, **v2_kw)),
        ("V2_MEM_GAZE_1100", FundaidConfig(l_gaze=1.0, l_mem=1.0, **v2_kw)),
        ("V2_HYB_SAFE_1111", FundaidConfig(l_gaze=1.0, l_mem=1.0, l_mod=1.0, l_std=1.0, **v2_kw)),
    ]
    receipt = run_fundaid_ladder(
        points,
        seeds=SMOKE_SEEDS_4,
        receipt_path=OUT_PATH,
        max_workers=workers,
    )
    print(f"Fundaid v2 smoke finished in {receipt['elapsed_s']:.1f}s -> {OUT_PATH}")
    for pt in receipt["points"]:
        c = pt["contrasts"]
        print(
            f"{pt['tag']:18s} | done={pt['n_done']}/{pt['n_total']} ab={pt['total_aborts']} r50={pt['max_r50']:.3f} | "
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
