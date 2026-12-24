"""Run Autonomous Discovery Contest 3B: Extended Multi-Receptor Pharmacology & Ketamine Inverted-U v2."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.contest3b_pharm_v2 import (
    CONTEST3B_HIDDEN_HI,
    CONTEST3B_HIDDEN_LO,
    CONTEST3B_PUBLIC_SEEDS,
    FROZEN_GATES_V2,
    PharmContestV2Candidate,
    derive_c3b_hidden_seeds,
    evaluate_pharm_v2_candidate,
)
from jomission.integrated.contest_harness import append_contest_ledger
from jomission.integrated.receptors_v2 import ALL_RECEPTOR_CONSTRUCTORS_V2, simulate_pkpd_bolus_infusion_trajectory

LEDGER_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "contest3b_pharm_ledger.jsonl"
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jdna_contest3b_pharm_v2.json"


def build_candidates() -> list[PharmContestV2Candidate]:
    return [
        PharmContestV2Candidate(
            name="P0_C3V1_Carryover_Ctrl",
            parent="root",
            notes="Contest 3 v1 P3 carryover control (no PV saturation, expected Ketamine turnover miss).",
            genome={
                "g_tc_ctx": 0.45,
                "k_epv": 0.72,
                "k_nmda_ee": 1.95,
                "k_nmda_epv": 4.60,
                "tonic_e": 13.8,
                "tonic_pv": 2.0,
                "w_pve": 1.35,
                "g_apical_e": 1.0,
                "g_girk_scale": 0.25,
                "pv_sat": 0.0,
            },
        ),
        PharmContestV2Candidate(
            name="P1_HighEE_NMDA_NoSat",
            parent="P0_C3V1_Carryover_Ctrl",
            notes="Boosted pyramidal dendritic/recurrent NMDA drive without PV saturation.",
            genome={
                "g_tc_ctx": 0.35,
                "k_epv": 0.72,
                "k_nmda_ee": 3.40,
                "k_nmda_epv": 4.40,
                "tonic_e": 11.2,
                "tonic_pv": 2.0,
                "w_pve": 1.35,
                "g_apical_e": 1.1,
                "g_girk_scale": 0.35,
                "pv_sat": 0.0,
            },
        ),
        PharmContestV2Candidate(
            name="P2_HighEE_WarmBase",
            parent="P1_HighEE_NMDA_NoSat",
            notes="Warmer baseline around P1 basin for wider calm/Propofol/Ketamine margins.",
            genome={
                "g_tc_ctx": 0.35,
                "k_epv": 0.72,
                "k_nmda_ee": 3.60,
                "k_nmda_epv": 4.60,
                "tonic_e": 12.0,
                "tonic_pv": 2.0,
                "w_pve": 1.40,
                "g_apical_e": 1.1,
                "g_girk_scale": 0.35,
                "pv_sat": 0.0,
            },
        ),
        PharmContestV2Candidate(
            name="P3_HighEE_StrongApical",
            parent="P2_HighEE_WarmBase",
            notes="Stronger pyramidal dendritic NMDA & apical coupling.",
            genome={
                "g_tc_ctx": 0.35,
                "k_epv": 0.74,
                "k_nmda_ee": 3.80,
                "k_nmda_epv": 4.80,
                "tonic_e": 11.6,
                "tonic_pv": 2.0,
                "w_pve": 1.42,
                "g_apical_e": 1.15,
                "g_girk_scale": 0.40,
                "pv_sat": 0.0,
            },
        ),
        PharmContestV2Candidate(
            name="P4_HighEE_Balanced_TCRE",
            parent="P2_HighEE_WarmBase",
            notes="Balanced TC-RE coupling with strong E->E NMDA turnover.",
            genome={
                "g_tc_ctx": 0.40,
                "k_epv": 0.72,
                "k_nmda_ee": 3.50,
                "k_nmda_epv": 4.50,
                "tonic_e": 12.2,
                "tonic_pv": 2.0,
                "w_pve": 1.38,
                "g_apical_e": 1.1,
                "g_girk_scale": 0.35,
                "pv_sat": 0.0,
            },
        ),
        PharmContestV2Candidate(
            name="P5_Compact_HighEE",
            parent="P1_HighEE_NMDA_NoSat",
            notes="Compact minimal-byte genome in the P1 inverted-U basin.",
            genome={
                "k_epv": 0.72,
                "k_nmda_ee": 3.50,
                "k_nmda_epv": 4.50,
                "tonic_e": 11.8,
                "tonic_pv": 2.0,
                "w_pve": 1.38,
                "g_girk_scale": 0.35,
            },
        ),
    ]


def main() -> None:
    t0 = time.perf_counter()
    cands = build_candidates()
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    public_results = []
    ledger_entries = []
    for idx, cand in enumerate(cands):
        res = evaluate_pharm_v2_candidate(cand, CONTEST3B_PUBLIC_SEEDS)
        res["submission_idx"] = idx
        public_results.append(res)
        entry = {
            "round": "public",
            "submission_idx": idx,
            "name": cand.name,
            "structural_bytes": res["structural_bytes"],
            "n_numeric_constants": res["n_numeric_constants"],
            "passed": res["passed"],
            "de_prop": round(res["delta_e_prop_hz"], 3),
            "de_ket_sub": round(res["delta_e_ket_sub_hz"], 3),
            "de_ket_anes": round(res["delta_e_ket_anes_hz"], 3),
            "ket_gap": round(res["ket_inverted_u_gap_hz"], 3),
            "de_5ht2a": round(res["delta_e_5ht2a_hz"], 3),
            "de_5ht1a": round(res["delta_e_5ht1a_hz"], 3),
            "de_gabab": round(res["delta_e_gabab_hz"], 3),
            "de_ampakine": round(res["delta_e_ampakine_hz"], 3),
            "genome": cand.genome,
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"], r["submission_idx"]),
    )
    hidden_seeds = derive_c3b_hidden_seeds(
        ledger_entries,
        n_hidden=7,
        lo=CONTEST3B_HIDDEN_LO,
        hi=CONTEST3B_HIDDEN_HI,
    )

    cand_map = {c.name: c for c in cands}
    hidden_results = []
    if passing:
        top = passing[0]
        hres = evaluate_pharm_v2_candidate(cand_map[top["name"]], hidden_seeds)
        hidden_results.append(hres)
        append_contest_ledger(
            LEDGER_PATH,
            {
                "round": "hidden",
                "name": top["name"],
                "passed": hres["passed"],
                "de_prop": round(hres["delta_e_prop_hz"], 3),
                "de_ket_sub": round(hres["delta_e_ket_sub_hz"], 3),
                "de_ket_anes": round(hres["delta_e_ket_anes_hz"], 3),
                "ket_gap": round(hres["ket_inverted_u_gap_hz"], 3),
                "de_5ht2a": round(hres["delta_e_5ht2a_hz"], 3),
                "de_5ht1a": round(hres["delta_e_5ht1a_hz"], 3),
                "de_gabab": round(hres["delta_e_gabab_hz"], 3),
                "de_ampakine": round(hres["delta_e_ampakine_hz"], 3),
            },
        )

    hidden_winners = sorted(
        [h for h in hidden_results if h["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"]),
    )
    winner = hidden_winners[0]["name"] if hidden_winners else None

    pk_demo = simulate_pkpd_bolus_infusion_trajectory()
    out = {
        "schema": "jdna_contest3b_pharm_v2",
        "empirical_omission_data_accessed": False,
        "frozen_gates": FROZEN_GATES_V2,
        "receptor_constructors_count": len(ALL_RECEPTOR_CONSTRUCTORS_V2),
        "receptor_constructors": list(ALL_RECEPTOR_CONSTRUCTORS_V2.keys()),
        "public_seeds": list(CONTEST3B_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "pk_bolus_infusion_summary": {
            "total_input_mass": pk_demo["total_input_mass"],
            "final_retained_mass": pk_demo["final_retained_mass"],
            "final_eliminated_mass": pk_demo["final_eliminated_mass"],
            "relative_mass_balance_error": pk_demo["relative_mass_balance_error"],
            "peak_time_s": pk_demo["peak_time_s"],
            "peak_c_effect": pk_demo["peak_c_effect"],
            "final_c_effect": pk_demo["final_c_effect"],
            "passed": pk_demo["passed"],
        },
        "public_results": public_results,
        "top_public_candidate": passing[0]["name"] if passing else None,
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(
        f"CONTEST3B_DONE elapsed={out['elapsed_s']:.2f}s "
        f"top_public={out['top_public_candidate']} winner={winner} "
        f"pk_rel_err={pk_demo['relative_mass_balance_error']:.2e}"
    )
    for r in public_results:
        failed_gates = [k for k, v in r["gates"].items() if not v]
        print(
            f"  [PUB] {r['name']} ({r['structural_bytes']}B): E={r['baseline_e_hz']:.2f} PV={r['baseline_pv_hz']:.2f} "
            f"dProp={r['delta_e_prop_hz']:+.2f} dKetSub={r['delta_e_ket_sub_hz']:+.2f} dKetAnes={r['delta_e_ket_anes_hz']:+.2f} "
            f"gap={r['ket_inverted_u_gap_hz']:+.2f} gSub={r['lfp_gamma_ket_sub_V2']:.2e} gAnes={r['lfp_gamma_ket_anes_V2']:.2e} "
            f"dACh={r['delta_e_ach_hz']:+.2f} d5HT2A={r['delta_e_5ht2a_hz']:+.2f} d5HT1A={r['delta_e_5ht1a_hz']:+.2f} "
            f"dGABAB={r['delta_e_gabab_hz']:+.2f} dAMPA={r['delta_e_ampakine_hz']:+.2f} "
            f"pass={r['passed']} fail={failed_gates}"
        )
    for h in hidden_results:
        failed_gates = [k for k, v in h["gates"].items() if not v]
        print(
            f"  [HID] {h['name']} ({h['structural_bytes']}B): E={h['baseline_e_hz']:.2f} PV={h['baseline_pv_hz']:.2f} "
            f"dProp={h['delta_e_prop_hz']:+.2f} dKetSub={h['delta_e_ket_sub_hz']:+.2f} dKetAnes={h['delta_e_ket_anes_hz']:+.2f} "
            f"gap={h['ket_inverted_u_gap_hz']:+.2f} gSub={h['lfp_gamma_ket_sub_V2']:.2e} gAnes={h['lfp_gamma_ket_anes_V2']:.2e} "
            f"dACh={h['delta_e_ach_hz']:+.2f} d5HT2A={h['delta_e_5ht2a_hz']:+.2f} d5HT1A={h['delta_e_5ht1a_hz']:+.2f} "
            f"dGABAB={h['delta_e_gabab_hz']:+.2f} dAMPA={h['delta_e_ampakine_hz']:+.2f} "
            f"pass={h['passed']} fail={failed_gates}"
        )


if __name__ == "__main__":
    main()
