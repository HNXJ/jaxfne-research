"""Run Autonomous Discovery Contest 3F: 10/10 Live In-Circuit 14-Receptor 4-Seed Generalization."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.contest3f_pharm_v6 import (
    CONTEST3F_HIDDEN_HI,
    CONTEST3F_HIDDEN_LO,
    CONTEST3F_PUBLIC_SEEDS,
    FROZEN_GATES_V6,
    PharmContestV6Candidate,
    derive_c3f_hidden_seeds,
    evaluate_pharm_v6_candidate,
)
from jomission.integrated.contest_harness import append_contest_ledger
from jomission.integrated.receptors_v3 import ALL_RECEPTOR_CONSTRUCTORS_V3, simulate_pkpd_bolus_infusion_trajectory

LEDGER_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "contest3f_pharm_ledger.jsonl"
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jdna_contest3f_pharm_v6.json"


def build_candidates() -> list[PharmContestV6Candidate]:
    return [
        PharmContestV6Candidate(
            name="F0_C3E_E4_Carryover",
            parent="E4_LowPV_HighEE_HCN",
            notes="Contest 3E E4_LowPV_HighEE_HCN carryover control onto fresh 4 public seeds [11401..11404].",
            genome={
                "k_epv": 0.74,
                "k_nmda_ee": 5.10,
                "k_nmda_epv": 3.50,
                "tonic_e": 11.6,
                "tonic_pv": 2.0,
                "w_pve": 1.26,
                "g_girk_scale": 0.12,
                "g_hcn_base": 0.16,
            },
        ),
        PharmContestV6Candidate(
            name="F1_E4Basin_BalPV",
            parent="F0_C3E_E4_Carryover",
            notes="Balanced E4 basin: w_pve=1.32, k_nmda_ee=4.80, k_nmda_epv=3.60, k_epv=0.72, g_tc_ctx=0.35.",
            genome={
                "k_epv": 0.72,
                "k_nmda_ee": 4.80,
                "k_nmda_epv": 3.60,
                "tonic_e": 12.0,
                "tonic_pv": 2.0,
                "w_pve": 1.32,
                "g_girk_scale": 0.11,
                "g_hcn_base": 0.14,
                "g_tc_ctx": 0.35,
            },
        ),
        PharmContestV6Candidate(
            name="F2_E4Basin_HighTC",
            parent="F1_E4Basin_BalPV",
            notes="Stronger TC drive (g_tc_ctx=0.38) and inhibition (w_pve=1.34) with k_nmda_ee=5.00, k_nmda_epv=3.70.",
            genome={
                "k_epv": 0.75,
                "k_nmda_ee": 5.00,
                "k_nmda_epv": 3.70,
                "tonic_e": 11.8,
                "tonic_pv": 2.0,
                "w_pve": 1.34,
                "g_girk_scale": 0.11,
                "g_hcn_base": 0.14,
                "g_tc_ctx": 0.38,
            },
        ),
        PharmContestV6Candidate(
            name="F3_E4Basin_MaxInhEE",
            parent="F2_E4Basin_HighTC",
            notes="Max CB1 disinhibition leverage (w_pve=1.38) paired with max pyramidal NMDA (k_nmda_ee=5.20, k_nmda_epv=3.50).",
            genome={
                "k_epv": 0.76,
                "k_nmda_ee": 5.20,
                "k_nmda_epv": 3.50,
                "tonic_e": 11.6,
                "tonic_pv": 2.0,
                "w_pve": 1.38,
                "g_girk_scale": 0.11,
                "g_hcn_base": 0.14,
                "g_tc_ctx": 0.36,
            },
        ),
        PharmContestV6Candidate(
            name="F4_E4Basin_HighDrive",
            parent="F1_E4Basin_BalPV",
            notes="Higher tonic_e=12.2 and k_epv=0.78 with moderate k_nmda_ee=4.60, k_nmda_epv=3.80, w_pve=1.30, g_tc_ctx=0.32.",
            genome={
                "k_epv": 0.78,
                "k_nmda_ee": 4.60,
                "k_nmda_epv": 3.80,
                "tonic_e": 12.2,
                "tonic_pv": 2.0,
                "w_pve": 1.30,
                "g_girk_scale": 0.11,
                "g_hcn_base": 0.14,
                "g_tc_ctx": 0.32,
            },
        ),
        PharmContestV6Candidate(
            name="F5_E4Basin_LowTC",
            parent="F1_E4Basin_BalPV",
            notes="Lower TC drive (g_tc_ctx=0.30) and tonic_e=11.4 with k_nmda_ee=4.40, k_nmda_epv=4.00, w_pve=1.28.",
            genome={
                "k_epv": 0.74,
                "k_nmda_ee": 4.40,
                "k_nmda_epv": 4.00,
                "tonic_e": 11.4,
                "tonic_pv": 2.0,
                "w_pve": 1.28,
                "g_girk_scale": 0.11,
                "g_hcn_base": 0.14,
                "g_tc_ctx": 0.30,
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
        res = evaluate_pharm_v6_candidate(cand, CONTEST3F_PUBLIC_SEEDS)
        res["submission_idx"] = idx
        public_results.append(res)
        entry = {
            "round": "public",
            "submission_idx": idx,
            "name": cand.name,
            "structural_bytes": res["structural_bytes"],
            "n_numeric_constants": res["n_numeric_constants"],
            "passed": res["passed"],
            "e_base": round(res["baseline_e_hz"], 3),
            "de_prop": round(res["delta_e_prop_hz"], 3),
            "de_ket_sub": round(res["delta_e_ket_sub_hz"], 3),
            "de_ket_anes": round(res["delta_e_ket_anes_hz"], 3),
            "ket_gap": round(res["ket_inverted_u_gap_hz"], 3),
            "e_5ht1a": round(res["e_5ht1a_hz"], 3),
            "de_5ht2a": round(res["delta_e_5ht2a_hz"], 3),
            "de_5ht1a": round(res["delta_e_5ht1a_hz"], 3),
            "de_cb1": round(res["delta_e_cb1_hz"], 3),
            "de_hcn": round(res["delta_e_hcn_hz"], 3),
            "e_ne_opt": round(res["e_ne_opt_hz"], 3),
            "e_ne_exc": round(res["e_ne_excess_hz"], 3),
            "genome": cand.genome,
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"], r["submission_idx"]),
    )
    hidden_seeds = derive_c3f_hidden_seeds(
        ledger_entries,
        n_hidden=7,
        lo=CONTEST3F_HIDDEN_LO,
        hi=CONTEST3F_HIDDEN_HI,
    )

    cand_map = {c.name: c for c in cands}
    hidden_results = []
    if passing:
        top = passing[0]
        hres = evaluate_pharm_v6_candidate(cand_map[top["name"]], hidden_seeds)
        hidden_results.append(hres)
        append_contest_ledger(
            LEDGER_PATH,
            {
                "round": "hidden",
                "name": top["name"],
                "passed": hres["passed"],
                "e_base": round(hres["baseline_e_hz"], 3),
                "de_prop": round(hres["delta_e_prop_hz"], 3),
                "de_ket_sub": round(hres["delta_e_ket_sub_hz"], 3),
                "de_ket_anes": round(hres["delta_e_ket_anes_hz"], 3),
                "ket_gap": round(hres["ket_inverted_u_gap_hz"], 3),
                "e_5ht1a": round(hres["e_5ht1a_hz"], 3),
                "de_5ht2a": round(hres["delta_e_5ht2a_hz"], 3),
                "de_5ht1a": round(hres["delta_e_5ht1a_hz"], 3),
                "de_cb1": round(hres["delta_e_cb1_hz"], 3),
                "de_hcn": round(hres["delta_e_hcn_hz"], 3),
                "e_ne_opt": round(hres["e_ne_opt_hz"], 3),
                "e_ne_exc": round(hres["e_ne_excess_hz"], 3),
            },
        )

    hidden_winners = sorted(
        [h for h in hidden_results if h["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"]),
    )
    winner = hidden_winners[0]["name"] if hidden_winners else None

    pk_demo = simulate_pkpd_bolus_infusion_trajectory()
    out = {
        "schema": "jdna_contest3f_pharm_v6",
        "empirical_omission_data_accessed": False,
        "frozen_gates": FROZEN_GATES_V6,
        "receptor_constructors_count": len(ALL_RECEPTOR_CONSTRUCTORS_V3),
        "receptor_constructors": list(ALL_RECEPTOR_CONSTRUCTORS_V3.keys()),
        "public_seeds": list(CONTEST3F_PUBLIC_SEEDS),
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
        f"CONTEST3F_DONE elapsed={out['elapsed_s']:.2f}s "
        f"top_public={out['top_public_candidate']} winner={winner} "
        f"pk_rel_err={pk_demo['relative_mass_balance_error']:.2e}"
    )
    for r in public_results:
        failed_gates = [k for k, v in r["gates"].items() if not v]
        nd = r["new_drug_diagnostics"]
        print(
            f"  [PUB] {r['name']} ({r['structural_bytes']}B): E={r['baseline_e_hz']:.2f} PV={r['baseline_pv_hz']:.2f} "
            f"dProp={r['delta_e_prop_hz']:+.2f} dKetSub={r['delta_e_ket_sub_hz']:+.2f} dKetAnes={r['delta_e_ket_anes_hz']:+.2f} "
            f"gap={r['ket_inverted_u_gap_hz']:+.2f} "
            f"gBase={r['lfp_gamma_base_V2']:.2e} gSub={r['lfp_gamma_ket_sub_V2']:.2e} gAnes={r['lfp_gamma_ket_anes_V2']:.2e} "
            f"E5HT1A={r['e_5ht1a_hz']:.2f} d5HT1A={r['delta_e_5ht1a_hz']:+.2f} d5HT2A={r['delta_e_5ht2a_hz']:+.2f} "
            f"NEopt={r['e_ne_opt_hz']:.2f} NEexc={r['e_ne_excess_hz']:.2f} "
            f"dCB1={r['delta_e_cb1_hz']:+.2f} dHCN={r['delta_e_hcn_hz']:+.2f} "
            f"dBenzo={nd['delta_e_benzodiazepine_hz']:+.2f} dmGlu={nd['delta_e_mglur23_hz']:+.2f} "
            f"dM1={nd['delta_e_m1_agonist_hz']:+.2f} Ket+mGlu={nd['delta_e_ket_mglur23_vs_ket_sub_hz']:+.2f} "
            f"pass={r['passed']} fail={failed_gates}"
        )
    for h in hidden_results:
        failed_gates = [k for k, v in h["gates"].items() if not v]
        nd = h["new_drug_diagnostics"]
        print(
            f"  [HID] {h['name']} ({h['structural_bytes']}B): E={h['baseline_e_hz']:.2f} PV={h['baseline_pv_hz']:.2f} "
            f"dProp={h['delta_e_prop_hz']:+.2f} dKetSub={h['delta_e_ket_sub_hz']:+.2f} dKetAnes={h['delta_e_ket_anes_hz']:+.2f} "
            f"gap={h['ket_inverted_u_gap_hz']:+.2f} "
            f"gBase={h['lfp_gamma_base_V2']:.2e} gSub={h['lfp_gamma_ket_sub_V2']:.2e} gAnes={h['lfp_gamma_ket_anes_V2']:.2e} "
            f"E5HT1A={h['e_5ht1a_hz']:.2f} d5HT1A={h['delta_e_5ht1a_hz']:+.2f} d5HT2A={h['delta_e_5ht2a_hz']:+.2f} "
            f"NEopt={h['e_ne_opt_hz']:.2f} NEexc={h['e_ne_excess_hz']:.2f} "
            f"dCB1={h['delta_e_cb1_hz']:+.2f} dHCN={h['delta_e_hcn_hz']:+.2f} "
            f"dBenzo={nd['delta_e_benzodiazepine_hz']:+.2f} dmGlu={nd['delta_e_mglur23_hz']:+.2f} "
            f"dM1={nd['delta_e_m1_agonist_hz']:+.2f} Ket+mGlu={nd['delta_e_ket_mglur23_vs_ket_sub_hz']:+.2f} "
            f"pass={h['passed']} fail={failed_gates}"
        )


if __name__ == "__main__":
    main()
