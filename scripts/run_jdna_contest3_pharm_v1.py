"""Run Autonomous Discovery Contest 3: Ketamine Disinhibition + 4-Modality Pharmacology."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.contest3_pharm_laminar import (
    CONTEST3_PUBLIC_SEEDS,
    PharmContestCandidate,
    derive_c3_hidden_seeds,
    evaluate_pharm_contest_candidate,
)
from jomission.integrated.contest_harness import append_contest_ledger

LEDGER_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "contest3_pharm_ledger.jsonl"
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jdna_contest3_pharm_v1.json"


def build_candidates() -> list[PharmContestCandidate]:
    return [
        PharmContestCandidate(
            name="P0_CityV1_WeakNMDA_NegCtrl",
            parent="root",
            notes="City v1 style weak NMDA coupling (expected Ketamine fail).",
            genome={"g_tc_ctx": 0.0, "k_epv": 0.15, "k_nmda_ee": 0.25, "k_nmda_epv": 0.40, "tonic_e": 14.5, "tonic_pv": 13.0, "w_pve": 0.30},
        ),
        PharmContestCandidate(
            name="P1_CityV2_WeakPVE_NegCtrl",
            parent="P0_CityV1_WeakNMDA_NegCtrl",
            notes="City v2 parameterization where subanesthetic Ketamine fails disinhibition.",
            genome={"g_tc_ctx": 0.45, "k_epv": 0.26, "k_nmda_ee": 0.75, "k_nmda_epv": 2.40, "tonic_e": 13.8, "tonic_pv": 7.2, "w_pve": 0.42},
        ),
        PharmContestCandidate(
            name="P2_EPV_Disinhib_NMDA",
            parent="P1_CityV2_WeakPVE_NegCtrl",
            notes="Balanced strong E->PV AND E->E NMDA so subanesthetic Ketamine disinhibits while anesthetic dose suppresses.",
            genome={"g_tc_ctx": 0.30, "k_epv": 0.65, "k_nmda_ee": 1.65, "k_nmda_epv": 4.20, "tonic_e": 14.5, "tonic_pv": 2.5, "w_pve": 1.25},
        ),
        PharmContestCandidate(
            name="P3_Strong_PV_TCRE_Balanced",
            parent="P2_EPV_Disinhib_NMDA",
            notes="Stronger E->E NMDA turning point + TC-RE rebound coupling.",
            genome={"g_tc_ctx": 0.45, "k_epv": 0.72, "k_nmda_ee": 1.95, "k_nmda_epv": 4.60, "tonic_e": 13.8, "tonic_pv": 2.0, "w_pve": 1.35},
        ),
        PharmContestCandidate(
            name="P4_Compact_KetProp_Minimal",
            parent="P3_Strong_PV_TCRE_Balanced",
            notes="Compact minimal-byte genome hitting inverted-U Ketamine + Propofol suppression.",
            genome={"k_epv": 0.68, "k_nmda_ee": 1.80, "k_nmda_epv": 4.40, "tonic_e": 14.2, "tonic_pv": 2.2, "w_pve": 1.30},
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
        res = evaluate_pharm_contest_candidate(cand, CONTEST3_PUBLIC_SEEDS)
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
            "genome": cand.genome,
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"], r["submission_idx"]),
    )
    finalists = passing[:3]
    hidden_seeds = derive_c3_hidden_seeds(ledger_entries, n_hidden=7, lo=9600, hi=9699)

    cand_map = {c.name: c for c in cands}
    hidden_results = []
    for f in finalists:
        hres = evaluate_pharm_contest_candidate(cand_map[f["name"]], hidden_seeds)
        hidden_results.append(hres)
        append_contest_ledger(
            LEDGER_PATH,
            {
                "round": "hidden",
                "name": f["name"],
                "passed": hres["passed"],
                "de_prop": round(hres["delta_e_prop_hz"], 3),
                "de_ket_sub": round(hres["delta_e_ket_sub_hz"], 3),
                "de_ket_anes": round(hres["delta_e_ket_anes_hz"], 3),
            },
        )

    hidden_winners = sorted(
        [h for h in hidden_results if h["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"]),
    )
    winner = hidden_winners[0]["name"] if hidden_winners else None

    out = {
        "schema": "jdna_contest3_pharm_v1",
        "empirical_omission_data_accessed": False,
        "public_seeds": list(CONTEST3_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST3_DONE elapsed={out['elapsed_s']:.2f}s winner={winner} finalists={[f['name'] for f in finalists]}")
    for r in public_results:
        print(
            f"  [PUB] {r['name']} ({r['structural_bytes']}B): E={r['baseline_e_hz']:.2f} PV={r['baseline_pv_hz']:.2f} "
            f"dProp={r['delta_e_prop_hz']:+.2f} dKetSub={r['delta_e_ket_sub_hz']:+.2f} dKetAnes={r['delta_e_ket_anes_hz']:+.2f} "
            f"dACh={r['delta_e_ach_hz']:+.2f} pass={r['passed']}"
        )
    for h in hidden_results:
        print(
            f"  [HID] {h['name']} ({h['structural_bytes']}B): "
            f"dProp={h['delta_e_prop_hz']:+.2f} dKetSub={h['delta_e_ket_sub_hz']:+.2f} dKetAnes={h['delta_e_ket_anes_hz']:+.2f} "
            f"pass={h['passed']}"
        )


if __name__ == "__main__":
    main()
