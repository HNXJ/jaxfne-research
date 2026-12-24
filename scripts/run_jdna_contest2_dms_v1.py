"""Run Autonomous Discovery Contest 2: Smallest Biophysical DMS Genome + DA D1."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.contest_harness import (
    CONTEST2_PUBLIC_SEEDS,
    DmsContestCandidate,
    append_contest_ledger,
    derive_hidden_seeds,
    evaluate_dms_contest_candidate,
)

LEDGER_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "contest2_dms_ledger.jsonl"
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jdna_contest2_dms_v1.json"


def build_candidates() -> list[DmsContestCandidate]:
    return [
        DmsContestCandidate(
            name="C0_NoWM_Control",
            parent="root",
            notes="Negative control: zero NMDA/STF working memory.",
            genome={"g_nmda": 0.0, "use_stf": False, "lat_inh": 0.18, "balanced_1_over_sqrt_n": True},
        ),
        DmsContestCandidate(
            name="C1_NMDA_Only",
            parent="C0_NoWM_Control",
            notes="NMDA reverberation without STF facilitation.",
            genome={"g_nmda": 0.85, "use_stf": False, "lat_inh": 0.25, "tau_nmda_ms": 550, "balanced_1_over_sqrt_n": True},
        ),
        DmsContestCandidate(
            name="C2_NMDA_STF_Base",
            parent="C1_NMDA_Only",
            notes="Baseline DMS v1 NMDA + STF.",
            genome={"g_nmda": 0.85, "use_stf": True, "lat_inh": 0.25, "tau_nmda_ms": 520, "tau_stf_ms": 1600, "balanced_1_over_sqrt_n": True},
        ),
        DmsContestCandidate(
            name="C3_NMDA_STF_DA_UniformInh",
            parent="C2_NMDA_STF_Base",
            notes="DMS v1 uniform lateral inhibition boost (expected acc/AUC trade-off).",
            genome={"g_nmda": 0.85, "use_stf": True, "lat_inh": 0.65, "self_nmda_boost": 1.15, "balanced_1_over_sqrt_n": True},
        ),
        DmsContestCandidate(
            name="C4_NMDA_STF_DA_SelectiveRec",
            parent="C3_NMDA_STF_DA_UniformInh",
            notes="DA D1 selective self-NMDA stabilization + active distractor gating.",
            genome={"g_nmda": 0.90, "use_stf": True, "self_nmda_boost": 1.25, "da_d1_gate": 0.80, "lat_inh": 0.22, "tau_nmda_ms": 580, "tau_stf_ms": 1800, "balanced_1_over_sqrt_n": True},
        ),
        DmsContestCandidate(
            name="C5_Compact_ScaleBalanced_STF",
            parent="C4_NMDA_STF_DA_SelectiveRec",
            notes="Minimal-byte parameter-shared selective NMDA+STF + D1 distractor gate.",
            genome={"da_d1_gate": 0.85, "g_nmda": 0.95, "use_stf": True},
        ),
    ]


def main() -> None:
    t0 = time.perf_counter()
    cands = build_candidates()

    # Reset ledger fresh for this single reproducible run
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    public_results = []
    ledger_entries = []
    for idx, cand in enumerate(cands):
        res = evaluate_dms_contest_candidate(cand, CONTEST2_PUBLIC_SEEDS, n_trials=32, check_scaleup=True)
        res["submission_idx"] = idx
        public_results.append(res)
        entry = {
            "round": "public",
            "submission_idx": idx,
            "name": cand.name,
            "parent": cand.parent,
            "structural_bytes": res["structural_bytes"],
            "n_numeric_constants": res["n_numeric_constants"],
            "passed": res["passed"],
            "clean_acc": round(res["clean_acc_mean"], 4),
            "dist_acc": round(res["dist_acc_mean"], 4),
            "dist_auc": round(res["dist_auc_mean"], 4),
            "scaleup_ff": round(res["scaleup_ff_scale4"], 4),
            "genome": cand.genome,
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)

    # Select top-3 passing finalists by (structural_bytes, n_numeric_constants, submission_idx)
    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"], r["submission_idx"]),
    )
    finalists = passing[:3]
    hidden_seeds = derive_hidden_seeds(ledger_entries, n_hidden=7, lo=9200, hi=9999)

    cand_map = {c.name: c for c in cands}
    hidden_results = []
    for f in finalists:
        hres = evaluate_dms_contest_candidate(cand_map[f["name"]], hidden_seeds, n_trials=32, check_scaleup=True)
        hidden_results.append(hres)
        append_contest_ledger(
            LEDGER_PATH,
            {
                "round": "hidden",
                "name": f["name"],
                "passed": hres["passed"],
                "clean_acc": round(hres["clean_acc_mean"], 4),
                "dist_acc": round(hres["dist_acc_mean"], 4),
                "dist_auc": round(hres["dist_auc_mean"], 4),
                "scaleup_ff": round(hres["scaleup_ff_scale4"], 4),
            },
        )

    hidden_winners = sorted(
        [h for h in hidden_results if h["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"]),
    )
    winner = hidden_winners[0]["name"] if hidden_winners else None

    out = {
        "schema": "jdna_contest2_dms_v1",
        "empirical_omission_data_accessed": False,
        "public_seeds": list(CONTEST2_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST2_DONE elapsed={out['elapsed_s']:.2f}s winner={winner} finalists={[f['name'] for f in finalists]}")
    for r in public_results:
        print(
            f"  [PUB] {r['name']} ({r['structural_bytes']}B, {r['n_numeric_constants']}#): "
            f"clean={r['clean_acc_mean']:.3f} dist={r['dist_acc_mean']:.3f} auc={r['dist_auc_mean']:.3f} "
            f"shuf={r['shuf_auc_mean']:.3f} ff={r['scaleup_ff_scale4']:.2f} pass={r['passed']}"
        )
    for h in hidden_results:
        print(
            f"  [HID] {h['name']} ({h['structural_bytes']}B): "
            f"clean={h['clean_acc_mean']:.3f} dist={h['dist_acc_mean']:.3f} auc={h['dist_auc_mean']:.3f} "
            f"ff={h['scaleup_ff_scale4']:.2f} pass={h['passed']}"
        )


if __name__ == "__main__":
    main()
