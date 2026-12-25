"""Execute Autonomous Discovery Contest 2c (Fixation-DMS v3) once.

Enforces strict physical admissibility bounds (validate_contest2c_genome), all 7
noncompensatory pass gates (including scale-up FF < 8.0 and paired-t >= 4.0),
zero trial-boundary resets, zero oracle signals, and deterministic SHA-256
hidden seeds derived from the closed public ledger.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.integrated.contest_harness import (  # noqa: E402
    CONTEST2C_PUBLIC_SEEDS,
    DmsContestCandidate,
    _gen_dms_safe,
    _simulate_dms_wm_batch_v3,
    _trial_diagnostics,
    append_contest_ledger,
    derive_hidden_seeds,
    evaluate_dms_contest2c_candidate,
)
from jomission.integrated.jdna_species import decompress_species_genome  # noqa: E402
from jomission.paradigm.dms_protocols import DMS_TOK_IDX, DmsTrialSpec  # noqa: E402

LEDGER_PATH = ROOT / "results" / "integrated_city" / "contest2c_dms_ledger.jsonl"
OUT_PATH = ROOT / "results" / "integrated_city" / "jdna_contest2c_dms_v3.json"


def build_candidates() -> list[DmsContestCandidate]:
    full_genome = {
        "g_nmda": 1.2,
        "lat_inh": 2.2,
        "u_ff_std": 0.003,
        "tau_ff_rec_ms": 900.0,
        "nmda_hill_n": 2.0,
        "nmda_half": 0.35,
        "g_adapt": 0.4,
    }
    compact_mid = {
        "g_nmda": 1.3,
        "lat_inh": 1.6,
        "u_ff_std": 0.003,
        "nmda_hill_n": 2.0,
        "nmda_half": 0.35,
        "g_adapt": 0.55,
    }
    minimal_bytes = {
        "g_nmda": 1.3,
        "lat_inh": 1.6,
        "u_ff_std": 0.002,
        "nmda_hill_n": 2.5,
        "nmda_half": 0.35,
        "g_adapt": 0.55,
    }
    return [
        DmsContestCandidate(
            name="C2C_0_NoWM_Control",
            parent="none",
            notes="Negative control: zero NMDA recurrent drive.",
            genome={"g_nmda": 0.0, "use_stf": False},
        ),
        DmsContestCandidate(
            name="C2C_1_V1_C5_Baseline",
            parent="C5_Compact_ScaleBalanced_STF",
            notes="Exact Contest 2 v1 C5 genome (no Hill, no adapt, no FF STD).",
            genome={"da_d1_gate": 0.85, "g_nmda": 0.95, "use_stf": True},
        ),
        DmsContestCandidate(
            name="C2C_2_NoFFSTD_Ablation",
            parent="C2C_4_FFSTD_Bistable_Full",
            notes="Ablation: C2C_4 with Tsodyks-Markram feedforward STD disabled (u_ff_std=0.0).",
            genome={**full_genome, "u_ff_std": 0.0},
        ),
        DmsContestCandidate(
            name="C2C_3_NoAdapt_Ablation",
            parent="C2C_4_FFSTD_Bistable_Full",
            notes="Ablation: C2C_4 with continuous slow adaptation disabled (g_adapt=0.0).",
            genome={**full_genome, "g_adapt": 0.0},
        ),
        DmsContestCandidate(
            name="C2C_4_FFSTD_Bistable_Full",
            parent="C2C_1_V1_C5_Baseline",
            notes="FF STD + cooperative NMDA Hill (n=2, half=0.35) + WTA + slow adapt (explicit tau_ff_rec_ms=900 ms).",
            genome=full_genome,
        ),
        DmsContestCandidate(
            name="C2C_5_FFSTD_Compact_Mid",
            parent="C2C_4_FFSTD_Bistable_Full",
            notes="Compact FF STD + Hill (n=2) + WTA + adapt using default tau_ff_rec_ms=900 ms.",
            genome=compact_mid,
        ),
        DmsContestCandidate(
            name="C2C_6_FFSTD_MinimalBytes",
            parent="C2C_5_FFSTD_Compact_Mid",
            notes="Minimal-byte frontier candidate (95B, 6 constants, Hill n=2.5, u_ff_std=0.002).",
            genome=minimal_bytes,
        ),
        DmsContestCandidate(
            name="C2C_7_UnbalancedNoise_Control",
            parent="C2C_5_FFSTD_Compact_Mid",
            notes="Scale-up falsifier: C2C_5 with balanced_1_over_sqrt_n=False.",
            genome={**compact_mid, "balanced_1_over_sqrt_n": False},
        ),
    ]


def _encode_jittered_dms_stream(
    trials: list[DmsTrialSpec],
    rng: np.random.Generator,
    *,
    dt_ms: float = 5.0,
    d1_range_ms: tuple[float, float] = (350.0, 650.0),
    iti_range_ms: tuple[float, float] = (350.0, 650.0),
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Encode DMS trials with independent per-trial jittered D1 and ITI durations."""
    n_fx = int(round(500.0 / dt_ms))
    n_s = int(round(500.0 / dt_ms))
    n_dx = int(round(500.0 / dt_ms))
    n_d2 = int(round(500.0 / dt_ms))
    n_t = int(round(500.0 / dt_ms))

    d1_lens = [int(round(float(rng.uniform(*d1_range_ms)) / dt_ms)) for _ in trials]
    iti_lens = [int(round(float(rng.uniform(*iti_range_ms)) / dt_ms)) for _ in trials]
    total_len = sum(n_fx + n_s + d1 + n_dx + n_d2 + n_t + iti for d1, iti in zip(d1_lens, iti_lens))
    stream = np.zeros((total_len, 4), dtype=np.float32)
    meta: list[dict[str, int]] = []
    b = 0
    for tr, n_d1, n_iti in zip(trials, d1_lens, iti_lens):
        s0 = b + n_fx
        dx0 = s0 + n_s + n_d1
        d2_0 = dx0 + n_dx
        t0 = d2_0 + n_d2
        stream[s0 : s0 + n_s, DMS_TOK_IDX[tr.sample]] = 1.0
        if tr.distractor is not None:
            stream[dx0 : dx0 + n_dx, DMS_TOK_IDX[tr.distractor]] = 1.0
        stream[t0 : t0 + n_t, DMS_TOK_IDX[tr.test]] = 1.0
        meta.append(
            {
                "sample_idx": DMS_TOK_IDX[tr.sample],
                "test_idx": DMS_TOK_IDX[tr.test],
                "is_match": int(tr.is_match),
                "late_delay_start": d2_0 + int(round(100.0 / dt_ms)),
                "late_delay_end": t0,
            }
        )
        b = t0 + n_t + n_iti
    return stream, meta


def _run_timing_jitter_diagnostic(
    cand: DmsContestCandidate,
    seeds: list[int],
    *,
    n_trials: int = 32,
) -> dict[str, Any]:
    """Read-only timing-jitter diagnostic (informational; not a selection gate)."""
    configs = {
        "d1_iti_350_650ms": ((350.0, 650.0), (350.0, 650.0)),
        "d1_long_750_1000ms": ((750.0, 1000.0), (500.0, 500.0)),
        "iti_short_250_400ms": ((500.0, 500.0), (250.0, 400.0)),
    }
    out: dict[str, Any] = {}
    for label, (d1_rng, iti_rng) in configs.items():
        c_accs, d_accs, d_aucs, ovws, cars = [], [], [], [], []
        for sv in seeds:
            rng_c = np.random.default_rng(sv + 7100)
            tc = _gen_dms_safe(n_trials, sv + 3100, False)
            sc, mc = _encode_jittered_dms_stream(tc, rng_c, d1_range_ms=d1_rng, iti_range_ms=iti_rng)
            rc = _simulate_dms_wm_batch_v3([sv], sc[None, ...], cand.genome, scale_n=1.0)[0]
            cd = _trial_diagnostics(rc, tc, mc)

            rng_d = np.random.default_rng(sv + 7200)
            td = _gen_dms_safe(n_trials, sv + 3200, True)
            sd, md = _encode_jittered_dms_stream(td, rng_d, d1_range_ms=d1_rng, iti_range_ms=iti_rng)
            rd = _simulate_dms_wm_batch_v3([sv], sd[None, ...], cand.genome, scale_n=1.0)[0]
            dd = _trial_diagnostics(rd, td, md)

            c_accs.append(cd["acc"])
            d_accs.append(dd["acc"])
            d_aucs.append(dd["roc_auc"])
            ovws.append(dd["distractor_overwrite_rate"])
            cars.append(dd["prev_trial_carryover_rate"])
        out[label] = {
            "d1_range_ms": list(d1_rng),
            "iti_range_ms": list(iti_rng),
            "clean_acc_mean": float(np.mean(c_accs)),
            "dist_acc_mean": float(np.mean(d_accs)),
            "dist_auc_mean": float(np.mean(d_aucs)),
            "distractor_overwrite_rate_mean": float(np.mean(ovws)),
            "prev_trial_carryover_rate_mean": float(np.mean(cars)),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    cands = build_candidates()

    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    public_results = []
    ledger_entries = []
    for idx, cand in enumerate(cands):
        res = evaluate_dms_contest2c_candidate(cand, CONTEST2C_PUBLIC_SEEDS, n_trials=32, check_scaleup=True)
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
            "shuf_auc": round(res["shuf_auc_mean"], 4),
            "ovw_rate": round(res["distractor_overwrite_rate_mean"], 4),
            "carry_rate": round(res["prev_trial_carryover_rate_mean"], 4),
            "scaleup_ff": round(res["scaleup_ff_scale4"], 4),
            "scaleup_paired_t": round(res["scaleup_paired_t_scale4"], 4),
            "genome": cand.genome,
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"], r["submission_idx"]),
    )
    finalists = passing[:3]
    hidden_seeds = derive_hidden_seeds(ledger_entries, n_hidden=7, lo=9200, hi=9999)

    cand_map = {c.name: c for c in cands}
    hidden_results = []
    for f in finalists:
        hres = evaluate_dms_contest2c_candidate(cand_map[f["name"]], hidden_seeds, n_trials=32, check_scaleup=True)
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
                "shuf_auc": round(hres["shuf_auc_mean"], 4),
                "ovw_rate": round(hres["distractor_overwrite_rate_mean"], 4),
                "carry_rate": round(hres["prev_trial_carryover_rate_mean"], 4),
                "scaleup_ff": round(hres["scaleup_ff_scale4"], 4),
                "scaleup_paired_t": round(hres["scaleup_paired_t_scale4"], 4),
            },
        )

    hidden_winners = sorted(
        [h for h in hidden_results if h["passed"]],
        key=lambda r: (r["structural_bytes"], r["n_numeric_constants"]),
    )
    winner = hidden_winners[0]["name"] if hidden_winners else None

    jitter_diag: dict[str, Any] | None = None
    if winner is not None:
        jitter_diag = _run_timing_jitter_diagnostic(cand_map[winner], hidden_seeds, n_trials=32)

    species_replay = {}
    for sp in ("mouse", "macaque", "human"):
        d = decompress_species_genome(sp, scale_n=1.0, dev_seed=7100)
        species_replay[sp] = {
            "deterministic_replay_ok": bool(d["deterministic_replay_ok"]),
            "genome_bytes": int(d["genome_bytes"]),
            "total_neurons": int(d["total_neurons"]),
            "phenotype_sha256": str(d["phenotype_sha256"]),
            "qualitative_laminar_scaffold": True,
        }

    out = {
        "schema": "jdna_contest2c_dms_v3",
        "empirical_omission_data_accessed": False,
        "public_seeds": list(CONTEST2C_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
        "timing_jitter_diagnostic_winner": jitter_diag,
        "species_scaffold_replay": species_replay,
        "mechanism_summary": (
            "Tsodyks-Markram feedforward short-term synaptic depression (x_ff) exploits the "
            "500 ms S->D vs 1000 ms T->S_{t+1} temporal asymmetry while cooperative NMDA Hill "
            "bistability, WTA lateral inhibition, and slow adaptation jointly prevent distractor "
            "overwrites and cross-trial lock without any trial-boundary reset or oracle signal."
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST2C_DONE elapsed={out['elapsed_s']:.2f}s winner={winner} finalists={[f['name'] for f in finalists]}")
    print(f"HIDDEN_SEEDS={hidden_seeds}")
    for r in public_results:
        print(
            f"  [PUB] {r['name']} ({r['structural_bytes']}B, {r['n_numeric_constants']}#): "
            f"clean={r['clean_acc_mean']:.3f} dist={r['dist_acc_mean']:.3f} auc={r['dist_auc_mean']:.3f} "
            f"shuf={r['shuf_auc_mean']:.3f} ovw={r['distractor_overwrite_rate_mean']:.3f} "
            f"cry={r['prev_trial_carryover_rate_mean']:.3f} rate={r['mean_rate_hz']:.2f} "
            f"ff={r['scaleup_ff_scale4']:.3f} t={r['scaleup_paired_t_scale4']:.2f} pass={r['passed']}"
        )
    for h in hidden_results:
        print(
            f"  [HID] {h['name']} ({h['structural_bytes']}B, {h['n_numeric_constants']}#): "
            f"clean={h['clean_acc_mean']:.3f} dist={h['dist_acc_mean']:.3f} auc={h['dist_auc_mean']:.3f} "
            f"shuf={h['shuf_auc_mean']:.3f} ovw={h['distractor_overwrite_rate_mean']:.3f} "
            f"cry={h['prev_trial_carryover_rate_mean']:.3f} rate={h['mean_rate_hz']:.2f} "
            f"ff={h['scaleup_ff_scale4']:.3f} t={h['scaleup_paired_t_scale4']:.2f} pass={h['passed']}"
        )
    if jitter_diag is not None:
        for k, v in jitter_diag.items():
            print(
                f"  [JIT] {k}: clean={v['clean_acc_mean']:.3f} dist={v['dist_acc_mean']:.3f} "
                f"auc={v['dist_auc_mean']:.3f} ovw={v['distractor_overwrite_rate_mean']:.3f} "
                f"cry={v['prev_trial_carryover_rate_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
