"""Run Autonomous Discovery Contest 4: Decorrelated Multi-Region Fractal JDNA Brains."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.integrated.contest_harness import append_contest_ledger
from jomission.integrated.fractal_contest4 import (
    CONTEST4_BIN_MS,
    CONTEST4_PUBLIC_SEEDS,
    CONTEST4_SIM_MS,
    CONTEST4_SPECIES,
    CONTEST4_WARMUP_MS,
    FROZEN_GATES,
    build_contest4_candidates,
    derive_c4_hidden_seeds,
    evaluate_contest4_candidate,
)

LEDGER_PATH = REPO_ROOT / "results" / "integrated_city" / "contest4_fractal_ledger.jsonl"
OUT_PATH = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4_fractal_brains_v1.json"


def _fmt_sp(res: dict, sp: str) -> str:
    s = res["species"][sp]
    r3 = s["d3"]["mean_rates_hz"]["E"]
    r4 = s["d4"]["mean_rates_hz"]["E"]
    pv3 = s["d3"]["mean_rates_hz"]["PV"]
    pv4 = s["d4"]["mean_rates_hz"]["PV"]
    f3 = s["d3"]["mean_e_fano_50ms"]
    f4 = s["d4"]["mean_e_fano_50ms"]
    fr = s["ff_ratio_d4_over_d3"]
    return f"{sp[:3]}:E={r3:.1f}->{r4:.1f}(PV={pv3:.1f}/{pv4:.1f}) FF={f3:.1f}->{f4:.1f}(x{fr:.2f})"


def main() -> None:
    t0 = time.perf_counter()
    cands = build_contest4_candidates()
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    public_results: list[dict] = []
    ledger_entries: list[dict] = []
    for idx, cand in enumerate(cands):
        res = evaluate_contest4_candidate(cand, CONTEST4_PUBLIC_SEEDS)
        res["submission_idx"] = idx
        public_results.append(res)
        entry = {
            "round": "public",
            "submission_idx": idx,
            "name": cand.name,
            "genome_bytes": res["genome_bytes"],
            "n_gates_passed": res["n_gates_passed"],
            "passed": res["passed"],
            "gates": res["gates"],
            "ff_summary": {
                sp: {
                    "ff_d3": round(res["species"][sp]["d3"]["mean_e_fano_50ms"], 3),
                    "ff_d4": round(res["species"][sp]["d4"]["mean_e_fano_50ms"], 3),
                    "ratio": round(res["species"][sp]["ff_ratio_d4_over_d3"], 3),
                    "r_e_d3": round(res["species"][sp]["d3"]["mean_rates_hz"]["E"], 3),
                    "r_e_d4": round(res["species"][sp]["d4"]["mean_rates_hz"]["E"], 3),
                }
                for sp in CONTEST4_SPECIES
            },
            "bytes_per_synapse_8reg_d5": {
                sp: round(res["compile_8region_d5"][sp]["bytes_per_synapse"], 5)
                for sp in CONTEST4_SPECIES
            },
        }
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)
        print(
            f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/6 pass={res['passed']}, "
            f"{res['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4_SPECIES),
            flush=True,
        )

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["genome_bytes"], r["submission_idx"]),
    )
    hidden_seeds = derive_c4_hidden_seeds(ledger_entries, n_hidden=7, lo=10310, hi=10399)
    print(f"FROZEN_PUBLIC_LEDGER -> HIDDEN_SEEDS={hidden_seeds}", flush=True)

    cand_map = {c.name: c for c in cands}
    finalists = passing[:1]
    hidden_results: list[dict] = []
    for f in finalists:
        hres = evaluate_contest4_candidate(cand_map[f["name"]], hidden_seeds)
        hidden_results.append(hres)
        append_contest_ledger(
            LEDGER_PATH,
            {
                "round": "hidden",
                "name": f["name"],
                "genome_bytes": hres["genome_bytes"],
                "n_gates_passed": hres["n_gates_passed"],
                "passed": hres["passed"],
                "gates": hres["gates"],
                "ff_summary": {
                    sp: {
                        "ff_d3": round(hres["species"][sp]["d3"]["mean_e_fano_50ms"], 3),
                        "ff_d4": round(hres["species"][sp]["d4"]["mean_e_fano_50ms"], 3),
                        "ratio": round(hres["species"][sp]["ff_ratio_d4_over_d3"], 3),
                        "r_e_d3": round(hres["species"][sp]["d3"]["mean_rates_hz"]["E"], 3),
                        "r_e_d4": round(hres["species"][sp]["d4"]["mean_rates_hz"]["E"], 3),
                    }
                    for sp in CONTEST4_SPECIES
                },
            },
        )
        print(
            f"[HID] {hres['name']} ({hres['genome_bytes']}B, {hres['n_gates_passed']}/6 pass={hres['passed']}, "
            f"{hres['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(hres, sp) for sp in CONTEST4_SPECIES),
            flush=True,
        )

    winner = hidden_results[0]["name"] if (hidden_results and hidden_results[0]["passed"]) else None
    out = {
        "schema": "jdna_contest4_fractal_brains_v1",
        "jaxfne_version_target": "0.5.19",
        "empirical_omission_data_accessed": False,
        "qualitative_laminar_scaffolds_only": True,
        "sim_ms": CONTEST4_SIM_MS,
        "warmup_ms": CONTEST4_WARMUP_MS,
        "bin_ms": CONTEST4_BIN_MS,
        "frozen_gates": FROZEN_GATES,
        "public_seeds": list(CONTEST4_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST4_DONE elapsed={out['elapsed_s']:.1f}s winner={winner}", flush=True)


if __name__ == "__main__":
    main()
