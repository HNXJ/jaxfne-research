"""Run Autonomous Discovery Contest 4B: Stationary Decorrelated Multi-Region Fractal JDNA Brains."""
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
from jomission.integrated.fractal_contest4b import (
    CONTEST4B_BIN_MS,
    CONTEST4B_EARLY_START_MS,
    CONTEST4B_FROZEN_GATES,
    CONTEST4B_HIDDEN_HI,
    CONTEST4B_HIDDEN_LO,
    CONTEST4B_N_HIDDEN,
    CONTEST4B_PUBLIC_SEEDS,
    CONTEST4B_SIM_MS,
    CONTEST4B_SPECIES,
    CONTEST4B_WARMUP_MS,
    build_contest4b_candidates,
    derive_c4b_hidden_seeds,
    evaluate_contest4b_candidate,
)

LEDGER_PATH = REPO_ROOT / "results" / "integrated_city" / "contest4b_fractal_ledger.jsonl"
OUT_PATH = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4b_fractal_brains_v2.json"


def _fmt_sp(res: dict, sp: str) -> str:
    s = res["species"][sp]
    r3 = s["d3"]["mean_rates_hz"]["E"]
    r4 = s["d4"]["mean_rates_hz"]["E"]
    pv3 = s["d3"]["mean_rates_hz"]["PV"]
    pv4 = s["d4"]["mean_rates_hz"]["PV"]
    f3 = s["d3"]["mean_e_fano_stationary_50ms"]
    f4 = s["d4"]["mean_e_fano_stationary_50ms"]
    fe3 = s["d3"]["mean_e_fano_early_50_300ms_diag"]
    fe4 = s["d4"]["mean_e_fano_early_50_300ms_diag"]
    fr = s["ff_ratio_d4_over_d3"]
    return (
        f"{sp[:3]}:E={r3:.2f}->{r4:.2f}(PV={pv3:.1f}/{pv4:.1f}) "
        f"FFs={f3:.2f}->{f4:.2f}(x{fr:.2f}) FFe={fe3:.1f}->{fe4:.1f}"
    )


def _make_ledger_entry(round_name: str, res: dict, *, submission_idx: int | None = None) -> dict:
    entry: dict = {
        "round": round_name,
        "name": res["name"],
        "genome_bytes": res["genome_bytes"],
        "n_gates_passed": res["n_gates_passed"],
        "passed": res["passed"],
        "gates": res["gates"],
        "ff_summary": {
            sp: {
                "ff_stat_d3": round(res["species"][sp]["d3"]["mean_e_fano_stationary_50ms"], 3),
                "ff_stat_d4": round(res["species"][sp]["d4"]["mean_e_fano_stationary_50ms"], 3),
                "ratio_stat": round(res["species"][sp]["ff_ratio_d4_over_d3"], 3),
                "ff_early_d3": round(res["species"][sp]["d3"]["mean_e_fano_early_50_300ms_diag"], 3),
                "ff_early_d4": round(res["species"][sp]["d4"]["mean_e_fano_early_50_300ms_diag"], 3),
                "r_e_d3": round(res["species"][sp]["d3"]["mean_rates_hz"]["E"], 3),
                "r_e_d4": round(res["species"][sp]["d4"]["mean_rates_hz"]["E"], 3),
                "r_pv_d3": round(res["species"][sp]["d3"]["mean_rates_hz"]["PV"], 3),
                "r_pv_d4": round(res["species"][sp]["d4"]["mean_rates_hz"]["PV"], 3),
            }
            for sp in CONTEST4B_SPECIES
        },
    }
    if submission_idx is not None:
        entry["submission_idx"] = submission_idx
        entry["bytes_per_synapse_8reg_d5"] = {
            sp: round(res["compile_8region_d5"][sp]["bytes_per_synapse"], 5)
            for sp in CONTEST4B_SPECIES
        }
    return entry


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Contest 4B fractal brains v2.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional scratch cache dir for resumable single-candidate runs.",
    )
    parser.add_argument(
        "--public-indices",
        type=str,
        default=None,
        help="Comma-separated public candidate indices (0..5) to run.",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Assemble frozen ledger, derive hidden seeds, run finalists, and write output JSON.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = build_contest4b_candidates()
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    if args.public_indices is not None and not args.finalize:
        indices = [int(x.strip()) for x in args.public_indices.split(",") if x.strip()]
        for idx in indices:
            cand = cands[idx]
            res = evaluate_contest4b_candidate(cand, CONTEST4B_PUBLIC_SEEDS)
            res["submission_idx"] = idx
            if cache_dir is not None:
                (cache_dir / f"pub_{idx}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
            print(
                f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/6 pass={res['passed']}, "
                f"{res['elapsed_s']:.1f}s) | "
                + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4B_SPECIES),
                flush=True,
            )
        return

    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    public_results: list[dict] = []
    ledger_entries: list[dict] = []
    for idx, cand in enumerate(cands):
        cached = (cache_dir / f"pub_{idx}.json") if cache_dir is not None else None
        if cached is not None and cached.exists():
            res = json.loads(cached.read_text(encoding="utf-8"))
        else:
            res = evaluate_contest4b_candidate(cand, CONTEST4B_PUBLIC_SEEDS)
            res["submission_idx"] = idx
            if cached is not None:
                cached.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        public_results.append(res)
        entry = _make_ledger_entry("public", res, submission_idx=idx)
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)
        print(
            f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/6 pass={res['passed']}, "
            f"{res['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4B_SPECIES),
            flush=True,
        )

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["genome_bytes"], r["submission_idx"]),
    )
    hidden_seeds = derive_c4b_hidden_seeds(
        ledger_entries,
        n_hidden=CONTEST4B_N_HIDDEN,
        lo=CONTEST4B_HIDDEN_LO,
        hi=CONTEST4B_HIDDEN_HI,
    )
    print(f"FROZEN_PUBLIC_LEDGER -> HIDDEN_SEEDS={hidden_seeds}", flush=True)

    cand_map = {c.name: c for c in cands}
    finalists = passing[:1]
    hidden_results: list[dict] = []
    for f in finalists:
        hres = evaluate_contest4b_candidate(cand_map[f["name"]], hidden_seeds)
        hidden_results.append(hres)
        append_contest_ledger(LEDGER_PATH, _make_ledger_entry("hidden", hres))
        print(
            f"[HID] {hres['name']} ({hres['genome_bytes']}B, {hres['n_gates_passed']}/6 pass={hres['passed']}, "
            f"{hres['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(hres, sp) for sp in CONTEST4B_SPECIES),
            flush=True,
        )

    winner = hidden_results[0]["name"] if (hidden_results and hidden_results[0]["passed"]) else None
    out = {
        "schema": "jdna_contest4b_fractal_brains_v2",
        "parent_lineage": "jdna_contest4_fractal_brains_v1",
        "jaxfne_version_target": "0.5.19",
        "empirical_omission_data_accessed": False,
        "qualitative_laminar_scaffolds_only": True,
        "sim_ms": CONTEST4B_SIM_MS,
        "warmup_ms": CONTEST4B_WARMUP_MS,
        "early_start_ms_diag": CONTEST4B_EARLY_START_MS,
        "bin_ms": CONTEST4B_BIN_MS,
        "frozen_gates": CONTEST4B_FROZEN_GATES,
        "public_seeds": list(CONTEST4B_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST4B_DONE elapsed={out['elapsed_s']:.1f}s winner={winner}", flush=True)


if __name__ == "__main__":
    main()
