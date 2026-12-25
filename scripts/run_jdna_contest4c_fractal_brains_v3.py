"""Run Autonomous Discovery Contest 4C: Multi-Species Stationary Fractal JDNA Brains + Evoked Propagation."""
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
from jomission.integrated.fractal_contest4c import (
    CONTEST4C_BIN_MS,
    CONTEST4C_EARLY_START_MS,
    CONTEST4C_FROZEN_GATES,
    CONTEST4C_HIDDEN_HI,
    CONTEST4C_HIDDEN_LO,
    CONTEST4C_N_HIDDEN,
    CONTEST4C_PUBLIC_SEEDS,
    CONTEST4C_SIM_MS,
    CONTEST4C_SPECIES,
    CONTEST4C_WARMUP_MS,
    build_contest4c_candidates,
    derive_c4c_hidden_seeds,
    evaluate_contest4c_candidate,
    run_evoked_multiregion_propagation,
)

LEDGER_PATH = REPO_ROOT / "results" / "integrated_city" / "contest4c_fractal_ledger.jsonl"
OUT_PATH = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4c_fractal_brains_v3.json"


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
            for sp in CONTEST4C_SPECIES
        },
    }
    if submission_idx is not None:
        entry["submission_idx"] = submission_idx
        entry["bytes_per_synapse_8reg_d5"] = {
            sp: round(res["compile_8region_d5"][sp]["bytes_per_synapse"], 5)
            for sp in CONTEST4C_SPECIES
        }
    return entry


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Contest 4C fractal brains v3.")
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
        help="Assemble frozen ledger, derive hidden seeds, run finalists + evoked diag, write output JSON.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = build_contest4c_candidates()
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    if args.public_indices is not None and not args.finalize:
        indices = [int(x.strip()) for x in args.public_indices.split(",") if x.strip()]
        for idx in indices:
            cand = cands[idx]
            res = evaluate_contest4c_candidate(cand, CONTEST4C_PUBLIC_SEEDS)
            res["submission_idx"] = idx
            if cache_dir is not None:
                (cache_dir / f"pub_{idx}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
            print(
                f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/6 pass={res['passed']}, "
                f"{res['elapsed_s']:.1f}s) | "
                + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4C_SPECIES),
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
            res = evaluate_contest4c_candidate(cand, CONTEST4C_PUBLIC_SEEDS)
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
            + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4C_SPECIES),
            flush=True,
        )

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["genome_bytes"], r["submission_idx"]),
    )
    hidden_seeds = derive_c4c_hidden_seeds(
        ledger_entries,
        n_hidden=CONTEST4C_N_HIDDEN,
        lo=CONTEST4C_HIDDEN_LO,
        hi=CONTEST4C_HIDDEN_HI,
    )
    print(f"FROZEN_PUBLIC_LEDGER -> HIDDEN_SEEDS={hidden_seeds}", flush=True)

    cand_map = {c.name: c for c in cands}
    finalists = passing[:1]
    hidden_results: list[dict] = []
    for f in finalists:
        cached_h = (cache_dir / f"hid_{f['name']}.json") if cache_dir is not None else None
        if cached_h is not None and cached_h.exists():
            hres = json.loads(cached_h.read_text(encoding="utf-8"))
        else:
            hres = evaluate_contest4c_candidate(cand_map[f["name"]], hidden_seeds)
            if cached_h is not None:
                cached_h.write_text(json.dumps(hres, indent=2) + "\n", encoding="utf-8")
        hidden_results.append(hres)
        append_contest_ledger(LEDGER_PATH, _make_ledger_entry("hidden", hres))
        print(
            f"[HID] {hres['name']} ({hres['genome_bytes']}B, {hres['n_gates_passed']}/6 pass={hres['passed']}, "
            f"{hres['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(hres, sp) for sp in CONTEST4C_SPECIES),
            flush=True,
        )

    winner = hidden_results[0]["name"] if (hidden_results and hidden_results[0]["passed"]) else None
    diag_target_name = winner if winner is not None else "G2_C4B_F5_Dense_PV_SOM"
    evoked_diag = run_evoked_multiregion_propagation(
        cand_map[diag_target_name],
        species="macaque",
        d=3,
        region_levels=2,
        seed=CONTEST4C_PUBLIC_SEEDS[0],
        warmup_ms=300.0,
        stim_ms=300.0,
        drive_boost_pA=150.0,
    )
    print(
        f"[EVOKED] {diag_target_name} r0_dE={evoked_diag['r0_delta_e_hz']:+.3f}Hz "
        f"downstream_mean_dE={evoked_diag['downstream_mean_delta_e_hz']:+.3f}Hz "
        f"downstream_max_abs_dE={evoked_diag['downstream_max_abs_delta_e_hz']:.3f}Hz "
        f"zero_ov={evoked_diag['zero_overflows']} pass={evoked_diag['passed']}",
        flush=True,
    )

    out = {
        "schema": "jdna_contest4c_fractal_brains_v3",
        "parent_lineage": "jdna_contest4b_fractal_brains_v2",
        "jaxfne_version_target": "0.5.19",
        "empirical_omission_data_accessed": False,
        "qualitative_laminar_scaffolds_only": True,
        "sim_ms": CONTEST4C_SIM_MS,
        "warmup_ms": CONTEST4C_WARMUP_MS,
        "early_start_ms_diag": CONTEST4C_EARLY_START_MS,
        "bin_ms": CONTEST4C_BIN_MS,
        "stationary_bins_per_seed": int(round((CONTEST4C_SIM_MS - CONTEST4C_WARMUP_MS) / CONTEST4C_BIN_MS)),
        "total_hidden_stationary_bins": int(
            CONTEST4C_N_HIDDEN * round((CONTEST4C_SIM_MS - CONTEST4C_WARMUP_MS) / CONTEST4C_BIN_MS)
        ),
        "frozen_gates": CONTEST4C_FROZEN_GATES,
        "public_seeds": list(CONTEST4C_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
        "evoked_multiregion_propagation_diag": evoked_diag,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST4C_DONE elapsed={out['elapsed_s']:.1f}s winner={winner}", flush=True)


if __name__ == "__main__":
    main()
