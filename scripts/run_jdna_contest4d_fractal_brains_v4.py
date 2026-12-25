"""Run Autonomous Discovery Contest 4D: 7-Gate Multi-Species Stationary Fractal JDNA + Evoked Propagation."""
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
from jomission.integrated.fractal_contest4d import (
    CONTEST4D_BIN_MS,
    CONTEST4D_EARLY_START_MS,
    CONTEST4D_FROZEN_GATES,
    CONTEST4D_HIDDEN_HI,
    CONTEST4D_HIDDEN_LO,
    CONTEST4D_N_HIDDEN,
    CONTEST4D_PUBLIC_SEEDS,
    CONTEST4D_SIM_MS,
    CONTEST4D_SPECIES,
    CONTEST4D_WARMUP_MS,
    build_contest4d_candidates,
    derive_c4d_hidden_seeds,
    evaluate_contest4d_candidate,
)

LEDGER_PATH = REPO_ROOT / "results" / "integrated_city" / "contest4d_fractal_ledger.jsonl"
OUT_PATH = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4d_fractal_brains_v4.json"


def _fmt_sp(res: dict, sp: str) -> str:
    s = res["species"][sp]
    r3 = s["d3"]["mean_rates_hz"]["E"]
    r4 = s["d4"]["mean_rates_hz"]["E"]
    pv3 = s["d3"]["mean_rates_hz"]["PV"]
    pv4 = s["d4"]["mean_rates_hz"]["PV"]
    f3 = s["d3"]["mean_e_fano_stationary_50ms"]
    f4 = s["d4"]["mean_e_fano_stationary_50ms"]
    fr = s["ff_ratio_d4_over_d3"]
    return (
        f"{sp[:3]}:E={r3:.2f}->{r4:.2f}(PV={pv3:.1f}/{pv4:.1f}) "
        f"FFs={f3:.2f}->{f4:.2f}(x{fr:.2f})"
    )


def _fmt_ev(res: dict) -> str:
    ev = res["evoked_multiregion_propagation"]
    de = ev["delta_evoked_minus_spont_hz"]
    r_str = ",".join(f"R{r}={de[f'R{r}']['E']:+.2f}" for r in range(ev["n_regions"]))
    return (
        f"EV[{r_str} meanDown={ev['downstream_mean_delta_e_hz']:+.3f} "
        f"ov={ev['zero_overflows']} ok={ev['passed']}]"
    )


def _make_ledger_entry(round_name: str, res: dict, *, submission_idx: int | None = None) -> dict:
    ev = res["evoked_multiregion_propagation"]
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
                "r_e_d3": round(res["species"][sp]["d3"]["mean_rates_hz"]["E"], 3),
                "r_e_d4": round(res["species"][sp]["d4"]["mean_rates_hz"]["E"], 3),
                "r_pv_d3": round(res["species"][sp]["d3"]["mean_rates_hz"]["PV"], 3),
                "r_pv_d4": round(res["species"][sp]["d4"]["mean_rates_hz"]["PV"], 3),
            }
            for sp in CONTEST4D_SPECIES
        },
        "evoked_summary": {
            "seed": ev["seed"],
            "r0_delta_e_hz": round(ev["r0_delta_e_hz"], 3),
            "downstream_mean_delta_e_hz": round(ev["downstream_mean_delta_e_hz"], 3),
            "per_region_delta_e_hz": {
                f"R{r}": round(ev["delta_evoked_minus_spont_hz"][f"R{r}"]["E"], 3)
                for r in range(ev["n_regions"])
            },
            "zero_overflows": ev["zero_overflows"],
            "all_finite": ev["all_finite"],
            "passed": ev["passed"],
        },
    }
    if submission_idx is not None:
        entry["submission_idx"] = submission_idx
        entry["bytes_per_synapse_8reg_d5"] = {
            sp: round(res["compile_8region_d5"][sp]["bytes_per_synapse"], 5)
            for sp in CONTEST4D_SPECIES
        }
    return entry


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Contest 4D fractal brains v4 (7 gates).")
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
        help="Assemble frozen ledger, derive hidden seeds, run top public-passing candidate, write output JSON.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = build_contest4d_candidates()
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    if args.public_indices is not None and not args.finalize:
        indices = [int(x.strip()) for x in args.public_indices.split(",") if x.strip()]
        for idx in indices:
            cand = cands[idx]
            res = evaluate_contest4d_candidate(cand, CONTEST4D_PUBLIC_SEEDS)
            res["submission_idx"] = idx
            if cache_dir is not None:
                (cache_dir / f"pub_{idx}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
            print(
                f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/7 pass={res['passed']}, "
                f"{res['elapsed_s']:.1f}s) | "
                + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4D_SPECIES)
                + " | "
                + _fmt_ev(res),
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
            res = evaluate_contest4d_candidate(cand, CONTEST4D_PUBLIC_SEEDS)
            res["submission_idx"] = idx
            if cached is not None:
                cached.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        public_results.append(res)
        entry = _make_ledger_entry("public", res, submission_idx=idx)
        ledger_entries.append(entry)
        append_contest_ledger(LEDGER_PATH, entry)
        print(
            f"[PUB] {cand.name} ({res['genome_bytes']}B, {res['n_gates_passed']}/7 pass={res['passed']}, "
            f"{res['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(res, sp) for sp in CONTEST4D_SPECIES)
            + " | "
            + _fmt_ev(res),
            flush=True,
        )

    passing = sorted(
        [r for r in public_results if r["passed"]],
        key=lambda r: (r["genome_bytes"], r["submission_idx"]),
    )
    hidden_seeds = derive_c4d_hidden_seeds(
        ledger_entries,
        n_hidden=CONTEST4D_N_HIDDEN,
        lo=CONTEST4D_HIDDEN_LO,
        hi=CONTEST4D_HIDDEN_HI,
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
            hres = evaluate_contest4d_candidate(cand_map[f["name"]], hidden_seeds)
            if cached_h is not None:
                cached_h.write_text(json.dumps(hres, indent=2) + "\n", encoding="utf-8")
        hidden_results.append(hres)
        append_contest_ledger(LEDGER_PATH, _make_ledger_entry("hidden", hres))
        print(
            f"[HID] {hres['name']} ({hres['genome_bytes']}B, {hres['n_gates_passed']}/7 pass={hres['passed']}, "
            f"{hres['elapsed_s']:.1f}s) | "
            + " | ".join(_fmt_sp(hres, sp) for sp in CONTEST4D_SPECIES)
            + " | "
            + _fmt_ev(hres),
            flush=True,
        )

    winner = hidden_results[0]["name"] if (hidden_results and hidden_results[0]["passed"]) else None
    out = {
        "schema": "jdna_contest4d_fractal_brains_v4",
        "parent_lineage": "jdna_contest4c_fractal_brains_v3",
        "jaxfne_version_target": "0.5.19",
        "empirical_omission_data_accessed": False,
        "qualitative_laminar_scaffolds_only": True,
        "sim_ms": CONTEST4D_SIM_MS,
        "warmup_ms": CONTEST4D_WARMUP_MS,
        "early_start_ms_diag": CONTEST4D_EARLY_START_MS,
        "bin_ms": CONTEST4D_BIN_MS,
        "stationary_bins_per_seed": int(round((CONTEST4D_SIM_MS - CONTEST4D_WARMUP_MS) / CONTEST4D_BIN_MS)),
        "total_hidden_stationary_bins": int(
            CONTEST4D_N_HIDDEN * round((CONTEST4D_SIM_MS - CONTEST4D_WARMUP_MS) / CONTEST4D_BIN_MS)
        ),
        "frozen_gates": CONTEST4D_FROZEN_GATES,
        "n_gates": 7,
        "public_seeds": list(CONTEST4D_PUBLIC_SEEDS),
        "hidden_seeds_hash_derived": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_results": public_results,
        "finalists_selected": [f["name"] for f in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CONTEST4D_DONE elapsed={out['elapsed_s']:.1f}s winner={winner}", flush=True)


if __name__ == "__main__":
    main()
