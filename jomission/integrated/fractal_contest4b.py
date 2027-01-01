"""Contest 4B: Stationary decorrelated multi-region AdEx fractal JDNA brains (jaxfne>=0.5.20; originated on 0.5.19).

New lineage resolving the AdEx ``w=0`` adaptation warmup ramp diagnosed in Contest 4 v1
(``results/integrated_city/jdna_contest4_fractal_brains_v1.json``):
  - ``sim_ms = 750.0``, ``warmup_ms = 300.0``, ``bin_ms = 50.0`` (9 stationary 50 ms bins
    per seed instead of 6 transient-contaminated bins).
  - Diagnostic early-window ``FF`` (``50..300 ms``) logged alongside stationary ``FF``
    (``300..750 ms``) and full 15-bin (``0..750 ms``) spike-count profiles.
  - Fresh seed firewall: ``CONTEST4B_PUBLIC_SEEDS = [10401, 10402]``; any seed ``< 10400``
    raises ``RuntimeError``. Seven hidden seeds in ``[10410..10499]`` are derived from the
    SHA-256 of the frozen public candidate ledger.
  - Exact same 6 unrelaxed noncompensatory gates imported directly from ``fractal_contest4``.
  - Reuses the exact ``F0..F5`` candidates from ``build_contest4_candidates()`` with zero
    post-hoc retuning so the lineage isolates the warmup-ramp delta cleanly.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any

import numpy as np
from jaxfne.experimental_hpc.fractal_jdna import (
    FractalGenome,
    FractalSim,
    SimConfig,
    compile_genome,
)

from jomission.integrated.fractal_contest4 import (
    CONTEST4_SPECIES,
    FROZEN_GATES,
    FractalCandidate,
    build_candidate_genome,
    build_contest4_candidates,
    verify_candidate_within_region_invariance,
)
from jomission.integrated.fractal_multi_species import compact_fractal_genome_bytes

CONTEST4B_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4B_PUBLIC_SEEDS: list[int] = [10401, 10402]
CONTEST4B_SEED_FLOOR: int = 10400
CONTEST4B_HIDDEN_LO: int = 10410
CONTEST4B_HIDDEN_HI: int = 10499
CONTEST4B_N_HIDDEN: int = 7

CONTEST4B_SIM_MS: float = 750.0
CONTEST4B_WARMUP_MS: float = 300.0
CONTEST4B_EARLY_START_MS: float = 50.0
CONTEST4B_BIN_MS: float = 50.0

# Exact same 6 unrelaxed noncompensatory gates frozen prior to evaluation.
CONTEST4B_FROZEN_GATES: dict[str, Any] = dict(FROZEN_GATES)


def validate_contest4b_seeds(seeds: list[int]) -> list[int]:
    """Fresh seed firewall: forbid any seed < 10400."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4B_SEED_FLOOR:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4B seed firewall "
                f"(must be >= {CONTEST4B_SEED_FLOOR})"
            )
        out.append(sv)
    return out


def derive_c4b_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4B_N_HIDDEN,
    lo: int = CONTEST4B_HIDDEN_LO,
    hi: int = CONTEST4B_HIDDEN_HI,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < CONTEST4B_SEED_FLOOR or hi < lo or (hi - lo + 1) < n_hidden:
        raise ValueError(f"Invalid hidden seed range [{lo}..{hi}] for n_hidden={n_hidden}")
    payload = json.dumps(ledger_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    span = hi - lo + 1
    chosen: list[int] = []
    counter = 0
    while len(chosen) < n_hidden:
        h = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        counter += 1
        for i in range(0, len(h) - 1, 2):
            cand = lo + (int.from_bytes(h[i : i + 2], "big") % span)
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) == n_hidden:
                    break
    return validate_contest4b_seeds(chosen)


def build_contest4b_candidates() -> list[FractalCandidate]:
    """Reuse exact F0..F5 architectures from Contest 4 v1 (zero post-hoc retuning)."""
    return build_contest4_candidates()


def build_c4b_candidate_genome(
    cand: FractalCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 10401,
) -> FractalGenome:
    validate_contest4b_seeds([seed])
    g = build_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    return dataclasses.replace(g, name=f"c4b-{cand.name}-{species.strip().lower()}-r{region_levels}-d{d}")


def _simulate_one_seed_c4b(
    g: FractalGenome,
    *,
    sim_ms: float = CONTEST4B_SIM_MS,
    warmup_ms: float = CONTEST4B_WARMUP_MS,
    early_start_ms: float = CONTEST4B_EARLY_START_MS,
    bin_ms: float = CONTEST4B_BIN_MS,
) -> dict[str, Any]:
    net = compile_genome(g)
    n_steps = int(round(sim_ms / g.dt_ms))
    sim = FractalSim(g, SimConfig(dtype="float32", plasticity="off", max_spikes=1024))
    st = sim.init()
    _, out = sim.run(st, n_steps)
    n_spikes = np.asarray(out["n_spikes"], dtype=np.float64)
    ov_sp = int(np.sum(np.asarray(out["overflow_spikes"])))
    ov_rg = int(np.sum(np.asarray(out["overflow_range"])))

    warmup_steps = int(round(warmup_ms / g.dt_ms))
    early_start_steps = int(round(early_start_ms / g.dt_ms))
    bw = int(round(bin_ms / g.dt_ms))

    # Full 0..sim_ms binned E counts (15 bins of 50 ms at sim_ms=750)
    n_all_bins = n_spikes.shape[0] // bw
    all_bins_e = np.sum(n_spikes[: n_all_bins * bw, 0].reshape(n_all_bins, bw), axis=1)

    # Diagnostic early transient window: early_start_ms..warmup_ms (50..300 ms, 5 bins)
    early_sp = n_spikes[early_start_steps:warmup_steps, 0]
    n_early_bins = early_sp.size // bw
    if n_early_bins > 0:
        early_binned = np.sum(early_sp[: n_early_bins * bw].reshape(n_early_bins, bw), axis=1)
        early_mean_b = float(np.mean(early_binned))
        ff_early = float(np.var(early_binned) / max(1e-9, early_mean_b))
    else:
        early_binned = np.array([0.0], dtype=np.float64)
        ff_early = float("nan")

    # Stationary evaluation window: warmup_ms..sim_ms (300..750 ms, 9 bins)
    post_sp = n_spikes[warmup_steps:, :]
    dur_s = (post_sp.shape[0] * g.dt_ms) * 1e-3
    rates_hz = {
        ct.name: float(np.sum(post_sp[:, idx]) / (net.n_modules * ct.count * max(1e-9, dur_s)))
        for idx, ct in enumerate(g.module)
    }

    e_sp = post_sp[:, 0]
    nb = e_sp.size // bw
    if nb > 0:
        binned = np.sum(e_sp[: nb * bw].reshape(nb, bw), axis=1)
        mean_b = float(np.mean(binned))
        ff_e = float(np.var(binned) / max(1e-9, mean_b))
        if nb >= 3:
            t_idx = np.arange(nb, dtype=np.float64)
            slope, intercept = np.polyfit(t_idx, binned, 1)
            resid = binned - (slope * t_idx + intercept)
            ff_detrended = float(np.var(resid) / max(1e-9, mean_b))
        else:
            ff_detrended = ff_e
    else:
        binned = np.array([0.0], dtype=np.float64)
        ff_e = float("nan")
        ff_detrended = float("nan")

    return {
        "seed": int(g.seed),
        "rates_hz": rates_hz,
        "e_fano_stationary_50ms": ff_e,
        "e_fano_early_50_300ms_diag": ff_early,
        "e_fano_detrended_50ms_diag": ff_detrended,
        "n_stationary_bins": int(nb),
        "n_early_bins": int(n_early_bins),
        "mean_e_spikes_per_bin": float(np.mean(binned)),
        "var_e_spikes_per_bin": float(np.var(binned)),
        "overflow_spikes": ov_sp,
        "overflow_range": ov_rg,
        "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
        "all_finite": bool(
            all(np.isfinite(v) for v in rates_hz.values())
            and np.isfinite(ff_e)
            and np.isfinite(ff_early)
        ),
        "all_bins_e_counts": all_bins_e.tolist(),
        "early_binned_e_counts": early_binned.tolist(),
        "binned_e_counts": binned.tolist(),
    }


def evaluate_contest4b_candidate(
    cand: FractalCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4B_SIM_MS,
    warmup_ms: float = CONTEST4B_WARMUP_MS,
    early_start_ms: float = CONTEST4B_EARLY_START_MS,
    bin_ms: float = CONTEST4B_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one FractalCandidate across all 3 species (d=3, d=4) and 8-region d=5 compile."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4b_seeds(seeds)
    invariance = verify_candidate_within_region_invariance(
        cand, species="macaque", seed=valid_seeds[0]
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4B_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_c4b_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed_c4b(
                        g,
                        sim_ms=sim_ms,
                        warmup_ms=warmup_ms,
                        early_start_ms=early_start_ms,
                        bin_ms=bin_ms,
                    )
                )
            g_ref = build_c4b_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
            net_ref = compile_genome(g_ref)
            gb = compact_fractal_genome_bytes(g_ref)
            max_genome_bytes = max(max_genome_bytes, gb)
            n_syn = int(sum(r.total for r in net_ref.rules))

            mean_rates = {
                ct.name: float(np.mean([sr["rates_hz"][ct.name] for sr in seed_runs]))
                for ct in g_ref.module
            }
            per_seed_ff = [sr["e_fano_stationary_50ms"] for sr in seed_runs]
            mean_ff = float(np.mean(per_seed_ff))
            per_seed_ff_early = [sr["e_fano_early_50_300ms_diag"] for sr in seed_runs]
            mean_ff_early = float(np.mean(per_seed_ff_early))
            mean_ff_detrended = float(np.mean([sr["e_fano_detrended_50ms_diag"] for sr in seed_runs]))
            mean_all_bins_e = np.mean(
                np.asarray([sr["all_bins_e_counts"] for sr in seed_runs], dtype=np.float64),
                axis=0,
            ).tolist()
            pooled_bins = np.asarray(
                [b for sr in seed_runs for b in sr["binned_e_counts"]], dtype=np.float64
            )
            pooled_ff = float(np.var(pooled_bins) / max(1e-9, np.mean(pooled_bins)))
            pooled_early = np.asarray(
                [b for sr in seed_runs for b in sr["early_binned_e_counts"]], dtype=np.float64
            )
            pooled_ff_early = float(np.var(pooled_early) / max(1e-9, np.mean(pooled_early)))

            ov_sp = int(sum(sr["overflow_spikes"] for sr in seed_runs))
            ov_rg = int(sum(sr["overflow_range"] for sr in seed_runs))
            all_fin = bool(all(sr["all_finite"] for sr in seed_runs))

            sp_depths[f"d{d}"] = {
                "n_regions": int(2**g_ref.region_levels),
                "n_modules": int(net_ref.n_modules),
                "n_cells": int(net_ref.n_cells),
                "n_synapses": n_syn,
                "genome_bytes": int(gb),
                "bytes_per_neuron": float(gb / max(1, net_ref.n_cells)),
                "bytes_per_synapse": float(gb / max(1, n_syn)),
                "mean_rates_hz": mean_rates,
                "per_seed_e_fano_stationary_50ms": per_seed_ff,
                "mean_e_fano_stationary_50ms": mean_ff,
                "pooled_e_fano_stationary_50ms": pooled_ff,
                "per_seed_e_fano_early_50_300ms_diag": per_seed_ff_early,
                "mean_e_fano_early_50_300ms_diag": mean_ff_early,
                "pooled_e_fano_early_50_300ms_diag": pooled_ff_early,
                "mean_e_fano_detrended_50ms_diag": mean_ff_detrended,
                "mean_all_bins_e_counts_diag": mean_all_bins_e,
                "overflow_spikes": ov_sp,
                "overflow_range": ov_rg,
                "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
                "all_finite": all_fin,
            }

        r_e_d3 = sp_depths["d3"]["mean_rates_hz"]["E"]
        r_e_d4 = sp_depths["d4"]["mean_rates_hz"]["E"]
        ff_d3 = sp_depths["d3"]["mean_e_fano_stationary_50ms"]
        ff_d4 = sp_depths["d4"]["mean_e_fano_stationary_50ms"]
        ff_e3 = sp_depths["d3"]["mean_e_fano_early_50_300ms_diag"]
        ff_e4 = sp_depths["d4"]["mean_e_fano_early_50_300ms_diag"]
        species_summary[sp] = {
            **sp_depths,
            "delta_r_e_hz": float(r_e_d4 - r_e_d3),
            "abs_delta_r_e_hz": float(abs(r_e_d4 - r_e_d3)),
            "ff_ratio_d4_over_d3": float(ff_d4 / max(ff_d3, 1e-6)),
            "ff_early_ratio_d4_over_d3_diag": float(ff_e4 / max(ff_e3, 1e-6)),
            "pooled_ff_ratio_d4_over_d3": float(
                sp_depths["d4"]["pooled_e_fano_stationary_50ms"]
                / max(sp_depths["d3"]["pooled_e_fano_stationary_50ms"], 1e-6)
            ),
        }

        # 8-region (region_levels=3, d=5) compilation & compression check
        g8 = build_c4b_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
        net8 = compile_genome(g8)
        gb8 = compact_fractal_genome_bytes(g8)
        ns8 = int(sum(r.total for r in net8.rules))
        max_genome_bytes = max(max_genome_bytes, gb8)
        compile_8reg[sp] = {
            "n_regions": 8,
            "n_modules": int(net8.n_modules),
            "n_cells": int(net8.n_cells),
            "n_synapses": ns8,
            "genome_bytes": int(gb8),
            "bytes_per_neuron": float(gb8 / max(1, net8.n_cells)),
            "bytes_per_synapse": float(gb8 / max(1, ns8)),
        }

    g1_invariance = bool(invariance["exact_within_region_invariance"])
    g2_zero_ov_fin = bool(
        all(
            species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
            for sp in CONTEST4B_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3_phys_rates = bool(
        all(
            CONTEST4B_FROZEN_GATES["e_rate_min_hz"]
            <= species_summary[sp][dk]["mean_rates_hz"]["E"]
            <= CONTEST4B_FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"]
            >= CONTEST4B_FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4B_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4_rate_inv = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"]
            <= CONTEST4B_FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4B_SPECIES
        )
    )
    g5_ff_scaling = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"]
            <= CONTEST4B_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
            <= CONTEST4B_FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4B_SPECIES
        )
    )
    g6_8reg_comp = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < CONTEST4B_FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"]
            < CONTEST4B_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4B_SPECIES
        )
    )

    gates = {
        "within_region_invariance": g1_invariance,
        "zero_overflows_and_finite": g2_zero_ov_fin,
        "physiological_rates": g3_phys_rates,
        "rate_invariance_across_depth": g4_rate_inv,
        "decorrelated_fano_scaling": g5_ff_scaling,
        "8region_d5_compression": g6_8reg_comp,
    }
    passed = bool(all(gates.values()))

    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "genome_params": dataclasses.asdict(cand),
        "genome_bytes": int(max_genome_bytes),
        "seeds": valid_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "within_region_invariance": invariance,
        "species": species_summary,
        "compile_8region_d5": compile_8reg,
        "gates": gates,
        "n_gates_passed": int(sum(bool(v) for v in gates.values())),
        "passed": passed,
    }
