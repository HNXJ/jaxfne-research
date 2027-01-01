"""Contest 4C: Multi-species stationary fractal JDNA brains + evoked propagation (jaxfne>=0.5.20; originated on 0.5.19).

New lineage extending Contest 4B (``results/integrated_city/jdna_contest4b_fractal_brains_v2.json``):
  - Tighter stationary protocol: ``sim_ms = 1000.0``, ``warmup_ms = 300.0``, ``bin_ms = 50.0``
    (**14 stationary 50 ms bins per seed** = 98 bins across 7 hidden seeds, cutting Fano-ratio
    sampling noise vs Contest 4B's 9 bins/seed).
  - Still logs diagnostic early-window ``FF`` (``50..300 ms``, 5 bins) alongside stationary
    ``FF`` (``300..1000 ms``, 14 bins) and full 20-bin (``0..1000 ms``) spike-count profiles.
  - Fresh seed firewall: ``CONTEST4C_PUBLIC_SEEDS = [10701, 10702]``; any seed ``< 10700``
    raises ``RuntimeError``. Seven hidden seeds in ``[10710..10799]`` are derived from the
    SHA-256 of the frozen public candidate ledger.
  - Exact same 6 unrelaxed noncompensatory gates imported verbatim from
    ``fractal_contest4.FROZEN_GATES``.
  - Candidates ``G0..G5``:
      * ``G0_v1_Baseline_NegCtrl`` (C4/C4B ``F0`` negative control)
      * ``G1_C4B_F2_Carryover`` (C4B ``F2`` carryover)
      * ``G2_C4B_F5_Dense_PV_SOM`` (C4B ``F5`` carryover)
      * ``G3_Compact_Dense_PV_SOM``, ``G4_Compact_HighPV_LowEE``, ``G5_Compact_AI_3Species``:
        streamlined ``< 1640 B`` dense local ``PV->E``/``PV->PV``/``SOM->E`` architectures.
  - Post-contest evoked multi-region propagation diagnostic (matched-seed spontaneous vs
    Region-0 external-drive-elevated comparison on the 4-region ``macaque`` ``d=3`` brain).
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

CONTEST4C_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4C_PUBLIC_SEEDS: list[int] = [10701, 10702]
CONTEST4C_SEED_FLOOR: int = 10700
CONTEST4C_HIDDEN_LO: int = 10710
CONTEST4C_HIDDEN_HI: int = 10799
CONTEST4C_N_HIDDEN: int = 7

CONTEST4C_SIM_MS: float = 1000.0
CONTEST4C_WARMUP_MS: float = 300.0
CONTEST4C_EARLY_START_MS: float = 50.0
CONTEST4C_BIN_MS: float = 50.0

# Exact same 6 unrelaxed noncompensatory gates imported verbatim from fractal_contest4.
CONTEST4C_FROZEN_GATES: dict[str, Any] = dict(FROZEN_GATES)


def validate_contest4c_seeds(seeds: list[int]) -> list[int]:
    """Fresh seed firewall: forbid any seed < 10700."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4C_SEED_FLOOR:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4C seed firewall "
                f"(must be >= {CONTEST4C_SEED_FLOOR})"
            )
        out.append(sv)
    return out


def derive_c4c_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4C_N_HIDDEN,
    lo: int = CONTEST4C_HIDDEN_LO,
    hi: int = CONTEST4C_HIDDEN_HI,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < CONTEST4C_SEED_FLOOR or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4c_seeds(chosen)


def build_contest4c_candidates() -> list[FractalCandidate]:
    """Six Contest 4C candidates: G0 neg control + G1/G2 carryovers + G3..G5 compact dense."""
    base = {c.name: c for c in build_contest4_candidates()}
    g0 = dataclasses.replace(
        base["F0_v1_Baseline_NegCtrl"],
        name="G0_v1_Baseline_NegCtrl",
        parent="root",
        notes="Exact v1/C4/C4B F0 negative control; expected to fail decorrelated_fano_scaling and 8region_d5_compression.",
    )
    g1 = dataclasses.replace(
        base["F2_Balanced_AI_FastPV"],
        name="G1_C4B_F2_Carryover",
        parent="F2_Balanced_AI_FastPV",
        notes="Exact C4B F2 carryover (5/6 on C4B hidden seeds; human ratio 1.705 with 9 bins/seed).",
    )
    g2 = dataclasses.replace(
        base["F5_Balanced_Dense_LocalPV_SOM"],
        name="G2_C4B_F5_Dense_PV_SOM",
        parent="F5_Balanced_Dense_LocalPV_SOM",
        notes="Exact C4B F5 carryover (1650 B, 6/6 public in C4B, FF_stat 0.485..0.861, 0.0194..0.0238 B/syn).",
    )
    # Compact (< 1640 B) dense local PV->E / PV->PV / SOM->E architectures using clean 1-digit params.
    g3 = FractalCandidate(
        name="G3_Compact_Dense_PV_SOM",
        parent="G2_C4B_F5_Dense_PV_SOM",
        notes="Compact <1640 B dense local PV/SOM architecture (F5-family with streamlined biophysical values).",
        i_ext_e_pA=40,
        i_ext_pv_pA=50,
        i_ext_som_pA=50,
        i_ext_vip_pA=50,
        i_jitter_e=0.26,
        i_jitter_inh=0.2,
        ext_rate_e_hz=1800,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1100,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=450,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=350,
        ext_weight_vip_nS=0.4,
        k_ee=24,
        w_ee_nS=0.03,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.07,
        k_pve=5,
        w_pve_nS=1.1,
        k_pvpv=3,
        w_pvpv_nS=1.1,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=10,
        w_ee_inter_nS=0.01,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3.5, 3),
        w_jitter=0.5,
    )
    g4 = FractalCandidate(
        name="G4_Compact_HighPV_LowEE",
        parent="G2_C4B_F5_Dense_PV_SOM",
        notes="Compact <1640 B high-PV, weak-EE dense local circuit for low FF_stat (<1.2) and flat depth ratio.",
        i_ext_e_pA=20,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2000,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1300,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=26,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.07,
        k_pve=6,
        w_pve_nS=1.2,
        k_pvpv=4,
        w_pvpv_nS=1.2,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=10,
        w_ee_inter_nS=0.01,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    g5 = FractalCandidate(
        name="G5_Compact_AI_3Species",
        parent="G4_Compact_HighPV_LowEE",
        notes="Compact <1640 B zero-DC ultra-AI dense balanced 3-species architecture (<0.025 B/syn at 8reg d=5).",
        i_ext_e_pA=0,
        i_ext_pv_pA=30,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.3,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2100,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1200,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=28,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=12,
        w_epv_nS=0.06,
        k_pve=6,
        w_pve_nS=1.1,
        k_pvpv=4,
        w_pvpv_nS=1.1,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=12,
        w_ee_inter_nS=0.01,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    return [g0, g1, g2, g3, g4, g5]


def build_c4c_candidate_genome(
    cand: FractalCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 10701,
) -> FractalGenome:
    validate_contest4c_seeds([seed])
    g = build_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    return dataclasses.replace(g, name=f"c4c-{cand.name}-{species.strip().lower()}-r{region_levels}-d{d}")


def _simulate_one_seed_c4c(
    g: FractalGenome,
    *,
    sim_ms: float = CONTEST4C_SIM_MS,
    warmup_ms: float = CONTEST4C_WARMUP_MS,
    early_start_ms: float = CONTEST4C_EARLY_START_MS,
    bin_ms: float = CONTEST4C_BIN_MS,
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

    # Full 0..sim_ms binned E counts (20 bins of 50 ms at sim_ms=1000)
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

    # Stationary evaluation window: warmup_ms..sim_ms (300..1000 ms, 14 bins)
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


def evaluate_contest4c_candidate(
    cand: FractalCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4C_SIM_MS,
    warmup_ms: float = CONTEST4C_WARMUP_MS,
    early_start_ms: float = CONTEST4C_EARLY_START_MS,
    bin_ms: float = CONTEST4C_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one FractalCandidate across all 3 species (d=3, d=4) and 8-region d=5 compile."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4c_seeds(seeds)
    invariance = verify_candidate_within_region_invariance(
        cand, species="macaque", seed=valid_seeds[0]
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4C_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_c4c_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed_c4c(
                        g,
                        sim_ms=sim_ms,
                        warmup_ms=warmup_ms,
                        early_start_ms=early_start_ms,
                        bin_ms=bin_ms,
                    )
                )
            g_ref = build_c4c_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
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
                "n_stationary_bins_per_seed": int(seed_runs[0]["n_stationary_bins"]),
                "total_stationary_bins": int(sum(sr["n_stationary_bins"] for sr in seed_runs)),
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
        g8 = build_c4c_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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
            for sp in CONTEST4C_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3_phys_rates = bool(
        all(
            CONTEST4C_FROZEN_GATES["e_rate_min_hz"]
            <= species_summary[sp][dk]["mean_rates_hz"]["E"]
            <= CONTEST4C_FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"]
            >= CONTEST4C_FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4C_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4_rate_inv = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"]
            <= CONTEST4C_FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4C_SPECIES
        )
    )
    g5_ff_scaling = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"]
            <= CONTEST4C_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
            <= CONTEST4C_FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4C_SPECIES
        )
    )
    g6_8reg_comp = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < CONTEST4C_FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"]
            < CONTEST4C_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4C_SPECIES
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


def run_evoked_multiregion_propagation(
    cand: FractalCandidate,
    *,
    species: str = "macaque",
    d: int = 3,
    region_levels: int = 2,
    seed: int = 10701,
    warmup_ms: float = 300.0,
    stim_ms: float = 300.0,
    drive_boost_pA: float = 150.0,
) -> dict[str, Any]:
    """Matched-seed spontaneous vs Region-0 E-drive-elevated propagation diagnostic.

    Runs two matched-seed trajectories on the 4-region ``macaque`` ``d=3`` fractal brain:
      1. Spontaneous baseline (unchanged ``i_ext`` for ``warmup_ms + stim_ms``).
      2. Evoked condition (unchanged ``i_ext`` during ``warmup_ms``, then ``+drive_boost_pA``
         added exclusively to Region-0 excitatory ``E`` cells during ``stim_ms``).

    Measures per-region ``E`` and ``PV`` firing rates during ``stim_ms``, verifying both
    Region-0 rate elevation and downstream (Regions 1..3) inter-region response with zero
    overflows.
    """
    validate_contest4c_seeds([seed])
    import jax.numpy as jnp

    g = build_c4c_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    net = compile_genome(g)
    n_regions = int(2**region_levels)
    mods_per_reg = int(net.n_modules // n_regions)
    warmup_steps = int(round(warmup_ms / g.dt_ms))
    stim_steps = int(round(stim_ms / g.dt_ms))
    dur_s = (stim_steps * g.dt_ms) * 1e-3

    # Build Region-0 E-cell boolean mask in global cell index space.
    mod_idx = np.repeat(np.arange(net.n_modules, dtype=np.int32), net.n_mod)
    reg_idx = mod_idx // mods_per_reg
    tidx = np.tile(np.repeat(np.arange(len(g.module), dtype=np.int32), net.type_count), net.n_modules)
    r0_e_mask = (reg_idx == 0) & (tidx == 0)

    def _run_condition(*, boost_pA: float) -> dict[str, Any]:
        sim = FractalSim(g, SimConfig(dtype="float32", plasticity="off", max_spikes=1024))
        st = sim.init()
        # Warmup phase (identical across conditions)
        st, out_w = sim.run(st, warmup_steps)
        mc_pre = np.asarray(st["mod_counts"], dtype=np.float64).copy()
        ov_sp = int(np.sum(np.asarray(out_w["overflow_spikes"])))
        ov_rg = int(np.sum(np.asarray(out_w["overflow_range"])))

        # Apply Region-0 E drive boost strictly after warmup
        if boost_pA != 0.0:
            new_i_ext = np.asarray(st["i_ext"], dtype=np.float64).copy()
            new_i_ext[r0_e_mask] += boost_pA
            st = {**st, "i_ext": jnp.asarray(new_i_ext, sim.dtype)}

        st, out_s = sim.run(st, stim_steps)
        mc_post = np.asarray(st["mod_counts"], dtype=np.float64)
        mc_stim = mc_post - mc_pre
        ov_sp += int(np.sum(np.asarray(out_s["overflow_spikes"])))
        ov_rg += int(np.sum(np.asarray(out_s["overflow_range"])))

        per_reg_rates: dict[str, dict[str, float]] = {}
        for r in range(n_regions):
            m0, m1 = r * mods_per_reg, (r + 1) * mods_per_reg
            reg_counts = np.sum(mc_stim[m0:m1, :], axis=0)
            per_reg_rates[f"R{r}"] = {
                ct.name: float(reg_counts[idx] / (mods_per_reg * ct.count * max(1e-9, dur_s)))
                for idx, ct in enumerate(g.module)
            }
        return {
            "per_region_rates_hz": per_reg_rates,
            "overflow_spikes": ov_sp,
            "overflow_range": ov_rg,
            "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
        }

    t0 = time.perf_counter()
    spont = _run_condition(boost_pA=0.0)
    evoked = _run_condition(boost_pA=drive_boost_pA)

    deltas: dict[str, dict[str, float]] = {}
    for r in range(n_regions):
        rk = f"R{r}"
        deltas[rk] = {
            ct.name: float(
                evoked["per_region_rates_hz"][rk][ct.name]
                - spont["per_region_rates_hz"][rk][ct.name]
            )
            for ct in g.module
        }

    r0_delta_e = deltas["R0"]["E"]
    downstream_deltas_e = [deltas[f"R{r}"]["E"] for r in range(1, n_regions)]
    downstream_max_abs_delta_e = float(max(abs(v) for v in downstream_deltas_e)) if downstream_deltas_e else 0.0
    downstream_mean_delta_e = float(np.mean(downstream_deltas_e)) if downstream_deltas_e else 0.0
    all_finite = bool(
        all(
            np.isfinite(evoked["per_region_rates_hz"][f"R{r}"][ct.name])
            and np.isfinite(spont["per_region_rates_hz"][f"R{r}"][ct.name])
            for r in range(n_regions)
            for ct in g.module
        )
    )
    zero_ov = bool(spont["zero_overflows"] and evoked["zero_overflows"])

    return {
        "candidate_name": cand.name,
        "species": species,
        "d": int(d),
        "region_levels": int(region_levels),
        "n_regions": n_regions,
        "n_modules": int(net.n_modules),
        "n_cells": int(net.n_cells),
        "r0_e_cells_stimulated": int(np.sum(r0_e_mask)),
        "seed": int(seed),
        "warmup_ms": float(warmup_ms),
        "stim_ms": float(stim_ms),
        "drive_boost_pA": float(drive_boost_pA),
        "elapsed_s": float(time.perf_counter() - t0),
        "spontaneous": spont,
        "evoked": evoked,
        "delta_evoked_minus_spont_hz": deltas,
        "r0_delta_e_hz": float(r0_delta_e),
        "downstream_mean_delta_e_hz": downstream_mean_delta_e,
        "downstream_max_abs_delta_e_hz": downstream_max_abs_delta_e,
        "r0_elevated": bool(r0_delta_e > 0.0),
        "downstream_responded": bool(downstream_max_abs_delta_e > 0.0),
        "zero_overflows": zero_ov,
        "all_finite": all_finite,
        "passed": bool(r0_delta_e > 0.0 and downstream_max_abs_delta_e > 0.0 and zero_ov and all_finite),
    }
