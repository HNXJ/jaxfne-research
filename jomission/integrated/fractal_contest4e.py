"""Contest 4E: 7-gate multi-species stationary fractal JDNA + evoked propagation (rho_ee_inter=1.0).

New lineage extending Contest 4D (``results/integrated_city/jdna_contest4d_fractal_brains_v4.json``):
  - Directly tests the Contest 4D ``enumerate_edges`` diagnosis:
      * ``rho_ee_inter = 0.5`` exponentially starved ``R0->R2`` and ``R0->R3`` (107–109 edges vs
        504 ``R0->R1`` edges) even at ``w_ee_inter_nS = 0.55 nS``.
      * Private Poisson conductance (``2100–2300 Hz x 0.6 nS``) swamped long-range evoked input.
  - Same stationary protocol: ``sim_ms = 1000.0``, ``warmup_ms = 300.0``, ``bin_ms = 50.0``
    (14 stationary 50 ms bins per seed = 98 bins across 7 hidden seeds).
  - Fresh seed firewall: ``CONTEST4E_PUBLIC_SEEDS = [11301, 11302]``; any seed ``< 11300``
    raises ``RuntimeError``. Seven hidden seeds in ``[11310..11399]`` are derived from the
    SHA-256 of the frozen public candidate ledger.
  - Exact same 7 unrelaxed noncompensatory gates frozen in ``CONTEST4D_FROZEN_GATES``.
  - Candidates ``J0..J5``:
      * ``J0_C4D_H1_Carryover``: exact C4D ``H1_InterEE_018_k2`` carryover (``rho_ee_inter = 0.5``),
        expected to pass 6/7 and fail Gate 7 as negative control.
      * ``J1..J5``: ``rho_ee_inter = 1.0``, trimmed private Poisson conductance
        (``ext_rate_hz`` ``700..1100 Hz``, ``ext_weight_nS`` ``0.30..0.40 nS`` with raised
        ``i_ext_pA``), inter-region ``E->E`` sweep (``k0 = 2.5..4.0``, ``w = 0.40..0.85 nS``,
        ``rho = 1.0``), and balanced local ``PV->E``/``PV->PV``/``SOM->E`` (``rho = 0.0``).
  - Logs ``enumerate_edges`` inter-region edge counts (``R0->R0``, ``R0->R1``, ``R0->R2``,
    ``R0->R3``) directly inside each candidate's JSON record.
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
    compile_genome,
    enumerate_edges,
)

from jomission.integrated.fractal_contest4 import (
    CONTEST4_SPECIES,
    FractalCandidate,
    build_candidate_genome,
    verify_candidate_within_region_invariance,
)
from jomission.integrated.fractal_contest4c import _simulate_one_seed_c4c
from jomission.integrated.fractal_contest4d import (
    CONTEST4D_EVOKED_D,
    CONTEST4D_EVOKED_DRIVE_BOOST_PA,
    CONTEST4D_EVOKED_REGION_LEVELS,
    CONTEST4D_EVOKED_SPECIES,
    CONTEST4D_EVOKED_STIM_MS,
    CONTEST4D_EVOKED_WARMUP_MS,
    CONTEST4D_FROZEN_GATES,
    build_contest4d_candidates,
    run_evoked_multiregion_propagation_c4d,
)
from jomission.integrated.fractal_multi_species import compact_fractal_genome_bytes

CONTEST4E_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4E_PUBLIC_SEEDS: list[int] = [11301, 11302]
CONTEST4E_SEED_FLOOR: int = 11300
CONTEST4E_HIDDEN_LO: int = 11310
CONTEST4E_HIDDEN_HI: int = 11399
CONTEST4E_N_HIDDEN: int = 7

CONTEST4E_SIM_MS: float = 1000.0
CONTEST4E_WARMUP_MS: float = 300.0
CONTEST4E_EARLY_START_MS: float = 50.0
CONTEST4E_BIN_MS: float = 50.0

CONTEST4E_EVOKED_SPECIES: str = CONTEST4D_EVOKED_SPECIES
CONTEST4E_EVOKED_D: int = CONTEST4D_EVOKED_D
CONTEST4E_EVOKED_REGION_LEVELS: int = CONTEST4D_EVOKED_REGION_LEVELS
CONTEST4E_EVOKED_WARMUP_MS: float = CONTEST4D_EVOKED_WARMUP_MS
CONTEST4E_EVOKED_STIM_MS: float = CONTEST4D_EVOKED_STIM_MS
CONTEST4E_EVOKED_DRIVE_BOOST_PA: float = CONTEST4D_EVOKED_DRIVE_BOOST_PA

# Exact same 7 unrelaxed noncompensatory gates as Contest 4D (NEVER relax).
CONTEST4E_FROZEN_GATES: dict[str, Any] = dict(CONTEST4D_FROZEN_GATES)


def validate_contest4e_seeds(seeds: list[int]) -> list[int]:
    """Fresh seed firewall: forbid any seed < 11300."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4E_SEED_FLOOR:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4E seed firewall "
                f"(must be >= {CONTEST4E_SEED_FLOOR})"
            )
        out.append(sv)
    return out


def derive_c4e_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4E_N_HIDDEN,
    lo: int = CONTEST4E_HIDDEN_LO,
    hi: int = CONTEST4E_HIDDEN_HI,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < CONTEST4E_SEED_FLOOR or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4e_seeds(chosen)


def build_contest4e_candidates() -> list[FractalCandidate]:
    """Six Contest 4E candidates: J0 neg control (C4D H1) + J1..J5 (rho_ee_inter=1.0, trimmed Poisson)."""
    c4d = {c.name: c for c in build_contest4d_candidates()}
    j0 = dataclasses.replace(
        c4d["H1_InterEE_018_k2"],
        name="J0_C4D_H1_Carryover",
        parent="H1_InterEE_018_k2",
        notes=(
            "Exact Contest 4D H1_InterEE_018_k2 carryover (rho_ee_inter=0.5, 0.18 nS); "
            "negative control expected to pass 6/7 and fail evoked_multiregion_propagation."
        ),
    )
    j1 = FractalCandidate(
        name="J1_Rho1_TrimPois_Inter040_k25",
        parent="J0_C4D_H1_Carryover",
        notes="rho_ee_inter=1.0, trimmed Poisson (1100 Hz x 0.40 nS E), raised DC, inter E->E 0.40 nS (k0=2.5).",
        i_ext_e_pA=150.0,
        i_ext_pv_pA=95.0,
        i_ext_som_pA=70.0,
        i_ext_vip_pA=65.0,
        i_jitter_e=0.28,
        i_jitter_inh=0.20,
        ext_rate_e_hz=1100.0,
        ext_weight_e_nS=0.40,
        ext_rate_pv_hz=900.0,
        ext_weight_pv_nS=0.40,
        ext_rate_som_hz=450.0,
        ext_weight_som_nS=0.35,
        ext_rate_vip_hz=350.0,
        ext_weight_vip_nS=0.35,
        k_ee=24.0,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10.0,
        w_epv_nS=0.07,
        k_pve=6.0,
        w_pve_nS=1.10,
        k_pvpv=4.0,
        w_pvpv_nS=1.20,
        k_esom=4.0,
        w_esom_nS=0.06,
        k_some=2.0,
        w_some_nS=0.50,
        k_vipsom=2.0,
        w_vipsom_nS=0.40,
        k_ee_inter=2.5,
        w_ee_inter_nS=0.40,
        rho_ee_inter=1.0,
        receptor_tau_ms=(3.0, 3.0),
        w_jitter=0.5,
    )
    j2 = FractalCandidate(
        name="J2_Rho1_TrimPois_Inter055_k30",
        parent="J1_Rho1_TrimPois_Inter040_k25",
        notes="rho_ee_inter=1.0, trimmed Poisson (1000 Hz x 0.36 nS E), inter E->E 0.55 nS (k0=3.0).",
        i_ext_e_pA=165.0,
        i_ext_pv_pA=100.0,
        i_ext_som_pA=70.0,
        i_ext_vip_pA=65.0,
        i_jitter_e=0.28,
        i_jitter_inh=0.20,
        ext_rate_e_hz=1000.0,
        ext_weight_e_nS=0.36,
        ext_rate_pv_hz=850.0,
        ext_weight_pv_nS=0.38,
        ext_rate_som_hz=400.0,
        ext_weight_som_nS=0.35,
        ext_rate_vip_hz=350.0,
        ext_weight_vip_nS=0.35,
        k_ee=24.0,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10.0,
        w_epv_nS=0.07,
        k_pve=6.0,
        w_pve_nS=1.15,
        k_pvpv=4.0,
        w_pvpv_nS=1.20,
        k_esom=4.0,
        w_esom_nS=0.06,
        k_some=2.0,
        w_some_nS=0.50,
        k_vipsom=2.0,
        w_vipsom_nS=0.40,
        k_ee_inter=3.0,
        w_ee_inter_nS=0.55,
        rho_ee_inter=1.0,
        receptor_tau_ms=(3.0, 3.0),
        w_jitter=0.5,
    )
    j3 = FractalCandidate(
        name="J3_Rho1_TrimPois_Inter065_k35",
        parent="J2_Rho1_TrimPois_Inter055_k30",
        notes="rho_ee_inter=1.0, trimmed Poisson (900 Hz x 0.34 nS E), inter E->E 0.65 nS (k0=3.5), PV->E=1.20 nS.",
        i_ext_e_pA=175.0,
        i_ext_pv_pA=105.0,
        i_ext_som_pA=70.0,
        i_ext_vip_pA=65.0,
        i_jitter_e=0.28,
        i_jitter_inh=0.20,
        ext_rate_e_hz=900.0,
        ext_weight_e_nS=0.34,
        ext_rate_pv_hz=800.0,
        ext_weight_pv_nS=0.35,
        ext_rate_som_hz=400.0,
        ext_weight_som_nS=0.32,
        ext_rate_vip_hz=350.0,
        ext_weight_vip_nS=0.32,
        k_ee=24.0,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10.0,
        w_epv_nS=0.07,
        k_pve=6.0,
        w_pve_nS=1.20,
        k_pvpv=4.0,
        w_pvpv_nS=1.20,
        k_esom=4.0,
        w_esom_nS=0.06,
        k_some=2.0,
        w_some_nS=0.50,
        k_vipsom=2.0,
        w_vipsom_nS=0.40,
        k_ee_inter=3.5,
        w_ee_inter_nS=0.65,
        rho_ee_inter=1.0,
        receptor_tau_ms=(3.0, 3.0),
        w_jitter=0.5,
    )
    j4 = FractalCandidate(
        name="J4_Rho1_TrimPois_Inter075_k35",
        parent="J3_Rho1_TrimPois_Inter065_k35",
        notes="rho_ee_inter=1.0, trimmed Poisson (800 Hz x 0.32 nS E), inter E->E 0.75 nS (k0=3.5), PV->E=1.25 nS.",
        i_ext_e_pA=185.0,
        i_ext_pv_pA=110.0,
        i_ext_som_pA=70.0,
        i_ext_vip_pA=65.0,
        i_jitter_e=0.28,
        i_jitter_inh=0.20,
        ext_rate_e_hz=800.0,
        ext_weight_e_nS=0.32,
        ext_rate_pv_hz=750.0,
        ext_weight_pv_nS=0.35,
        ext_rate_som_hz=350.0,
        ext_weight_som_nS=0.32,
        ext_rate_vip_hz=300.0,
        ext_weight_vip_nS=0.32,
        k_ee=24.0,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10.0,
        w_epv_nS=0.07,
        k_pve=6.0,
        w_pve_nS=1.25,
        k_pvpv=4.0,
        w_pvpv_nS=1.25,
        k_esom=4.0,
        w_esom_nS=0.06,
        k_some=2.0,
        w_some_nS=0.50,
        k_vipsom=2.0,
        w_vipsom_nS=0.40,
        k_ee_inter=3.5,
        w_ee_inter_nS=0.75,
        rho_ee_inter=1.0,
        receptor_tau_ms=(3.0, 3.0),
        w_jitter=0.5,
    )
    j5 = FractalCandidate(
        name="J5_Rho1_TrimPois_Inter085_k40",
        parent="J4_Rho1_TrimPois_Inter075_k35",
        notes="rho_ee_inter=1.0, trimmed Poisson (700 Hz x 0.30 nS E), inter E->E 0.85 nS (k0=4.0), PV->E=1.30 nS.",
        i_ext_e_pA=195.0,
        i_ext_pv_pA=115.0,
        i_ext_som_pA=70.0,
        i_ext_vip_pA=65.0,
        i_jitter_e=0.28,
        i_jitter_inh=0.20,
        ext_rate_e_hz=700.0,
        ext_weight_e_nS=0.30,
        ext_rate_pv_hz=700.0,
        ext_weight_pv_nS=0.32,
        ext_rate_som_hz=350.0,
        ext_weight_som_nS=0.30,
        ext_rate_vip_hz=300.0,
        ext_weight_vip_nS=0.30,
        k_ee=24.0,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10.0,
        w_epv_nS=0.08,
        k_pve=6.0,
        w_pve_nS=1.30,
        k_pvpv=4.0,
        w_pvpv_nS=1.30,
        k_esom=4.0,
        w_esom_nS=0.06,
        k_some=2.0,
        w_some_nS=0.50,
        k_vipsom=2.0,
        w_vipsom_nS=0.40,
        k_ee_inter=4.0,
        w_ee_inter_nS=0.85,
        rho_ee_inter=1.0,
        receptor_tau_ms=(3.0, 3.0),
        w_jitter=0.5,
    )
    return [j0, j1, j2, j3, j4, j5]


def build_c4e_candidate_genome(
    cand: FractalCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 11301,
) -> FractalGenome:
    validate_contest4e_seeds([seed])
    g = build_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    return dataclasses.replace(g, name=f"c4e-{cand.name}-{species.strip().lower()}-r{region_levels}-d{d}")


def summarize_interregion_edges_c4e(
    cand: FractalCandidate,
    *,
    species: str = CONTEST4E_EVOKED_SPECIES,
    d: int = CONTEST4E_EVOKED_D,
    region_levels: int = CONTEST4E_EVOKED_REGION_LEVELS,
    seed: int = 11301,
) -> dict[str, Any]:
    """Summarize compiled ``enumerate_edges`` projections from Region 0 to R0..R3."""
    validate_contest4e_seeds([seed])
    g = build_c4e_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    net = compile_genome(g)
    edges = enumerate_edges(g)
    n_regions = int(2**region_levels)
    cells_per_region = int((net.n_modules // n_regions) * net.n_mod)
    pre_reg = edges["pre"] // cells_per_region
    post_reg = edges["post"] // cells_per_region
    weights = np.asarray(edges["weight_units"], dtype=np.float64)

    projections: dict[str, dict[str, float | int]] = {}
    for r in range(n_regions):
        mask = (pre_reg == 0) & (post_reg == r)
        w_sub = weights[mask]
        projections[f"R0->R{r}"] = {
            "n_edges": int(np.sum(mask)),
            "mean_weight_units": float(np.mean(w_sub)) if w_sub.size > 0 else 0.0,
            "sum_weight_units": float(np.sum(w_sub)) if w_sub.size > 0 else 0.0,
        }
    return {
        "species": species,
        "d": int(d),
        "region_levels": int(region_levels),
        "n_regions": n_regions,
        "n_cells": int(net.n_cells),
        "n_modules": int(net.n_modules),
        "seed": int(seed),
        "rho_ee_inter": float(cand.rho_ee_inter),
        "k_ee_inter": float(cand.k_ee_inter),
        "w_ee_inter_nS": float(cand.w_ee_inter_nS),
        "projections": projections,
    }


def run_evoked_multiregion_propagation_c4e(
    cand: FractalCandidate,
    *,
    species: str = CONTEST4E_EVOKED_SPECIES,
    d: int = CONTEST4E_EVOKED_D,
    region_levels: int = CONTEST4E_EVOKED_REGION_LEVELS,
    seed: int = 11301,
    warmup_ms: float = CONTEST4E_EVOKED_WARMUP_MS,
    stim_ms: float = CONTEST4E_EVOKED_STIM_MS,
    drive_boost_pA: float = CONTEST4E_EVOKED_DRIVE_BOOST_PA,
) -> dict[str, Any]:
    """Gate 7 wrapper enforcing Contest 4E seed firewall (>= 11300)."""
    validate_contest4e_seeds([seed])
    return run_evoked_multiregion_propagation_c4d(
        cand,
        species=species,
        d=d,
        region_levels=region_levels,
        seed=seed,
        warmup_ms=warmup_ms,
        stim_ms=stim_ms,
        drive_boost_pA=drive_boost_pA,
    )


def evaluate_contest4e_candidate(
    cand: FractalCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4E_SIM_MS,
    warmup_ms: float = CONTEST4E_WARMUP_MS,
    early_start_ms: float = CONTEST4E_EARLY_START_MS,
    bin_ms: float = CONTEST4E_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one FractalCandidate against all 7 unrelaxed Contest 4E gates."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4e_seeds(seeds)
    invariance = verify_candidate_within_region_invariance(
        cand, species="macaque", seed=valid_seeds[0]
    )
    edge_summary = summarize_interregion_edges_c4e(
        cand,
        species=CONTEST4E_EVOKED_SPECIES,
        d=CONTEST4E_EVOKED_D,
        region_levels=CONTEST4E_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4E_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_c4e_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed_c4c(
                        g,
                        sim_ms=sim_ms,
                        warmup_ms=warmup_ms,
                        early_start_ms=early_start_ms,
                        bin_ms=bin_ms,
                    )
                )
            g_ref = build_c4e_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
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

        g8 = build_c4e_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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

    # Gate 7: matched-seed evoked multi-region propagation on macaque 4-region d=3 brain.
    evoked_prop = run_evoked_multiregion_propagation_c4e(
        cand,
        species=CONTEST4E_EVOKED_SPECIES,
        d=CONTEST4E_EVOKED_D,
        region_levels=CONTEST4E_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
        warmup_ms=CONTEST4E_EVOKED_WARMUP_MS,
        stim_ms=CONTEST4E_EVOKED_STIM_MS,
        drive_boost_pA=CONTEST4E_EVOKED_DRIVE_BOOST_PA,
    )

    g1_invariance = bool(invariance["exact_within_region_invariance"])
    g2_zero_ov_fin = bool(
        all(
            species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
            for sp in CONTEST4E_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3_phys_rates = bool(
        all(
            CONTEST4E_FROZEN_GATES["e_rate_min_hz"]
            <= species_summary[sp][dk]["mean_rates_hz"]["E"]
            <= CONTEST4E_FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"]
            >= CONTEST4E_FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4E_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4_rate_inv = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"]
            <= CONTEST4E_FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4E_SPECIES
        )
    )
    g5_ff_scaling = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"]
            <= CONTEST4E_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
            <= CONTEST4E_FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4E_SPECIES
        )
    )
    g6_8reg_comp = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < CONTEST4E_FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"]
            < CONTEST4E_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4E_SPECIES
        )
    )
    g7_evoked_prop = bool(evoked_prop["passed"])

    gates = {
        "within_region_invariance": g1_invariance,
        "zero_overflows_and_finite": g2_zero_ov_fin,
        "physiological_rates": g3_phys_rates,
        "rate_invariance_across_depth": g4_rate_inv,
        "decorrelated_fano_scaling": g5_ff_scaling,
        "8region_d5_compression": g6_8reg_comp,
        "evoked_multiregion_propagation": g7_evoked_prop,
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
        "interregion_edges_macaque_d3": edge_summary,
        "species": species_summary,
        "compile_8region_d5": compile_8reg,
        "evoked_multiregion_propagation": evoked_prop,
        "gates": gates,
        "n_gates_passed": int(sum(bool(v) for v in gates.values())),
        "passed": passed,
    }
