"""Contest 4F: 7-gate multi-species stationary fractal JDNA + long-range E->PV inhibition.

New lineage extending Contest 4E (``results/integrated_city/jdna_contest4e_fractal_brains_v5.json``):
  - Tests the Contest 4E recommendation directly: pair long-range ``E->E``
    (``rho_ee_inter = 1.0``, ``first_level = 1``) with long-range feedforward
    ``Conn("E", "PV", ..., rho=1.0, first_level=1)`` to quench spontaneous
    ``FF_stat`` growth across depth (Gate 5: ``FF_d4 / FF_d3 <= 1.40``, ``FF_d4 <= 15.0``)
    while preserving downstream evoked propagation (Gate 7: ``meanDown dE >= +0.25 Hz``).
  - Same stationary protocol: ``sim_ms = 1000.0``, ``warmup_ms = 300.0``, ``bin_ms = 50.0``.
  - Fresh seed firewall: ``CONTEST4F_PUBLIC_SEEDS = [11401, 11402]``; seeds must lie in
    ``[11400..11999]`` (forbids all prior contests and ``[12127..12534]`` roadmap seeds).
    Seven hidden seeds in ``[11410..11499]`` are derived from the SHA-256 of the frozen
    public candidate ledger.
  - Exact same 7 unrelaxed noncompensatory gates frozen in ``CONTEST4D_FROZEN_GATES``.
  - Six candidates ``K0..K5`` (``gcd``-aligned ``k=36.0`` local x inter-region ``E->PV``
    factorial on Contest 4E ``J5_Rho1_TrimPois_Inter085_k40``):
      * ``K0_C4E_J5_NoEPV_Baseline``: exact C4E ``J5`` (``k_epv=10`` dropped in mac/hum;
        zero inter-region ``E->PV``).
      * ``K1_J5_LocalEPV36_w008``: realizable local ``E->PV`` (``k=36, w=0.08 nS``) only.
      * ``K2..K3``: inter-region ``E->PV`` only (``k=36, w=0.04 / 0.10 nS, rho=1.0``).
      * ``K4..K5``: both local + inter-region ``E->PV`` (``0.08/0.04`` and ``0.12/0.10 nS``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from jaxfne.experimental_hpc.fractal_jdna import (
    Conn,
    FractalGenome,
    FractalSim,
    SimConfig,
    compile_genome,
    enumerate_edges,
)

from jomission.integrated.fractal_contest4 import (
    CONTEST4_SPECIES,
    FractalCandidate,
    build_candidate_genome,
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
)
from jomission.integrated.fractal_contest4e import build_contest4e_candidates
from jomission.integrated.fractal_multi_species import compact_fractal_genome_bytes

CONTEST4F_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4F_PUBLIC_SEEDS: list[int] = [11401, 11402]
CONTEST4F_SEED_FLOOR: int = 11400
CONTEST4F_SEED_CEIL: int = 11999
CONTEST4F_HIDDEN_LO: int = 11410
CONTEST4F_HIDDEN_HI: int = 11499
CONTEST4F_N_HIDDEN: int = 7

CONTEST4F_SIM_MS: float = 1000.0
CONTEST4F_WARMUP_MS: float = 300.0
CONTEST4F_EARLY_START_MS: float = 50.0
CONTEST4F_BIN_MS: float = 50.0

CONTEST4F_EVOKED_SPECIES: str = CONTEST4D_EVOKED_SPECIES
CONTEST4F_EVOKED_D: int = CONTEST4D_EVOKED_D
CONTEST4F_EVOKED_REGION_LEVELS: int = CONTEST4D_EVOKED_REGION_LEVELS
CONTEST4F_EVOKED_WARMUP_MS: float = CONTEST4D_EVOKED_WARMUP_MS
CONTEST4F_EVOKED_STIM_MS: float = CONTEST4D_EVOKED_STIM_MS
CONTEST4F_EVOKED_DRIVE_BOOST_PA: float = CONTEST4D_EVOKED_DRIVE_BOOST_PA

# Exact same 7 unrelaxed noncompensatory gates as Contest 4D/4E (NEVER relax).
CONTEST4F_FROZEN_GATES: dict[str, Any] = dict(CONTEST4D_FROZEN_GATES)


@dataclasses.dataclass(frozen=True)
class Contest4FCandidate:
    """Base FractalCandidate augmented with optional long-range feedforward E->PV rule."""

    name: str
    parent: str
    notes: str
    base: FractalCandidate
    k_epv_inter: float = 0.0
    w_epv_inter_nS: float = 0.0
    rho_epv_inter: float = 1.0


def validate_contest4f_seeds(seeds: list[int]) -> list[int]:
    """Fresh seed firewall: enforce [11400..11999]."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4F_SEED_FLOOR or sv > CONTEST4F_SEED_CEIL:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4F seed firewall "
                f"(must be in [{CONTEST4F_SEED_FLOOR}..{CONTEST4F_SEED_CEIL}])"
            )
        out.append(sv)
    return out


def derive_c4f_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4F_N_HIDDEN,
    lo: int = CONTEST4F_HIDDEN_LO,
    hi: int = CONTEST4F_HIDDEN_HI,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < CONTEST4F_SEED_FLOOR or hi > CONTEST4F_SEED_CEIL or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4f_seeds(chosen)


def build_contest4f_candidates() -> list[Contest4FCandidate]:
    """Six Contest 4F candidates: gcd-aligned (k=36) local x inter-region E->PV factorial on C4E J5."""
    c4e = {c.name: c for c in build_contest4e_candidates()}
    j5 = c4e["J5_Rho1_TrimPois_Inter085_k40"]

    return [
        Contest4FCandidate(
            name="K0_C4E_J5_NoEPV_Baseline",
            parent="J5_Rho1_TrimPois_Inter085_k40",
            notes="Exact Contest 4E J5 baseline (k_epv=10 dropped in mac/hum; zero inter-region E->PV).",
            base=j5,
            k_epv_inter=0.0,
            w_epv_inter_nS=0.0,
            rho_epv_inter=0.0,
        ),
        Contest4FCandidate(
            name="K1_J5_LocalEPV36_w008",
            parent="K0_C4E_J5_NoEPV_Baseline",
            notes="J5 + realizable local E->PV (k=36, w=0.08 nS), zero inter-region E->PV.",
            base=dataclasses.replace(j5, k_epv=36.0, w_epv_nS=0.08),
            k_epv_inter=0.0,
            w_epv_inter_nS=0.0,
            rho_epv_inter=0.0,
        ),
        Contest4FCandidate(
            name="K2_J5_InterEPV36_w004",
            parent="K0_C4E_J5_NoEPV_Baseline",
            notes="J5 + gentle realizable inter-region E->PV (k=36, w=0.04 nS, rho=1.0, first_level=1).",
            base=j5,
            k_epv_inter=36.0,
            w_epv_inter_nS=0.04,
            rho_epv_inter=1.0,
        ),
        Contest4FCandidate(
            name="K3_J5_InterEPV36_w010",
            parent="K2_J5_InterEPV36_w004",
            notes="J5 + stronger realizable inter-region E->PV (k=36, w=0.10 nS, rho=1.0, first_level=1).",
            base=j5,
            k_epv_inter=36.0,
            w_epv_inter_nS=0.10,
            rho_epv_inter=1.0,
        ),
        Contest4FCandidate(
            name="K4_J5_BothEPV36_w008_004",
            parent="K1_J5_LocalEPV36_w008",
            notes="J5 + local E->PV (k=36, w=0.08 nS) + gentle inter-region E->PV (k=36, w=0.04 nS).",
            base=dataclasses.replace(j5, k_epv=36.0, w_epv_nS=0.08),
            k_epv_inter=36.0,
            w_epv_inter_nS=0.04,
            rho_epv_inter=1.0,
        ),
        Contest4FCandidate(
            name="K5_J5_BothEPV36_w012_010",
            parent="K4_J5_BothEPV36_w008_004",
            notes="J5 (i_ext_e=202 pA) + local E->PV (k=36, w=0.12 nS) + inter-region E->PV (k=36, w=0.10 nS).",
            base=dataclasses.replace(j5, i_ext_e_pA=202.0, k_epv=36.0, w_epv_nS=0.12),
            k_epv_inter=36.0,
            w_epv_inter_nS=0.10,
            rho_epv_inter=1.0,
        ),
    ]


def build_c4f_candidate_genome(
    cand: Contest4FCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 11401,
) -> FractalGenome:
    validate_contest4f_seeds([seed])
    g = build_candidate_genome(cand.base, species, d=d, region_levels=region_levels, seed=seed)
    conns = list(g.conns)
    if cand.k_epv_inter > 0.0 and cand.w_epv_inter_nS > 0.0:
        conns.append(
            Conn(
                "E",
                "PV",
                k0=cand.k_epv_inter,
                weight_nS=cand.w_epv_inter_nS,
                rho=cand.rho_epv_inter,
                first_level=1,
            )
        )
    return dataclasses.replace(
        g,
        name=f"c4f-{cand.name}-{species.strip().lower()}-r{region_levels}-d{d}",
        conns=tuple(conns),
    )


def verify_c4f_within_region_invariance(
    cand: Contest4FCandidate,
    *,
    species: str = "macaque",
    seed: int = 11401,
) -> dict[str, Any]:
    """Verify region-0 internal synapses stay bit-for-bit identical when depth grows d=3 -> d=4."""
    validate_contest4f_seeds([seed])
    g3 = build_c4f_candidate_genome(cand, species, d=3, region_levels=2, seed=seed)
    g4 = build_c4f_candidate_genome(cand, species, d=4, region_levels=2, seed=seed)
    n3 = compile_genome(g3)
    n4 = compile_genome(g4)
    e3 = enumerate_edges(g3)
    e4 = enumerate_edges(g4)

    r0_cells_d3 = 2 * n3.n_mod
    m3 = (e3["pre"] < r0_cells_d3) & (e3["post"] < r0_cells_d3)
    m4 = (e4["pre"] < r0_cells_d3) & (e4["post"] < r0_cells_d3)
    s3 = sorted(
        zip(
            e3["pre"][m3].tolist(),
            e3["post"][m3].tolist(),
            e3["weight_units"][m3].tolist(),
            e3["delay_steps"][m3].tolist(),
        )
    )
    s4 = sorted(
        zip(
            e4["pre"][m4].tolist(),
            e4["post"][m4].tolist(),
            e4["weight_units"][m4].tolist(),
            e4["delay_steps"][m4].tolist(),
        )
    )
    exact = bool(s3 == s4)
    return {
        "species": species,
        "seed": int(seed),
        "r0_edges_d3": int(len(s3)),
        "r0_edges_d4": int(len(s4)),
        "n_cells_d3": int(n3.n_cells),
        "n_cells_d4": int(n4.n_cells),
        "exact_within_region_invariance": exact,
    }


def summarize_interregion_edges_c4f(
    cand: Contest4FCandidate,
    *,
    species: str = CONTEST4F_EVOKED_SPECIES,
    d: int = CONTEST4F_EVOKED_D,
    region_levels: int = CONTEST4F_EVOKED_REGION_LEVELS,
    seed: int = 11401,
) -> dict[str, Any]:
    """Summarize compiled ``enumerate_edges`` E->E and E->PV projections from Region 0 to R0..R3."""
    validate_contest4f_seeds([seed])
    g = build_c4f_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    net = compile_genome(g)
    edges = enumerate_edges(g)
    n_regions = int(2**region_levels)
    cells_per_region = int((net.n_modules // n_regions) * net.n_mod)
    pre = np.asarray(edges["pre"], dtype=np.int64)
    post = np.asarray(edges["post"], dtype=np.int64)
    weights = np.asarray(edges["weight_units"], dtype=np.float64)

    pre_reg = pre // cells_per_region
    post_reg = post // cells_per_region
    # Cell-type index per global cell: 0=E, 1=PV, 2=SOM, 3=VIP
    cell_tidx = np.tile(
        np.repeat(np.arange(len(g.module), dtype=np.int32), net.type_count),
        net.n_modules,
    )
    pre_t = cell_tidx[pre]
    post_t = cell_tidx[post]

    projections_all: dict[str, dict[str, float | int]] = {}
    projections_ee: dict[str, dict[str, float | int]] = {}
    projections_epv: dict[str, dict[str, float | int]] = {}
    for r in range(n_regions):
        m_reg = (pre_reg == 0) & (post_reg == r)
        for store, mask in (
            (projections_all, m_reg),
            (projections_ee, m_reg & (pre_t == 0) & (post_t == 0)),
            (projections_epv, m_reg & (pre_t == 0) & (post_t == 1)),
        ):
            w_sub = weights[mask]
            store[f"R0->R{r}"] = {
                "n_edges": int(np.sum(mask)),
                "mean_weight_units": float(np.mean(w_sub)) if w_sub.size > 0 else 0.0,
                "sum_weight_units": float(np.sum(w_sub)) if w_sub.size > 0 else 0.0,
            }

    in_degrees_dropped = [
        {
            "level": int(r.level),
            "src": str(r.src),
            "dst": str(r.dst),
            "reason": str(r.reason),
        }
        for r in net.in_degrees
        if not r.kept
    ]
    epv_rules_kept = [
        {
            "level": int(r.level),
            "qi": int(r.qi),
            "qo": int(r.qo),
            "total": int(r.total),
        }
        for r in net.rules
        if r.src == 0 and r.dst == 1
    ]

    return {
        "species": species,
        "d": int(d),
        "region_levels": int(region_levels),
        "n_regions": n_regions,
        "n_cells": int(net.n_cells),
        "n_modules": int(net.n_modules),
        "seed": int(seed),
        "k_epv_inter": float(cand.k_epv_inter),
        "w_epv_inter_nS": float(cand.w_epv_inter_nS),
        "rho_epv_inter": float(cand.rho_epv_inter),
        "in_degrees_dropped": in_degrees_dropped,
        "epv_rules_kept": epv_rules_kept,
        "projections_all": projections_all,
        "projections_e_to_e": projections_ee,
        "projections_e_to_pv": projections_epv,
    }


def run_evoked_multiregion_propagation_c4f(
    cand: Contest4FCandidate,
    *,
    species: str = CONTEST4F_EVOKED_SPECIES,
    d: int = CONTEST4F_EVOKED_D,
    region_levels: int = CONTEST4F_EVOKED_REGION_LEVELS,
    seed: int = 11401,
    warmup_ms: float = CONTEST4F_EVOKED_WARMUP_MS,
    stim_ms: float = CONTEST4F_EVOKED_STIM_MS,
    drive_boost_pA: float = CONTEST4F_EVOKED_DRIVE_BOOST_PA,
) -> dict[str, Any]:
    """Exact Contest 4D/4E Gate 7 protocol on Contest 4F genomes."""
    validate_contest4f_seeds([seed])
    import jax.numpy as jnp

    g = build_c4f_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    net = compile_genome(g)
    n_regions = int(2**region_levels)
    mods_per_reg = int(net.n_modules // n_regions)
    warmup_steps = int(round(warmup_ms / g.dt_ms))
    stim_steps = int(round(stim_ms / g.dt_ms))
    dur_s = (stim_steps * g.dt_ms) * 1e-3

    mod_idx = np.repeat(np.arange(net.n_modules, dtype=np.int32), net.n_mod)
    reg_idx = mod_idx // mods_per_reg
    tidx = np.tile(np.repeat(np.arange(len(g.module), dtype=np.int32), net.type_count), net.n_modules)
    r0_e_mask = (reg_idx == 0) & (tidx == 0)

    def _run_condition(*, boost_pA: float) -> dict[str, Any]:
        sim = FractalSim(g, SimConfig(dtype="float32", plasticity="off", max_spikes=1024))
        st = sim.init()
        st, out_w = sim.run(st, warmup_steps)
        mc_pre = np.asarray(st["mod_counts"], dtype=np.float64).copy()
        ov_sp = int(np.sum(np.asarray(out_w["overflow_spikes"])))
        ov_rg = int(np.sum(np.asarray(out_w["overflow_range"])))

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

    passed = bool(
        r0_delta_e >= CONTEST4F_FROZEN_GATES["evoked_r0_delta_e_min_hz"]
        and downstream_mean_delta_e >= CONTEST4F_FROZEN_GATES["evoked_downstream_mean_delta_e_min_hz"]
        and zero_ov
        and all_finite
    )
    return {
        "species": species,
        "d": int(d),
        "region_levels": int(region_levels),
        "n_regions": n_regions,
        "seed": int(seed),
        "warmup_ms": float(warmup_ms),
        "stim_ms": float(stim_ms),
        "drive_boost_pA": float(drive_boost_pA),
        "elapsed_s": float(time.perf_counter() - t0),
        "spontaneous": spont,
        "evoked": evoked,
        "deltas_hz": deltas,
        "r0_delta_e_hz": float(r0_delta_e),
        "downstream_mean_delta_e_hz": downstream_mean_delta_e,
        "zero_overflows": zero_ov,
        "all_finite": all_finite,
        "passed": passed,
    }


def evaluate_contest4f_candidate(
    cand: Contest4FCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4F_SIM_MS,
    warmup_ms: float = CONTEST4F_WARMUP_MS,
    early_start_ms: float = CONTEST4F_EARLY_START_MS,
    bin_ms: float = CONTEST4F_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one Contest4FCandidate against all 7 unrelaxed Contest 4F gates."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4f_seeds(seeds)
    invariance = verify_c4f_within_region_invariance(cand, species="macaque", seed=valid_seeds[0])
    edge_summary = summarize_interregion_edges_c4f(
        cand,
        species=CONTEST4F_EVOKED_SPECIES,
        d=CONTEST4F_EVOKED_D,
        region_levels=CONTEST4F_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4F_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_c4f_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed_c4c(
                        g,
                        sim_ms=sim_ms,
                        warmup_ms=warmup_ms,
                        early_start_ms=early_start_ms,
                        bin_ms=bin_ms,
                    )
                )
            g_ref = build_c4f_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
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
                "overflow_spikes": ov_sp,
                "overflow_range": ov_rg,
                "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
                "all_finite": all_fin,
            }

        r_e_d3 = sp_depths["d3"]["mean_rates_hz"]["E"]
        r_e_d4 = sp_depths["d4"]["mean_rates_hz"]["E"]
        ff_d3 = sp_depths["d3"]["mean_e_fano_stationary_50ms"]
        ff_d4 = sp_depths["d4"]["mean_e_fano_stationary_50ms"]
        species_summary[sp] = {
            **sp_depths,
            "delta_r_e_hz": float(r_e_d4 - r_e_d3),
            "abs_delta_r_e_hz": float(abs(r_e_d4 - r_e_d3)),
            "ff_ratio_d4_over_d3": float(ff_d4 / max(ff_d3, 1e-6)),
        }

        g8 = build_c4f_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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

    evoked_prop = run_evoked_multiregion_propagation_c4f(
        cand,
        species=CONTEST4F_EVOKED_SPECIES,
        d=CONTEST4F_EVOKED_D,
        region_levels=CONTEST4F_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
        warmup_ms=CONTEST4F_EVOKED_WARMUP_MS,
        stim_ms=CONTEST4F_EVOKED_STIM_MS,
        drive_boost_pA=CONTEST4F_EVOKED_DRIVE_BOOST_PA,
    )

    g1 = bool(invariance["exact_within_region_invariance"])
    g2 = bool(
        all(
            species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
            for sp in CONTEST4F_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3 = bool(
        all(
            CONTEST4F_FROZEN_GATES["e_rate_min_hz"]
            <= species_summary[sp][dk]["mean_rates_hz"]["E"]
            <= CONTEST4F_FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"]
            >= CONTEST4F_FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4F_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4 = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"]
            <= CONTEST4F_FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4F_SPECIES
        )
    )
    g5 = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"]
            <= CONTEST4F_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
            <= CONTEST4F_FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4F_SPECIES
        )
    )
    g6 = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < CONTEST4F_FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"]
            < CONTEST4F_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4F_SPECIES
        )
    )
    g7 = bool(evoked_prop["passed"])

    gates = {
        "within_region_invariance": g1,
        "zero_overflows_and_finite": g2,
        "physiological_rates": g3,
        "rate_invariance_across_depth": g4,
        "decorrelated_fano_scaling": g5,
        "8region_d5_compression": g6,
        "evoked_multiregion_propagation": g7,
    }
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "k_epv_inter": float(cand.k_epv_inter),
        "w_epv_inter_nS": float(cand.w_epv_inter_nS),
        "rho_epv_inter": float(cand.rho_epv_inter),
        "genome_params": dataclasses.asdict(cand.base),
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
        "passed": bool(all(gates.values())),
    }


def run_contest4f_fractal_brains(
    *,
    public_seeds: list[int] | None = None,
    ledger_path: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Contest 4F public screening (K0..K5) and promote any 7/7 finalists to 7 hidden seeds."""
    import jax
    import jaxfne

    t0 = time.perf_counter()
    seeds_pub = validate_contest4f_seeds(
        list(public_seeds) if public_seeds is not None else list(CONTEST4F_PUBLIC_SEEDS)
    )
    candidates = build_contest4f_candidates()

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    public_results: list[dict[str, Any]] = []
    ledger_entries: list[dict[str, Any]] = []
    for cand in candidates:
        ckpt = (checkpoint_dir / f"{cand.name}.json") if checkpoint_dir is not None else None
        if ckpt is not None and ckpt.exists():
            cached = json.loads(ckpt.read_text(encoding="utf-8"))
            if (
                cached.get("seeds") == seeds_pub
                and cached.get("genome_params") == dataclasses.asdict(cand.base)
                and cached.get("k_epv_inter") == float(cand.k_epv_inter)
                and cached.get("w_epv_inter_nS") == float(cand.w_epv_inter_nS)
            ):
                res = cached
            else:
                res = evaluate_contest4f_candidate(cand, seeds_pub)
                ckpt.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        else:
            res = evaluate_contest4f_candidate(cand, seeds_pub)
            if ckpt is not None:
                ckpt.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        public_results.append(res)
        ledger_entries.append(
            {
                "name": res["name"],
                "genome_bytes": res["genome_bytes"],
                "n_gates_passed": res["n_gates_passed"],
                "passed": res["passed"],
                "max_ff_ratio_d4_over_d3": max(
                    res["species"][sp]["ff_ratio_d4_over_d3"] for sp in CONTEST4F_SPECIES
                ),
                "downstream_mean_delta_e_hz": res["evoked_multiregion_propagation"][
                    "downstream_mean_delta_e_hz"
                ],
            }
        )
        print(
            f"  [public] {res['name']:28s} bytes={res['genome_bytes']:4d} "
            f"gates={res['n_gates_passed']}/7 "
            f"max_ff_ratio={ledger_entries[-1]['max_ff_ratio_d4_over_d3']:.3f} "
            f"down_dE={ledger_entries[-1]['downstream_mean_delta_e_hz']:+.3f}Hz "
            f"({res['elapsed_s']:.1f}s)",
            flush=True,
        )

    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in ledger_entries) + "\n",
            encoding="utf-8",
        )

    hidden_seeds = derive_c4f_hidden_seeds(ledger_entries)
    finalists = [c for c, r in zip(candidates, public_results) if r["passed"]]
    hidden_results: list[dict[str, Any]] = []
    for cand in finalists:
        hres = evaluate_contest4f_candidate(cand, hidden_seeds)
        hidden_results.append(hres)
        print(
            f"  [hidden] {hres['name']:28s} gates={hres['n_gates_passed']}/7 "
            f"passed={hres['passed']} ({hres['elapsed_s']:.1f}s)",
            flush=True,
        )

    passing_hidden = [r for r in hidden_results if r["passed"]]
    if passing_hidden:
        passing_hidden.sort(
            key=lambda r: (
                r["genome_bytes"],
                -r["evoked_multiregion_propagation"]["downstream_mean_delta_e_hz"],
            )
        )
        winner = passing_hidden[0]["name"]
    else:
        winner = None

    return {
        "schema": "jdna_contest4f_fractal_brains_v6",
        "parent_lineage": "jdna_contest4e_fractal_brains_v5",
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "platform": str(jax.default_backend()),
        "empirical_omission_data_accessed": False,
        "frozen_gates": CONTEST4F_FROZEN_GATES,
        "public_seeds": seeds_pub,
        "hidden_seeds": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_ledger": ledger_entries,
        "public_results": public_results,
        "hidden_finalists": [c.name for c in finalists],
        "hidden_results": hidden_results,
        "winner": winner,
    }
