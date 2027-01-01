"""Contest 4G: gcd-aligned counts vs fine inter-region E->PV weight (jaxfne>=0.5.20; originated on 0.5.19).

Two-factor diagnostic on parent C4E ``J5_Rho1_TrimPois_Inter085_k40`` (unmodified
``fractal_contest4f.py`` and ``fractal_multi_species.py``):
  - Factor 1 (``L3..L5``): gcd-aligned module counts preserving n_mod=50
      * mouse   (E=40, PV=5, SOM=3, VIP=2) -> E->PV unit=8
      * macaque (E=36, PV=6, SOM=4, VIP=4) -> E->PV unit=6
      * human   (E=32, PV=8, SOM=4, VIP=6) -> E->PV unit=4
    allowing lighter k=12/16 E->PV projections while logging coupled PV->E,
    SOM->E, VIP->SOM, and E->SOM compiled degree shifts across ALL cell-type pairs.
  - Factor 2 (``L1..L2``): original counts with fine inter-region w_epv_inter
    bracketing Contest 4F K4 (0.04 nS) and K3 (0.10 nS) at 0.06 and 0.08 nS.
  - Negative control (``L0``): exact Contest 4F K0 / C4E J5 baseline.

Fresh disjoint seed firewall: [11500..11999], n=4 public seeds [11501..11504],
7 deterministic SHA-256 hidden seeds in [11510..11599].
Exact 7 unrelaxed noncompensatory gates: CONTEST4G_FROZEN_GATES == CONTEST4D_FROZEN_GATES.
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

CONTEST4G_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4G_PUBLIC_SEEDS: list[int] = [11501, 11502, 11503, 11504]
CONTEST4G_SEED_FLOOR: int = 11500
CONTEST4G_SEED_CEIL: int = 11999
CONTEST4G_HIDDEN_LO: int = 11510
CONTEST4G_HIDDEN_HI: int = 11599
CONTEST4G_N_HIDDEN: int = 7

CONTEST4G_SIM_MS: float = 1000.0
CONTEST4G_WARMUP_MS: float = 300.0
CONTEST4G_EARLY_START_MS: float = 50.0
CONTEST4G_BIN_MS: float = 50.0

CONTEST4G_EVOKED_SPECIES: str = CONTEST4D_EVOKED_SPECIES
CONTEST4G_EVOKED_D: int = CONTEST4D_EVOKED_D
CONTEST4G_EVOKED_REGION_LEVELS: int = CONTEST4D_EVOKED_REGION_LEVELS
CONTEST4G_EVOKED_WARMUP_MS: float = CONTEST4D_EVOKED_WARMUP_MS
CONTEST4G_EVOKED_STIM_MS: float = CONTEST4D_EVOKED_STIM_MS
CONTEST4G_EVOKED_DRIVE_BOOST_PA: float = CONTEST4D_EVOKED_DRIVE_BOOST_PA

# Exact same 7 unrelaxed noncompensatory gates as Contest 4D/4E/4F (NEVER relax).
CONTEST4G_FROZEN_GATES: dict[str, Any] = dict(CONTEST4D_FROZEN_GATES)

# gcd-aligned module counts preserving n_mod = 50 across all 3 species.
FRACTAL_SPECIES_COUNTS_4G: dict[str, dict[str, int]] = {
    "mouse": {"E": 40, "PV": 5, "SOM": 3, "VIP": 2},
    "macaque": {"E": 36, "PV": 6, "SOM": 4, "VIP": 4},
    "human": {"E": 32, "PV": 8, "SOM": 4, "VIP": 6},
}


@dataclasses.dataclass(frozen=True)
class Contest4GCandidate:
    name: str
    parent: str
    notes: str
    base: FractalCandidate
    use_gcd_counts: bool = False
    k_epv_inter: float = 0.0
    w_epv_inter_nS: float = 0.0
    rho_epv_inter: float = 1.0


def validate_contest4g_seeds(seeds: list[int]) -> list[int]:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4G_SEED_FLOOR or sv > CONTEST4G_SEED_CEIL:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4G seed firewall "
                f"(must be in [{CONTEST4G_SEED_FLOOR}..{CONTEST4G_SEED_CEIL}])"
            )
        out.append(sv)
    return out


def derive_c4g_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4G_N_HIDDEN,
    lo: int = CONTEST4G_HIDDEN_LO,
    hi: int = CONTEST4G_HIDDEN_HI,
) -> list[int]:
    if lo < CONTEST4G_SEED_FLOOR or hi > CONTEST4G_SEED_CEIL or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4g_seeds(chosen)


def build_contest4g_candidates() -> list[Contest4GCandidate]:
    c4e = {c.name: c for c in build_contest4e_candidates()}
    j5 = c4e["J5_Rho1_TrimPois_Inter085_k40"]
    return [
        Contest4GCandidate(
            name="L0_OrigCounts_J5_Baseline",
            parent="J5_Rho1_TrimPois_Inter085_k40",
            notes="Negative control: exact C4F K0 / C4E J5 baseline on original counts (E->PV dropped in mac/hum).",
            base=j5,
            use_gcd_counts=False,
            k_epv_inter=0.0,
            w_epv_inter_nS=0.0,
            rho_epv_inter=0.0,
        ),
        Contest4GCandidate(
            name="L1_OrigCounts_FineInter_w008_006",
            parent="L0_OrigCounts_J5_Baseline",
            notes="Factor 2a: original counts, local E->PV k=36 w=0.08 + inter E->PV k=36 w=0.06.",
            base=dataclasses.replace(j5, k_epv=36.0, w_epv_nS=0.08),
            use_gcd_counts=False,
            k_epv_inter=36.0,
            w_epv_inter_nS=0.06,
            rho_epv_inter=1.0,
        ),
        Contest4GCandidate(
            name="L2_OrigCounts_FineInter_w008_008",
            parent="L0_OrigCounts_J5_Baseline",
            notes="Factor 2b: original counts, local E->PV k=36 w=0.08 + inter E->PV k=36 w=0.08.",
            base=dataclasses.replace(j5, k_epv=36.0, w_epv_nS=0.08),
            use_gcd_counts=False,
            k_epv_inter=36.0,
            w_epv_inter_nS=0.08,
            rho_epv_inter=1.0,
        ),
        Contest4GCandidate(
            name="L3_GCDCounts_LocalOnly_k12_w012",
            parent="L0_OrigCounts_J5_Baseline",
            notes="Factor 1a: gcd-aligned counts (u=8/6/4), light local E->PV k=12 w=0.12 only.",
            base=dataclasses.replace(j5, k_epv=12.0, w_epv_nS=0.12),
            use_gcd_counts=True,
            k_epv_inter=0.0,
            w_epv_inter_nS=0.0,
            rho_epv_inter=0.0,
        ),
        Contest4GCandidate(
            name="L4_GCDCounts_Both_k12_w012_006",
            parent="L3_GCDCounts_LocalOnly_k12_w012",
            notes="Factor 1b: gcd-aligned counts (u=8/6/4), local k=12 w=0.12 + inter k=12 w=0.06.",
            base=dataclasses.replace(j5, k_epv=12.0, w_epv_nS=0.12),
            use_gcd_counts=True,
            k_epv_inter=12.0,
            w_epv_inter_nS=0.06,
            rho_epv_inter=1.0,
        ),
        Contest4GCandidate(
            name="L5_GCDCounts_Both_k16_w012_010",
            parent="L4_GCDCounts_Both_k12_w012_006",
            notes="Factor 1c: gcd-aligned counts (u=8/6/4), local k=16 w=0.12 + inter k=16 w=0.10.",
            base=dataclasses.replace(j5, k_epv=16.0, w_epv_nS=0.12),
            use_gcd_counts=True,
            k_epv_inter=16.0,
            w_epv_inter_nS=0.10,
            rho_epv_inter=1.0,
        ),
    ]


def build_c4g_candidate_genome(
    cand: Contest4GCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 11501,
) -> FractalGenome:
    validate_contest4g_seeds([seed])
    sp = species.strip().lower()
    g = build_candidate_genome(cand.base, sp, d=d, region_levels=region_levels, seed=seed)
    module = g.module
    if cand.use_gcd_counts:
        counts = FRACTAL_SPECIES_COUNTS_4G[sp]
        module = tuple(dataclasses.replace(ct, count=counts[ct.name]) for ct in g.module)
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
        name=f"c4g-{cand.name}-{sp}-r{region_levels}-d{d}",
        module=module,
        conns=tuple(conns),
    )


def verify_c4g_within_region_invariance(
    cand: Contest4GCandidate,
    *,
    species: str = "macaque",
    seed: int = 11501,
) -> dict[str, Any]:
    validate_contest4g_seeds([seed])
    g3 = build_c4g_candidate_genome(cand, species, d=3, region_levels=2, seed=seed)
    g4 = build_c4g_candidate_genome(cand, species, d=4, region_levels=2, seed=seed)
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
    return {
        "species": species,
        "seed": int(seed),
        "r0_edges_d3": int(len(s3)),
        "r0_edges_d4": int(len(s4)),
        "n_cells_d3": int(n3.n_cells),
        "n_cells_d4": int(n4.n_cells),
        "exact_within_region_invariance": bool(s3 == s4),
    }


def summarize_compiled_rules_c4g(
    cand: Contest4GCandidate,
    *,
    species: str = CONTEST4G_EVOKED_SPECIES,
    d: int = CONTEST4G_EVOKED_D,
    region_levels: int = CONTEST4G_EVOKED_REGION_LEVELS,
    seed: int = 11501,
) -> dict[str, Any]:
    """Summarize compiled rules, dropped rules, and all-pair qi across all cell types."""
    validate_contest4g_seeds([seed])
    g = build_c4g_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    net = compile_genome(g)
    t_names = [ct.name for ct in g.module]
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
    all_rules_kept = [
        {
            "src": t_names[r.src],
            "dst": t_names[r.dst],
            "level": int(r.level),
            "qi": int(r.qi),
            "qo": int(r.qo),
            "total": int(r.total),
        }
        for r in net.rules
    ]
    epv_rules_kept = [r for r in all_rules_kept if r["src"] == "E" and r["dst"] == "PV"]
    return {
        "species": species,
        "module_counts": {ct.name: int(ct.count) for ct in g.module},
        "n_cells": int(net.n_cells),
        "n_modules": int(net.n_modules),
        "in_degrees_dropped": in_degrees_dropped,
        "epv_rules_kept": epv_rules_kept,
        "all_rules_kept": all_rules_kept,
    }


def run_evoked_multiregion_propagation_c4g(
    cand: Contest4GCandidate,
    *,
    species: str = CONTEST4G_EVOKED_SPECIES,
    d: int = CONTEST4G_EVOKED_D,
    region_levels: int = CONTEST4G_EVOKED_REGION_LEVELS,
    seed: int = 11501,
    warmup_ms: float = CONTEST4G_EVOKED_WARMUP_MS,
    stim_ms: float = CONTEST4G_EVOKED_STIM_MS,
    drive_boost_pA: float = CONTEST4G_EVOKED_DRIVE_BOOST_PA,
) -> dict[str, Any]:
    validate_contest4g_seeds([seed])
    import jax.numpy as jnp

    g = build_c4g_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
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
    deltas = {
        f"R{r}": {
            ct.name: float(
                evoked["per_region_rates_hz"][f"R{r}"][ct.name]
                - spont["per_region_rates_hz"][f"R{r}"][ct.name]
            )
            for ct in g.module
        }
        for r in range(n_regions)
    }
    r0_delta_e = deltas["R0"]["E"]
    downstream_mean_delta_e = float(np.mean([deltas[f"R{r}"]["E"] for r in range(1, n_regions)]))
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
        r0_delta_e >= CONTEST4G_FROZEN_GATES["evoked_r0_delta_e_min_hz"]
        and downstream_mean_delta_e >= CONTEST4G_FROZEN_GATES["evoked_downstream_mean_delta_e_min_hz"]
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


def evaluate_contest4g_candidate(
    cand: Contest4GCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4G_SIM_MS,
    warmup_ms: float = CONTEST4G_WARMUP_MS,
    early_start_ms: float = CONTEST4G_EARLY_START_MS,
    bin_ms: float = CONTEST4G_BIN_MS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    valid_seeds = validate_contest4g_seeds(seeds)
    invariance = verify_c4g_within_region_invariance(cand, species="macaque", seed=valid_seeds[0])
    compiled_rules_by_species = {
        sp: summarize_compiled_rules_c4g(cand, species=sp, d=3, region_levels=2, seed=valid_seeds[0])
        for sp in CONTEST4G_SPECIES
    }

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4G_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = [
                _simulate_one_seed_c4c(
                    build_c4g_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv),
                    sim_ms=sim_ms,
                    warmup_ms=warmup_ms,
                    early_start_ms=early_start_ms,
                    bin_ms=bin_ms,
                )
                for sv in valid_seeds
            ]
            g_ref = build_c4g_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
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
            sd_ff = float(np.std(per_seed_ff, ddof=1)) if len(per_seed_ff) > 1 else 0.0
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
                "sd_e_fano_stationary_50ms": sd_ff,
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

        g8 = build_c4g_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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

    evoked_prop = run_evoked_multiregion_propagation_c4g(
        cand,
        species=CONTEST4G_EVOKED_SPECIES,
        d=CONTEST4G_EVOKED_D,
        region_levels=CONTEST4G_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
        warmup_ms=CONTEST4G_EVOKED_WARMUP_MS,
        stim_ms=CONTEST4G_EVOKED_STIM_MS,
        drive_boost_pA=CONTEST4G_EVOKED_DRIVE_BOOST_PA,
    )

    gates = {
        "within_region_invariance": bool(invariance["exact_within_region_invariance"]),
        "zero_overflows_and_finite": bool(
            all(
                species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
                for sp in CONTEST4G_SPECIES
                for dk in ("d3", "d4")
            )
        ),
        "physiological_rates": bool(
            all(
                CONTEST4G_FROZEN_GATES["e_rate_min_hz"]
                <= species_summary[sp][dk]["mean_rates_hz"]["E"]
                <= CONTEST4G_FROZEN_GATES["e_rate_max_hz"]
                and species_summary[sp][dk]["mean_rates_hz"]["PV"]
                >= CONTEST4G_FROZEN_GATES["pv_rate_min_hz"]
                for sp in CONTEST4G_SPECIES
                for dk in ("d3", "d4")
            )
        ),
        "rate_invariance_across_depth": bool(
            all(
                species_summary[sp]["abs_delta_r_e_hz"]
                <= CONTEST4G_FROZEN_GATES["max_abs_delta_e_rate_hz"]
                for sp in CONTEST4G_SPECIES
            )
        ),
        "decorrelated_fano_scaling": bool(
            all(
                species_summary[sp]["ff_ratio_d4_over_d3"]
                <= CONTEST4G_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
                and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
                <= CONTEST4G_FROZEN_GATES["max_ff_e_d4"]
                for sp in CONTEST4G_SPECIES
            )
        ),
        "8region_d5_compression": bool(
            all(
                compile_8reg[sp]["genome_bytes"] < CONTEST4G_FROZEN_GATES["max_genome_bytes"]
                and compile_8reg[sp]["bytes_per_synapse"]
                < CONTEST4G_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
                for sp in CONTEST4G_SPECIES
            )
        ),
        "evoked_multiregion_propagation": bool(evoked_prop["passed"]),
    }
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "use_gcd_counts": bool(cand.use_gcd_counts),
        "k_epv_inter": float(cand.k_epv_inter),
        "w_epv_inter_nS": float(cand.w_epv_inter_nS),
        "rho_epv_inter": float(cand.rho_epv_inter),
        "genome_params": dataclasses.asdict(cand.base),
        "sim_ms": float(sim_ms),
        "warmup_ms": float(warmup_ms),
        "genome_bytes": int(max_genome_bytes),
        "seeds": valid_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "within_region_invariance": invariance,
        "compiled_rules_d3_by_species": compiled_rules_by_species,
        "species": species_summary,
        "compile_8region_d5": compile_8reg,
        "evoked_multiregion_propagation": evoked_prop,
        "gates": gates,
        "n_gates_passed": int(sum(bool(v) for v in gates.values())),
        "passed": bool(all(gates.values())),
    }


def run_contest4g_fractal_brains(
    *,
    public_seeds: list[int] | None = None,
    ledger_path: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    import jax
    import jaxfne

    t0 = time.perf_counter()
    seeds_pub = validate_contest4g_seeds(
        list(public_seeds) if public_seeds is not None else list(CONTEST4G_PUBLIC_SEEDS)
    )
    candidates = build_contest4g_candidates()
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    public_results: list[dict[str, Any]] = []
    ledger_entries: list[dict[str, Any]] = []
    for cand in candidates:
        ckpt = (checkpoint_dir / f"{cand.name}.json") if checkpoint_dir is not None else None
        if ckpt is not None and ckpt.exists():
            cached = json.loads(ckpt.read_text(encoding="utf-8"))
            expected_params = json.loads(json.dumps(dataclasses.asdict(cand.base)))
            if (
                cached.get("seeds") == seeds_pub
                and cached.get("sim_ms") == float(CONTEST4G_SIM_MS)
                and cached.get("warmup_ms") == float(CONTEST4G_WARMUP_MS)
                and cached.get("genome_params") == expected_params
                and cached.get("use_gcd_counts") == bool(cand.use_gcd_counts)
                and cached.get("k_epv_inter") == float(cand.k_epv_inter)
                and cached.get("w_epv_inter_nS") == float(cand.w_epv_inter_nS)
                and cached.get("rho_epv_inter") == float(cand.rho_epv_inter)
            ):
                res = cached
            else:
                res = evaluate_contest4g_candidate(cand, seeds_pub)
                ckpt.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        else:
            res = evaluate_contest4g_candidate(cand, seeds_pub)
            if ckpt is not None:
                ckpt.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        public_results.append(res)
        ledger_entries.append(
            {
                "name": res["name"],
                "use_gcd_counts": res["use_gcd_counts"],
                "genome_bytes": res["genome_bytes"],
                "n_gates_passed": res["n_gates_passed"],
                "passed": res["passed"],
                "max_ff_ratio_d4_over_d3": max(
                    res["species"][sp]["ff_ratio_d4_over_d3"] for sp in CONTEST4G_SPECIES
                ),
                "downstream_mean_delta_e_hz": res["evoked_multiregion_propagation"][
                    "downstream_mean_delta_e_hz"
                ],
            }
        )
        print(
            f"  [public] {res['name']:34s} bytes={res['genome_bytes']:4d} "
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

    hidden_seeds = derive_c4g_hidden_seeds(ledger_entries)
    finalists = [c for c, r in zip(candidates, public_results) if r["passed"]]
    hidden_results: list[dict[str, Any]] = []
    for cand in finalists:
        hres = evaluate_contest4g_candidate(cand, hidden_seeds)
        hidden_results.append(hres)
        print(
            f"  [hidden] {hres['name']:34s} gates={hres['n_gates_passed']}/7 "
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
        "schema": "jdna_contest4g_fractal_brains_v7",
        "parent_lineage": "jdna_contest4f_fractal_brains_v6",
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "platform": str(jax.default_backend()),
        "empirical_omission_data_accessed": False,
        "frozen_gates": CONTEST4G_FROZEN_GATES,
        "public_seeds": seeds_pub,
        "hidden_seeds": hidden_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "public_ledger": ledger_entries,
        "public_results": public_results,
        "hidden_finalists": [c.name for c in finalists],
        "n_hidden_finalists": int(len(finalists)),
        "hidden_results": hidden_results,
        "winner": winner,
    }
