"""Contest 4D: 7-gate multi-species stationary fractal JDNA + evoked multi-region propagation (jaxfne>=0.5.20; originated on 0.5.19).

New lineage extending Contest 4C (``results/integrated_city/jdna_contest4c_fractal_brains_v3.json``):
  - Same stationary protocol: ``sim_ms = 1000.0``, ``warmup_ms = 300.0``, ``bin_ms = 50.0``
    (14 stationary 50 ms bins per seed = 98 bins across 7 hidden seeds).
  - Fresh seed firewall: ``CONTEST4D_PUBLIC_SEEDS = [11201, 11202]``; any seed ``< 11200``
    raises ``RuntimeError``. Seven hidden seeds in ``[11210..11299]`` are derived from the
    SHA-256 of the frozen public candidate ledger.
  - 7 unrelaxed noncompensatory gates frozen before evaluating candidates:
      * 1-6: Exact 6 unrelaxed gates from ``fractal_contest4.FROZEN_GATES``.
      * 7: ``evoked_multiregion_propagation``: matched-seed spontaneous vs ``+150 pA`` on
        Region-0 ``E`` cells in the 4-region ``macaque`` ``d=3`` fractal brain must satisfy
        ``R0 dE >= +3.0 Hz``, downstream ``R1..R3`` mean ``dE >= +0.25 Hz``,
        ``zero_overflows == True``, and ``all_finite == True``.
  - Candidates ``H0..H5``:
      * ``H0_C4C_G4_Carryover``: exact C4C winner ``G4_Compact_HighPV_LowEE`` (``0.01 nS``
        inter-region ``E->E``), expected to pass 6/7 and fail Gate 7 as negative control.
      * ``H1..H5``: progressively raise inter-region ``Conn("E", "E", ..., first_level=1)``
        weight (``0.18..0.55 nS``, ``k0 = 2.0..4.0``, ``rho = 0.5``) with balanced local
        ``PV->E``/``PV->PV``/``SOM->E`` (``rho = 0``) and ``E->E`` (``rho = 0.5``) plus
        modest ``i_ext_pA`` trim for clean ``[3.0, 12.0] Hz`` baseline rates, decorrelated
        ``FF_stat``, ``< 0.05 B/syn`` compression, and genuine downstream ``R1..R3`` evoked propagation.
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
    verify_candidate_within_region_invariance,
)
from jomission.integrated.fractal_contest4c import (
    _simulate_one_seed_c4c,
    build_contest4c_candidates,
)
from jomission.integrated.fractal_multi_species import compact_fractal_genome_bytes

CONTEST4D_SPECIES: tuple[str, ...] = CONTEST4_SPECIES
CONTEST4D_PUBLIC_SEEDS: list[int] = [11201, 11202]
CONTEST4D_SEED_FLOOR: int = 11200
CONTEST4D_HIDDEN_LO: int = 11210
CONTEST4D_HIDDEN_HI: int = 11299
CONTEST4D_N_HIDDEN: int = 7

CONTEST4D_SIM_MS: float = 1000.0
CONTEST4D_WARMUP_MS: float = 300.0
CONTEST4D_EARLY_START_MS: float = 50.0
CONTEST4D_BIN_MS: float = 50.0

CONTEST4D_EVOKED_SPECIES: str = "macaque"
CONTEST4D_EVOKED_D: int = 3
CONTEST4D_EVOKED_REGION_LEVELS: int = 2
CONTEST4D_EVOKED_WARMUP_MS: float = 300.0
CONTEST4D_EVOKED_STIM_MS: float = 300.0
CONTEST4D_EVOKED_DRIVE_BOOST_PA: float = 150.0

# 7 unrelaxed noncompensatory gates (frozen BEFORE evaluating candidates; NEVER relax).
CONTEST4D_FROZEN_GATES: dict[str, Any] = {
    **dict(FROZEN_GATES),
    "evoked_r0_delta_e_min_hz": 3.0,
    "evoked_downstream_mean_delta_e_min_hz": 0.25,
    "evoked_zero_overflows_and_finite": True,
}


def validate_contest4d_seeds(seeds: list[int]) -> list[int]:
    """Fresh seed firewall: forbid any seed < 11200."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < CONTEST4D_SEED_FLOOR:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4D seed firewall "
                f"(must be >= {CONTEST4D_SEED_FLOOR})"
            )
        out.append(sv)
    return out


def derive_c4d_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = CONTEST4D_N_HIDDEN,
    lo: int = CONTEST4D_HIDDEN_LO,
    hi: int = CONTEST4D_HIDDEN_HI,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < CONTEST4D_SEED_FLOOR or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4d_seeds(chosen)


def build_contest4d_candidates() -> list[FractalCandidate]:
    """Six Contest 4D candidates: H0 neg control (C4C G4) + H1..H5 progressive inter-region E->E."""
    c4c = {c.name: c for c in build_contest4c_candidates()}
    h0 = dataclasses.replace(
        c4c["G4_Compact_HighPV_LowEE"],
        name="H0_C4C_G4_Carryover",
        parent="G4_Compact_HighPV_LowEE",
        notes=(
            "Exact C4C winner G4_Compact_HighPV_LowEE carryover (0.01 nS inter-region E->E); "
            "negative control expected to pass 6/7 and fail evoked_multiregion_propagation."
        ),
    )
    h1 = FractalCandidate(
        name="H1_InterEE_018_k2",
        parent="H0_C4C_G4_Carryover",
        notes="Inter-region E->E raised to 0.18 nS (k0=2.0, rho=0.5) with balanced local PV/SOM and trimmed i_ext.",
        i_ext_e_pA=30,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2100,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1400,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=24,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.07,
        k_pve=6,
        w_pve_nS=1.1,
        k_pvpv=4,
        w_pvpv_nS=1.2,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=2.0,
        w_ee_inter_nS=0.18,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    h2 = FractalCandidate(
        name="H2_InterEE_025_k3",
        parent="H1_InterEE_018_k2",
        notes="Inter-region E->E raised to 0.25 nS (k0=3.0, rho=0.5) with balanced local PV/SOM.",
        i_ext_e_pA=30,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2200,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1400,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=24,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.07,
        k_pve=6,
        w_pve_nS=1.1,
        k_pvpv=4,
        w_pvpv_nS=1.2,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=3.0,
        w_ee_inter_nS=0.25,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    h3 = FractalCandidate(
        name="H3_InterEE_035_k3",
        parent="H2_InterEE_025_k3",
        notes="Inter-region E->E raised to 0.35 nS (k0=3.0, rho=0.5) with stronger PV->E damping and trimmed i_ext_e.",
        i_ext_e_pA=20,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2200,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1500,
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
        k_ee_inter=3.0,
        w_ee_inter_nS=0.35,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    h4 = FractalCandidate(
        name="H4_InterEE_045_k4",
        parent="H3_InterEE_035_k3",
        notes="Inter-region E->E raised to 0.45 nS (k0=4.0, rho=0.5) with balanced E->PV and PV->E/PV->PV.",
        i_ext_e_pA=20,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2300,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1500,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=26,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.08,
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
        k_ee_inter=4.0,
        w_ee_inter_nS=0.45,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    h5 = FractalCandidate(
        name="H5_InterEE_055_k4",
        parent="H4_InterEE_045_k4",
        notes="Inter-region E->E raised to 0.55 nS (k0=4.0, rho=0.5) with trimmed i_ext_e=10 pA and PV->E=1.3 nS.",
        i_ext_e_pA=10,
        i_ext_pv_pA=40,
        i_ext_som_pA=40,
        i_ext_vip_pA=40,
        i_jitter_e=0.28,
        i_jitter_inh=0.2,
        ext_rate_e_hz=2300,
        ext_weight_e_nS=0.6,
        ext_rate_pv_hz=1500,
        ext_weight_pv_nS=0.5,
        ext_rate_som_hz=500,
        ext_weight_som_nS=0.4,
        ext_rate_vip_hz=400,
        ext_weight_vip_nS=0.4,
        k_ee=26,
        w_ee_nS=0.02,
        rho_ee=0.5,
        k_epv=10,
        w_epv_nS=0.08,
        k_pve=6,
        w_pve_nS=1.3,
        k_pvpv=4,
        w_pvpv_nS=1.2,
        k_esom=4,
        w_esom_nS=0.06,
        k_some=2,
        w_some_nS=0.5,
        k_vipsom=2,
        w_vipsom_nS=0.4,
        k_ee_inter=4.0,
        w_ee_inter_nS=0.55,
        rho_ee_inter=0.5,
        receptor_tau_ms=(3, 3),
        w_jitter=0.5,
    )
    return [h0, h1, h2, h3, h4, h5]


def build_c4d_candidate_genome(
    cand: FractalCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 11201,
) -> FractalGenome:
    validate_contest4d_seeds([seed])
    g = build_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
    return dataclasses.replace(g, name=f"c4d-{cand.name}-{species.strip().lower()}-r{region_levels}-d{d}")


def run_evoked_multiregion_propagation_c4d(
    cand: FractalCandidate,
    *,
    species: str = CONTEST4D_EVOKED_SPECIES,
    d: int = CONTEST4D_EVOKED_D,
    region_levels: int = CONTEST4D_EVOKED_REGION_LEVELS,
    seed: int = 11201,
    warmup_ms: float = CONTEST4D_EVOKED_WARMUP_MS,
    stim_ms: float = CONTEST4D_EVOKED_STIM_MS,
    drive_boost_pA: float = CONTEST4D_EVOKED_DRIVE_BOOST_PA,
) -> dict[str, Any]:
    """Matched-seed spontaneous vs Region-0 E-drive-elevated propagation gate (Gate 7).

    Runs two matched-seed trajectories on the 4-region ``macaque`` ``d=3`` fractal brain:
      1. Spontaneous baseline (unchanged ``i_ext`` for ``warmup_ms + stim_ms``).
      2. Evoked condition (unchanged ``i_ext`` during ``warmup_ms``, then ``+drive_boost_pA``
         added exclusively to Region-0 excitatory ``E`` cells during ``stim_ms``).

    Enforces frozen Gate 7:
      * ``r0_delta_e_hz >= +3.0``
      * ``downstream_mean_delta_e_hz >= +0.25`` (mean across ``R1..R3``)
      * ``zero_overflows == True``
      * ``all_finite == True``
    """
    validate_contest4d_seeds([seed])
    import jax.numpy as jnp

    g = build_c4d_candidate_genome(cand, species, d=d, region_levels=region_levels, seed=seed)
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

    passed = bool(
        r0_delta_e >= CONTEST4D_FROZEN_GATES["evoked_r0_delta_e_min_hz"]
        and downstream_mean_delta_e >= CONTEST4D_FROZEN_GATES["evoked_downstream_mean_delta_e_min_hz"]
        and zero_ov
        and all_finite
    )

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
        "r0_elevated": bool(r0_delta_e >= CONTEST4D_FROZEN_GATES["evoked_r0_delta_e_min_hz"]),
        "downstream_responded": bool(
            downstream_mean_delta_e >= CONTEST4D_FROZEN_GATES["evoked_downstream_mean_delta_e_min_hz"]
        ),
        "zero_overflows": zero_ov,
        "all_finite": all_finite,
        "passed": passed,
    }


def evaluate_contest4d_candidate(
    cand: FractalCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4D_SIM_MS,
    warmup_ms: float = CONTEST4D_WARMUP_MS,
    early_start_ms: float = CONTEST4D_EARLY_START_MS,
    bin_ms: float = CONTEST4D_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one FractalCandidate against all 7 unrelaxed Contest 4D gates."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4d_seeds(seeds)
    invariance = verify_candidate_within_region_invariance(
        cand, species="macaque", seed=valid_seeds[0]
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4D_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_c4d_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed_c4c(
                        g,
                        sim_ms=sim_ms,
                        warmup_ms=warmup_ms,
                        early_start_ms=early_start_ms,
                        bin_ms=bin_ms,
                    )
                )
            g_ref = build_c4d_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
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

        g8 = build_c4d_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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
    evoked_prop = run_evoked_multiregion_propagation_c4d(
        cand,
        species=CONTEST4D_EVOKED_SPECIES,
        d=CONTEST4D_EVOKED_D,
        region_levels=CONTEST4D_EVOKED_REGION_LEVELS,
        seed=valid_seeds[0],
        warmup_ms=CONTEST4D_EVOKED_WARMUP_MS,
        stim_ms=CONTEST4D_EVOKED_STIM_MS,
        drive_boost_pA=CONTEST4D_EVOKED_DRIVE_BOOST_PA,
    )

    g1_invariance = bool(invariance["exact_within_region_invariance"])
    g2_zero_ov_fin = bool(
        all(
            species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
            for sp in CONTEST4D_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3_phys_rates = bool(
        all(
            CONTEST4D_FROZEN_GATES["e_rate_min_hz"]
            <= species_summary[sp][dk]["mean_rates_hz"]["E"]
            <= CONTEST4D_FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"]
            >= CONTEST4D_FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4D_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4_rate_inv = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"]
            <= CONTEST4D_FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4D_SPECIES
        )
    )
    g5_ff_scaling = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"]
            <= CONTEST4D_FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_stationary_50ms"]
            <= CONTEST4D_FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4D_SPECIES
        )
    )
    g6_8reg_comp = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < CONTEST4D_FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"]
            < CONTEST4D_FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4D_SPECIES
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
        "species": species_summary,
        "compile_8region_d5": compile_8reg,
        "evoked_multiregion_propagation": evoked_prop,
        "gates": gates,
        "n_gates_passed": int(sum(bool(v) for v in gates.values())),
        "passed": passed,
    }
