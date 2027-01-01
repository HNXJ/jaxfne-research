"""Contest 4 Brick 0: Real biophysical multi-region AdEx fractal JDNA brains on jaxfne>=0.5.20 (originated on 0.5.19).

Uses ``jaxfne.experimental_hpc.fractal_jdna`` directly with exact ``ADEX_CELL_TYPE_DEFAULTS``
keys (``E``, ``PV``, ``SOM``, ``VIP``) and ``region_levels`` to build:
  - Qualitative ``mouse``, ``macaque``, and ``human`` 4-region (``region_levels=2``) and
    8-region (``region_levels=3``) cortical hierarchies.
  - Local inhibition (``rho=0`` on ``PV -> E``) to preserve E firing rate across tree depth.
  - Exact within-region synapse invariance check (``d=3 -> d=4``).
  - Live ``FractalSim.run`` firing rates, zero-overflow checks, and compression ratios.
"""
from __future__ import annotations

import dataclasses
import json
import time
from typing import Any

import numpy as np
from jaxfne.experimental_hpc.fractal_jdna import (
    CellType,
    Conn,
    FractalGenome,
    FractalSim,
    SimConfig,
    compile_genome,
    enumerate_edges,
)

FRACTAL_SPECIES_COUNTS: dict[str, dict[str, int]] = {
    # Exact AdEx keys: E, PV, SOM, VIP (qualitative laminar composition scaffolds)
    "mouse": {"E": 40, "PV": 5, "SOM": 3, "VIP": 2},
    "macaque": {"E": 36, "PV": 7, "SOM": 4, "VIP": 3},
    "human": {"E": 33, "PV": 8, "SOM": 4, "VIP": 5},
}

FRACTAL_SEEDS: dict[str, int] = {
    "mouse": 9701,
    "macaque": 9702,
    "human": 9703,
}


def build_fractal_species_genome(
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int | None = None,
) -> FractalGenome:
    key = species.strip().lower()
    if key not in FRACTAL_SPECIES_COUNTS:
        raise ValueError(f"Unknown species {species!r}; expected one of {tuple(FRACTAL_SPECIES_COUNTS)}")
    c = FRACTAL_SPECIES_COUNTS[key]
    sv = int(seed if seed is not None else FRACTAL_SEEDS[key])
    module = (
        CellType("E", "E", count=c["E"], excitatory=True, i_ext_pA=320.0, i_jitter=0.10, ext_rate_hz=80.0, ext_weight_nS=0.35),
        CellType("PV", "PV", count=c["PV"], excitatory=False, i_ext_pA=185.0, i_jitter=0.08),
        CellType("SOM", "SOM", count=c["SOM"], excitatory=False, i_ext_pA=145.0, i_jitter=0.08),
        CellType("VIP", "VIP", count=c["VIP"], excitatory=False, i_ext_pA=120.0, i_jitter=0.08),
    )
    conns = (
        Conn("E", "E", k0=2.0, weight_nS=0.35, rho=0.5),
        Conn("E", "PV", k0=2.0, weight_nS=0.45, rho=0.0),
        Conn("PV", "E", k0=2.0, weight_nS=3.50, rho=0.0),  # local inhibition preserves rate across depth
        Conn("E", "SOM", k0=1.0, weight_nS=0.35, rho=0.0),
        Conn("SOM", "E", k0=1.0, weight_nS=1.80, rho=0.0),
        Conn("VIP", "SOM", k0=1.0, weight_nS=1.20, rho=0.0),
        Conn("E", "E", k0=1.0, weight_nS=0.15, rho=0.5, first_level=1),  # inter-region coupling
    )
    return FractalGenome(
        name=f"fractal-{key}-r{region_levels}-d{d}",
        seed=sv,
        b=2,
        d=int(d),
        rho=0.5,
        module=module,
        conns=conns,
        region_levels=int(region_levels),
    )


def compact_fractal_genome_bytes(g: FractalGenome) -> int:
    d = dataclasses.asdict(g)
    d.pop("name", None)
    d.pop("seed", None)
    return len(json.dumps(d, separators=(",", ":"), sort_keys=True).encode("utf-8"))


def verify_within_region_synapse_invariance(species: str = "macaque") -> dict[str, Any]:
    """Verify region-0 internal synapses stay bit-for-bit identical when depth grows d=3 -> d=4."""
    g3 = build_fractal_species_genome(species, d=3, region_levels=2)
    g4 = build_fractal_species_genome(species, d=4, region_levels=2)
    n3 = compile_genome(g3)
    n4 = compile_genome(g4)
    e3 = enumerate_edges(g3)
    e4 = enumerate_edges(g4)

    n_mod = n3.n_mod
    # Region 0 in d=3 spans 2^(3-2)=2 modules; in d=4 it spans 2^(4-2)=4 modules (first 2 match!).
    r0_cells_d3 = 2 * n_mod
    m3 = (e3["pre"] < r0_cells_d3) & (e3["post"] < r0_cells_d3)
    m4 = (e4["pre"] < r0_cells_d3) & (e4["post"] < r0_cells_d3)

    s3 = sorted(zip(e3["pre"][m3].tolist(), e3["post"][m3].tolist(), e3["weight_units"][m3].tolist(), e3["delay_steps"][m3].tolist()))
    s4 = sorted(zip(e4["pre"][m4].tolist(), e4["post"][m4].tolist(), e4["weight_units"][m4].tolist(), e4["delay_steps"][m4].tolist()))
    exact_match = (s3 == s4) and len(s3) > 0
    return {
        "species": species,
        "region0_d3_synapses": int(len(s3)),
        "region0_d4_subblock_synapses": int(len(s4)),
        "n_cells_d3": int(n3.n_cells),
        "n_cells_d4": int(n4.n_cells),
        "exact_within_region_invariance": bool(exact_match),
    }


def run_fractal_multispecies_benchmark(*, sim_ms: float = 300.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    invariance = verify_within_region_synapse_invariance("macaque")

    species_runs: dict[str, Any] = {}
    for sp in ("mouse", "macaque", "human"):
        entries = {}
        for d in (3, 4):
            g = build_fractal_species_genome(sp, d=d, region_levels=2)
            net = compile_genome(g)
            g_bytes = compact_fractal_genome_bytes(g)
            n_syn = int(sum(r.total for r in net.rules))
            n_steps = int(round(sim_ms / g.dt_ms))
            sim = FractalSim(g, SimConfig(dtype="float32", plasticity="off", max_spikes=4096))
            st = sim.init()
            _, out = sim.run(st, n_steps)
            n_spikes = np.asarray(out["n_spikes"], dtype=np.float64)  # (T, n_types)
            ov_sp = int(np.sum(np.asarray(out["overflow_spikes"])))
            ov_rg = int(np.sum(np.asarray(out["overflow_range"])))
            dur_s = sim_ms * 1e-3
            rates_hz = {
                ct.name: float(np.sum(n_spikes[:, idx]) / (net.n_modules * ct.count * dur_s))
                for idx, ct in enumerate(g.module)
            }
            # 50 ms bin E-cell group Fano factor (discard first 50 ms warmup)
            bw = int(round(50.0 / g.dt_ms))
            e_sp = n_spikes[bw:, 0]
            nb = e_sp.size // bw
            binned = np.sum(e_sp[: nb * bw].reshape(nb, bw), axis=1) if nb > 0 else np.array([1.0])
            ff_e = float(np.var(binned) / max(1e-9, np.mean(binned)))

            entries[f"d{d}"] = {
                "n_regions": int(2**g.region_levels),
                "n_modules": int(net.n_modules),
                "n_cells": int(net.n_cells),
                "n_synapses": n_syn,
                "genome_bytes": int(g_bytes),
                "bytes_per_neuron": float(g_bytes / max(1, net.n_cells)),
                "bytes_per_synapse": float(g_bytes / max(1, n_syn)),
                "rates_hz": rates_hz,
                "e_fano_50ms": ff_e,
                "overflow_spikes": ov_sp,
                "overflow_range": ov_rg,
                "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
                "all_finite": bool(all(np.isfinite(v) for v in rates_hz.values())),
            }
        species_runs[sp] = entries

    # 8-region (region_levels=3, d=5) compile/compression scaling check (no long CPU sim needed)
    compile_8reg = {}
    for sp in ("mouse", "macaque", "human"):
        g8 = build_fractal_species_genome(sp, d=5, region_levels=3)
        net8 = compile_genome(g8)
        gb = compact_fractal_genome_bytes(g8)
        ns = int(sum(r.total for r in net8.rules))
        compile_8reg[sp] = {
            "n_regions": 8,
            "n_modules": int(net8.n_modules),
            "n_cells": int(net8.n_cells),
            "n_synapses": ns,
            "genome_bytes": int(gb),
            "bytes_per_neuron": float(gb / max(1, net8.n_cells)),
            "bytes_per_synapse": float(gb / max(1, ns)),
        }

    all_zero_ov = all(e["zero_overflows"] for s in species_runs.values() for e in s.values())
    all_fin = all(e["all_finite"] for s in species_runs.values() for e in s.values())
    return {
        "schema": "fractal_multispecies_brain_v1",
        "jaxfne_version_target": "0.5.19",
        "empirical_omission_data_accessed": False,
        "qualitative_laminar_scaffolds_only": True,
        "sim_ms": float(sim_ms),
        "elapsed_s": float(time.perf_counter() - t0),
        "within_region_invariance": invariance,
        "species_4region_simulations": species_runs,
        "species_8region_d5_compilation": compile_8reg,
        "all_zero_overflows": bool(all_zero_ov),
        "all_finite": bool(all_fin),
    }
