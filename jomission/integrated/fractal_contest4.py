"""Contest 4: Decorrelated multi-region AdEx fractal JDNA brains on jaxfne>=0.5.20 (originated on 0.5.19).

Directly targets the ~2x linear population Fano-factor blowup observed in
``fractal_multispecies_brain_v1.json`` (mouse 63.7->125.1, macaque 28.1->58.4,
human 29.0->54.9 across d=3->4) and 8-region d=5 genome compression
(``bytes_per_synapse < 0.05`` with ``genome_bytes < 2048``).

All 6 noncompensatory gates are frozen prior to evaluating any candidate and
are never relaxed. Any seed < 10000 is rejected by the seed firewall.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass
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

from jomission.integrated.fractal_multi_species import (
    FRACTAL_SPECIES_COUNTS,
    compact_fractal_genome_bytes,
)

CONTEST4_SPECIES: tuple[str, ...] = ("mouse", "macaque", "human")
CONTEST4_PUBLIC_SEEDS: list[int] = [10301, 10302]
CONTEST4_SIM_MS: float = 350.0
CONTEST4_WARMUP_MS: float = 50.0
CONTEST4_BIN_MS: float = 50.0

# Frozen noncompensatory gate thresholds (NEVER relax after seeing results).
FROZEN_GATES: dict[str, Any] = {
    "within_region_invariance": True,
    "zero_overflows_and_finite": True,
    "e_rate_min_hz": 2.0,
    "e_rate_max_hz": 25.0,
    "pv_rate_min_hz": 3.0,
    "max_abs_delta_e_rate_hz": 2.0,
    "max_ff_ratio_d4_over_d3": 1.40,
    "max_ff_e_d4": 15.0,
    "max_genome_bytes": 2048,
    "max_bytes_per_synapse_8reg_d5": 0.05,
}


def validate_contest4_seeds(seeds: list[int]) -> list[int]:
    """Seed firewall: forbid any seed < 10000."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    out: list[int] = []
    for s in seeds:
        sv = int(s)
        if sv < 10000:
            raise RuntimeError(
                f"Seed {sv} forbidden by Contest 4 seed firewall (must be >= 10000)"
            )
        out.append(sv)
    return out


def derive_c4_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = 7,
    lo: int = 10310,
    hi: int = 10399,
) -> list[int]:
    """Derive deterministic hidden seeds in [lo..hi] from SHA-256 of frozen public ledger."""
    if lo < 10000 or hi < lo or (hi - lo + 1) < n_hidden:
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
    return validate_contest4_seeds(chosen)


@dataclass(frozen=True)
class FractalCandidate:
    """Explicit biophysical architecture parameterized as a FractalGenome recipe."""

    name: str
    parent: str
    notes: str
    # External drive (E, PV, SOM, VIP)
    i_ext_e_pA: float
    i_ext_pv_pA: float
    i_ext_som_pA: float
    i_ext_vip_pA: float
    i_jitter_e: float
    i_jitter_inh: float
    ext_rate_e_hz: float
    ext_weight_e_nS: float
    ext_rate_pv_hz: float
    ext_weight_pv_nS: float
    ext_rate_som_hz: float
    ext_weight_som_nS: float
    ext_rate_vip_hz: float
    ext_weight_vip_nS: float
    # Connectivity (k0, weight_nS)
    k_ee: float
    w_ee_nS: float
    rho_ee: float
    k_epv: float
    w_epv_nS: float
    k_pve: float
    w_pve_nS: float
    k_pvpv: float
    w_pvpv_nS: float
    k_esom: float
    w_esom_nS: float
    k_some: float
    w_some_nS: float
    k_vipsom: float
    w_vipsom_nS: float
    k_ee_inter: float
    w_ee_inter_nS: float
    rho_ee_inter: float
    receptor_tau_ms: tuple[float, float] = (5.0, 5.0)
    w_jitter: float = 0.5


def build_contest4_candidates() -> list[FractalCandidate]:
    """Six explicit biophysical FractalGenome architectures (F0 neg control + F1..F5)."""
    return [
        FractalCandidate(
            name="F0_v1_Baseline_NegCtrl",
            parent="root",
            notes="Exact v1 baseline from fractal_multi_species.py; reproduces ~2x FF blowup and >0.05 B/syn.",
            i_ext_e_pA=320.0,
            i_ext_pv_pA=185.0,
            i_ext_som_pA=145.0,
            i_ext_vip_pA=120.0,
            i_jitter_e=0.10,
            i_jitter_inh=0.08,
            ext_rate_e_hz=80.0,
            ext_weight_e_nS=0.35,
            ext_rate_pv_hz=0.0,
            ext_weight_pv_nS=0.0,
            ext_rate_som_hz=0.0,
            ext_weight_som_nS=0.0,
            ext_rate_vip_hz=0.0,
            ext_weight_vip_nS=0.0,
            k_ee=2.0,
            w_ee_nS=0.35,
            rho_ee=0.5,
            k_epv=2.0,
            w_epv_nS=0.45,
            k_pve=2.0,
            w_pve_nS=3.50,
            k_pvpv=0.0,
            w_pvpv_nS=0.0,
            k_esom=1.0,
            w_esom_nS=0.35,
            k_some=1.0,
            w_some_nS=1.80,
            k_vipsom=1.0,
            w_vipsom_nS=1.20,
            k_ee_inter=1.0,
            w_ee_inter_nS=0.15,
            rho_ee_inter=0.5,
        ),
        FractalCandidate(
            name="F1_HighPoisson_LowDC_Het",
            parent="F0_v1_Baseline_NegCtrl",
            notes="High private Poisson drive + lower DC + i_jitter=0.22 + local PV->PV + dense k0 for <0.05 B/syn.",
            i_ext_e_pA=120.0,
            i_ext_pv_pA=90.0,
            i_ext_som_pA=80.0,
            i_ext_vip_pA=70.0,
            i_jitter_e=0.22,
            i_jitter_inh=0.18,
            ext_rate_e_hz=900.0,
            ext_weight_e_nS=0.55,
            ext_rate_pv_hz=600.0,
            ext_weight_pv_nS=0.45,
            ext_rate_som_hz=300.0,
            ext_weight_som_nS=0.35,
            ext_rate_vip_hz=300.0,
            ext_weight_vip_nS=0.35,
            k_ee=18.0,
            w_ee_nS=0.08,
            rho_ee=0.5,
            k_epv=8.0,
            w_epv_nS=0.12,
            k_pve=4.0,
            w_pve_nS=1.60,
            k_pvpv=3.0,
            w_pvpv_nS=0.90,
            k_esom=4.0,
            w_esom_nS=0.10,
            k_some=2.0,
            w_some_nS=0.60,
            k_vipsom=2.0,
            w_vipsom_nS=0.50,
            k_ee_inter=8.0,
            w_ee_inter_nS=0.03,
            rho_ee_inter=0.5,
            receptor_tau_ms=(4.0, 4.0),
        ),
        FractalCandidate(
            name="F2_Balanced_AI_FastPV",
            parent="F1_HighPoisson_LowDC_Het",
            notes="Balanced asynchronous irregular regime: stronger private Poisson, i_jitter=0.25, fast PV->E & PV->PV.",
            i_ext_e_pA=60.0,
            i_ext_pv_pA=60.0,
            i_ext_som_pA=60.0,
            i_ext_vip_pA=60.0,
            i_jitter_e=0.25,
            i_jitter_inh=0.20,
            ext_rate_e_hz=1200.0,
            ext_weight_e_nS=0.60,
            ext_rate_pv_hz=800.0,
            ext_weight_pv_nS=0.50,
            ext_rate_som_hz=400.0,
            ext_weight_som_nS=0.40,
            ext_rate_vip_hz=350.0,
            ext_weight_vip_nS=0.35,
            k_ee=18.0,
            w_ee_nS=0.06,
            rho_ee=0.5,
            k_epv=8.0,
            w_epv_nS=0.10,
            k_pve=4.0,
            w_pve_nS=1.40,
            k_pvpv=3.0,
            w_pvpv_nS=1.00,
            k_esom=4.0,
            w_esom_nS=0.08,
            k_some=2.0,
            w_some_nS=0.55,
            k_vipsom=2.0,
            w_vipsom_nS=0.50,
            k_ee_inter=8.0,
            w_ee_inter_nS=0.02,
            rho_ee_inter=0.5,
            receptor_tau_ms=(4.0, 3.5),
        ),
        FractalCandidate(
            name="F3_StrongDecorrel_PV_Jitter28",
            parent="F2_Balanced_AI_FastPV",
            notes="Near-zero DC on E, high private Poisson (1600 Hz), i_jitter=0.28, strong fast PV->PV decorrelation.",
            i_ext_e_pA=20.0,
            i_ext_pv_pA=40.0,
            i_ext_som_pA=50.0,
            i_ext_vip_pA=50.0,
            i_jitter_e=0.28,
            i_jitter_inh=0.22,
            ext_rate_e_hz=1600.0,
            ext_weight_e_nS=0.65,
            ext_rate_pv_hz=1000.0,
            ext_weight_pv_nS=0.55,
            ext_rate_som_hz=450.0,
            ext_weight_som_nS=0.40,
            ext_rate_vip_hz=400.0,
            ext_weight_vip_nS=0.35,
            k_ee=18.0,
            w_ee_nS=0.04,
            rho_ee=0.5,
            k_epv=8.0,
            w_epv_nS=0.08,
            k_pve=4.0,
            w_pve_nS=1.30,
            k_pvpv=3.0,
            w_pvpv_nS=1.20,
            k_esom=4.0,
            w_esom_nS=0.08,
            k_some=2.0,
            w_some_nS=0.50,
            k_vipsom=2.0,
            w_vipsom_nS=0.45,
            k_ee_inter=8.0,
            w_ee_inter_nS=0.015,
            rho_ee_inter=0.5,
            receptor_tau_ms=(3.5, 3.0),
        ),
        FractalCandidate(
            name="F4_UltraAI_SparseWeakEE",
            parent="F3_StrongDecorrel_PV_Jitter28",
            notes="Zero DC on E, 2000 Hz private Poisson, i_jitter=0.30, weak local+inter-region E->E, SOM laminar damping.",
            i_ext_e_pA=0.0,
            i_ext_pv_pA=30.0,
            i_ext_som_pA=40.0,
            i_ext_vip_pA=40.0,
            i_jitter_e=0.30,
            i_jitter_inh=0.25,
            ext_rate_e_hz=2000.0,
            ext_weight_e_nS=0.70,
            ext_rate_pv_hz=1200.0,
            ext_weight_pv_nS=0.55,
            ext_rate_som_hz=500.0,
            ext_weight_som_nS=0.45,
            ext_rate_vip_hz=400.0,
            ext_weight_vip_nS=0.40,
            k_ee=18.0,
            w_ee_nS=0.025,
            rho_ee=0.5,
            k_epv=8.0,
            w_epv_nS=0.06,
            k_pve=4.0,
            w_pve_nS=1.10,
            k_pvpv=3.0,
            w_pvpv_nS=1.20,
            k_esom=4.0,
            w_esom_nS=0.06,
            k_some=2.0,
            w_some_nS=0.50,
            k_vipsom=2.0,
            w_vipsom_nS=0.45,
            k_ee_inter=8.0,
            w_ee_inter_nS=0.01,
            rho_ee_inter=0.5,
            receptor_tau_ms=(3.5, 3.0),
        ),
        FractalCandidate(
            name="F5_Balanced_Dense_LocalPV_SOM",
            parent="F2_Balanced_AI_FastPV",
            notes="Higher connectivity density for strong 8-region compression (~0.02 B/syn) with weak balanced E->E.",
            i_ext_e_pA=40.0,
            i_ext_pv_pA=50.0,
            i_ext_som_pA=50.0,
            i_ext_vip_pA=50.0,
            i_jitter_e=0.26,
            i_jitter_inh=0.20,
            ext_rate_e_hz=1800.0,
            ext_weight_e_nS=0.62,
            ext_rate_pv_hz=1100.0,
            ext_weight_pv_nS=0.52,
            ext_rate_som_hz=450.0,
            ext_weight_som_nS=0.42,
            ext_rate_vip_hz=350.0,
            ext_weight_vip_nS=0.38,
            k_ee=24.0,
            w_ee_nS=0.03,
            rho_ee=0.5,
            k_epv=10.0,
            w_epv_nS=0.07,
            k_pve=5.0,
            w_pve_nS=1.10,
            k_pvpv=3.0,
            w_pvpv_nS=1.10,
            k_esom=4.0,
            w_esom_nS=0.06,
            k_some=2.0,
            w_some_nS=0.45,
            k_vipsom=2.0,
            w_vipsom_nS=0.40,
            k_ee_inter=10.0,
            w_ee_inter_nS=0.01,
            rho_ee_inter=0.5,
            receptor_tau_ms=(3.5, 3.0),
        ),
    ]


def build_candidate_genome(
    cand: FractalCandidate,
    species: str,
    *,
    d: int = 3,
    region_levels: int = 2,
    seed: int = 10301,
) -> FractalGenome:
    validate_contest4_seeds([seed])
    key = species.strip().lower()
    if key not in FRACTAL_SPECIES_COUNTS:
        raise ValueError(f"Unknown species {species!r}; expected one of {CONTEST4_SPECIES}")
    c = FRACTAL_SPECIES_COUNTS[key]
    module = (
        CellType(
            "E",
            "E",
            count=c["E"],
            excitatory=True,
            i_ext_pA=cand.i_ext_e_pA,
            i_jitter=cand.i_jitter_e,
            ext_rate_hz=cand.ext_rate_e_hz,
            ext_weight_nS=cand.ext_weight_e_nS,
        ),
        CellType(
            "PV",
            "PV",
            count=c["PV"],
            excitatory=False,
            i_ext_pA=cand.i_ext_pv_pA,
            i_jitter=cand.i_jitter_inh,
            ext_rate_hz=cand.ext_rate_pv_hz,
            ext_weight_nS=cand.ext_weight_pv_nS,
        ),
        CellType(
            "SOM",
            "SOM",
            count=c["SOM"],
            excitatory=False,
            i_ext_pA=cand.i_ext_som_pA,
            i_jitter=cand.i_jitter_inh,
            ext_rate_hz=cand.ext_rate_som_hz,
            ext_weight_nS=cand.ext_weight_som_nS,
        ),
        CellType(
            "VIP",
            "VIP",
            count=c["VIP"],
            excitatory=False,
            i_ext_pA=cand.i_ext_vip_pA,
            i_jitter=cand.i_jitter_inh,
            ext_rate_hz=cand.ext_rate_vip_hz,
            ext_weight_nS=cand.ext_weight_vip_nS,
        ),
    )
    conns: list[Conn] = [
        Conn("E", "E", k0=cand.k_ee, weight_nS=cand.w_ee_nS, rho=cand.rho_ee),
        Conn("E", "PV", k0=cand.k_epv, weight_nS=cand.w_epv_nS, rho=0.0),
        Conn("PV", "E", k0=cand.k_pve, weight_nS=cand.w_pve_nS, rho=0.0),
    ]
    if cand.k_pvpv > 0.0 and cand.w_pvpv_nS > 0.0:
        conns.append(Conn("PV", "PV", k0=cand.k_pvpv, weight_nS=cand.w_pvpv_nS, rho=0.0))
    conns.extend(
        [
            Conn("E", "SOM", k0=cand.k_esom, weight_nS=cand.w_esom_nS, rho=0.0),
            Conn("SOM", "E", k0=cand.k_some, weight_nS=cand.w_some_nS, rho=0.0),
            Conn("VIP", "SOM", k0=cand.k_vipsom, weight_nS=cand.w_vipsom_nS, rho=0.0),
            Conn(
                "E",
                "E",
                k0=cand.k_ee_inter,
                weight_nS=cand.w_ee_inter_nS,
                rho=cand.rho_ee_inter,
                first_level=1,
            ),
        ]
    )
    return FractalGenome(
        name=f"c4-{cand.name}-{key}-r{region_levels}-d{d}",
        seed=int(seed),
        b=2,
        d=int(d),
        rho=0.5,
        module=module,
        conns=tuple(conns),
        region_levels=int(region_levels),
        receptor_tau_ms=cand.receptor_tau_ms,
        w_jitter=cand.w_jitter,
    )


def verify_candidate_within_region_invariance(
    cand: FractalCandidate,
    *,
    species: str = "macaque",
    seed: int = 10301,
) -> dict[str, Any]:
    """Verify region-0 internal synapses stay bit-for-bit identical when depth grows d=3 -> d=4."""
    validate_contest4_seeds([seed])
    g3 = build_candidate_genome(cand, species, d=3, region_levels=2, seed=seed)
    g4 = build_candidate_genome(cand, species, d=4, region_levels=2, seed=seed)
    n3 = compile_genome(g3)
    compile_genome(g4)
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
    exact_match = (s3 == s4) and len(s3) > 0
    return {
        "species": species,
        "region0_d3_synapses": int(len(s3)),
        "region0_d4_subblock_synapses": int(len(s4)),
        "exact_within_region_invariance": bool(exact_match),
    }


def _simulate_one_seed(
    g: FractalGenome,
    *,
    sim_ms: float = CONTEST4_SIM_MS,
    warmup_ms: float = CONTEST4_WARMUP_MS,
    bin_ms: float = CONTEST4_BIN_MS,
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
    bw = int(round(bin_ms / g.dt_ms))
    n_all_bins = n_spikes.shape[0] // bw
    all_bins_e = np.sum(n_spikes[: n_all_bins * bw, 0].reshape(n_all_bins, bw), axis=1)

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
        # Diagnostic only (does NOT relax Gate 5): late-window FF and linear-detrended FF
        late = binned[-3:] if nb >= 3 else binned
        ff_late = float(np.var(late) / max(1e-9, float(np.mean(late))))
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
        ff_late = float("nan")
        ff_detrended = float("nan")

    return {
        "seed": int(g.seed),
        "rates_hz": rates_hz,
        "e_fano_50ms": ff_e,
        "e_fano_late_150ms": ff_late,
        "e_fano_detrended_50ms": ff_detrended,
        "n_bins": int(nb),
        "mean_e_spikes_per_bin": float(np.mean(binned)),
        "var_e_spikes_per_bin": float(np.var(binned)),
        "overflow_spikes": ov_sp,
        "overflow_range": ov_rg,
        "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
        "all_finite": bool(all(np.isfinite(v) for v in rates_hz.values()) and np.isfinite(ff_e)),
        "all_bins_e_counts": all_bins_e.tolist(),
        "binned_e_counts": binned.tolist(),
    }


def evaluate_contest4_candidate(
    cand: FractalCandidate,
    seeds: list[int],
    *,
    sim_ms: float = CONTEST4_SIM_MS,
    warmup_ms: float = CONTEST4_WARMUP_MS,
    bin_ms: float = CONTEST4_BIN_MS,
) -> dict[str, Any]:
    """Evaluate one FractalCandidate across all 3 species (d=3, d=4) and 8-region d=5 compile."""
    t0 = time.perf_counter()
    valid_seeds = validate_contest4_seeds(seeds)
    invariance = verify_candidate_within_region_invariance(
        cand, species="macaque", seed=valid_seeds[0]
    )

    species_summary: dict[str, Any] = {}
    compile_8reg: dict[str, Any] = {}
    max_genome_bytes = 0

    for sp in CONTEST4_SPECIES:
        sp_depths: dict[str, Any] = {}
        for d in (3, 4):
            seed_runs = []
            for sv in valid_seeds:
                g = build_candidate_genome(cand, sp, d=d, region_levels=2, seed=sv)
                seed_runs.append(
                    _simulate_one_seed(g, sim_ms=sim_ms, warmup_ms=warmup_ms, bin_ms=bin_ms)
                )
            g_ref = build_candidate_genome(cand, sp, d=d, region_levels=2, seed=valid_seeds[0])
            net_ref = compile_genome(g_ref)
            gb = compact_fractal_genome_bytes(g_ref)
            max_genome_bytes = max(max_genome_bytes, gb)
            n_syn = int(sum(r.total for r in net_ref.rules))

            mean_rates = {
                ct.name: float(np.mean([sr["rates_hz"][ct.name] for sr in seed_runs]))
                for ct in g_ref.module
            }
            per_seed_ff = [sr["e_fano_50ms"] for sr in seed_runs]
            mean_ff = float(np.mean(per_seed_ff))
            mean_ff_late = float(np.mean([sr["e_fano_late_150ms"] for sr in seed_runs]))
            mean_ff_detrended = float(np.mean([sr["e_fano_detrended_50ms"] for sr in seed_runs]))
            mean_all_bins_e = np.mean(
                np.asarray([sr["all_bins_e_counts"] for sr in seed_runs], dtype=np.float64),
                axis=0,
            ).tolist()
            # Pooled across all (seed, bin) observations for transparency
            pooled_bins = np.asarray(
                [b for sr in seed_runs for b in sr["binned_e_counts"]], dtype=np.float64
            )
            pooled_ff = float(np.var(pooled_bins) / max(1e-9, np.mean(pooled_bins)))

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
                "per_seed_e_fano_50ms": per_seed_ff,
                "mean_e_fano_50ms": mean_ff,
                "pooled_e_fano_50ms": pooled_ff,
                "mean_e_fano_late_150ms_diag": mean_ff_late,
                "mean_e_fano_detrended_50ms_diag": mean_ff_detrended,
                "mean_all_bins_e_counts_diag": mean_all_bins_e,
                "overflow_spikes": ov_sp,
                "overflow_range": ov_rg,
                "zero_overflows": bool(ov_sp == 0 and ov_rg == 0),
                "all_finite": all_fin,
            }

        r_e_d3 = sp_depths["d3"]["mean_rates_hz"]["E"]
        r_e_d4 = sp_depths["d4"]["mean_rates_hz"]["E"]
        ff_d3 = sp_depths["d3"]["mean_e_fano_50ms"]
        ff_d4 = sp_depths["d4"]["mean_e_fano_50ms"]
        species_summary[sp] = {
            **sp_depths,
            "delta_r_e_hz": float(r_e_d4 - r_e_d3),
            "abs_delta_r_e_hz": float(abs(r_e_d4 - r_e_d3)),
            "ff_ratio_d4_over_d3": float(ff_d4 / max(ff_d3, 1e-6)),
            "pooled_ff_ratio_d4_over_d3": float(
                sp_depths["d4"]["pooled_e_fano_50ms"] / max(sp_depths["d3"]["pooled_e_fano_50ms"], 1e-6)
            ),
        }

        # 8-region (region_levels=3, d=5) compilation & compression check
        g8 = build_candidate_genome(cand, sp, d=5, region_levels=3, seed=valid_seeds[0])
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

    # Evaluate the 6 frozen noncompensatory gates
    g1_invariance = bool(invariance["exact_within_region_invariance"])
    g2_zero_ov_fin = bool(
        all(
            species_summary[sp][dk]["zero_overflows"] and species_summary[sp][dk]["all_finite"]
            for sp in CONTEST4_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g3_phys_rates = bool(
        all(
            FROZEN_GATES["e_rate_min_hz"] <= species_summary[sp][dk]["mean_rates_hz"]["E"] <= FROZEN_GATES["e_rate_max_hz"]
            and species_summary[sp][dk]["mean_rates_hz"]["PV"] >= FROZEN_GATES["pv_rate_min_hz"]
            for sp in CONTEST4_SPECIES
            for dk in ("d3", "d4")
        )
    )
    g4_rate_inv = bool(
        all(
            species_summary[sp]["abs_delta_r_e_hz"] <= FROZEN_GATES["max_abs_delta_e_rate_hz"]
            for sp in CONTEST4_SPECIES
        )
    )
    g5_ff_scaling = bool(
        all(
            species_summary[sp]["ff_ratio_d4_over_d3"] <= FROZEN_GATES["max_ff_ratio_d4_over_d3"]
            and species_summary[sp]["d4"]["mean_e_fano_50ms"] <= FROZEN_GATES["max_ff_e_d4"]
            for sp in CONTEST4_SPECIES
        )
    )
    g6_8reg_comp = bool(
        all(
            compile_8reg[sp]["genome_bytes"] < FROZEN_GATES["max_genome_bytes"]
            and compile_8reg[sp]["bytes_per_synapse"] < FROZEN_GATES["max_bytes_per_synapse_8reg_d5"]
            for sp in CONTEST4_SPECIES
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
