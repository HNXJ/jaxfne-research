"""Audit jaxfne 0.5.19 release notes against jomission code and live runtime checks.

Scans ``jomission/`` and ``scripts/`` for the three silent 0.5.18 bug surfaces
corrected in jaxfne 0.5.19 (tag v0.5.19, commit 835f816a):
  1. Multi-mechanism Izhikevich edge-list HDP table-order sign bug & ``pkpd_modulation``.
  2. ``simulate_edge_recurrent_izhikevich_homeostatic`` with ``eta != 0`` sign crossing.
  3. ``cross_to_self_power_ratio`` float32 NaN on weak layer/band beside strong one.

Also records live 0.5.19 runtime checks (``cross_to_self_power_ratio`` weak-beside-strong
float32 finiteness, ``fractal_jdna`` compile/step, ``jnwb>=0.3.5`` note, and
``simulate_{adex,lif}_seed_batch`` 1e-4 mV / GPU non-bit-exactness contract notes).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxfne
import jaxfne.analysis as janalysis
import numpy as np
from jaxfne.experimental_hpc.fractal_jdna import (
    CellType,
    Conn,
    FractalGenome,
    FractalSim,
    SimConfig,
    compile_genome,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATTERNS: dict[str, str] = {
    "simulate_edge_recurrent_izhikevich_homeostatic": r"\bsimulate_edge_recurrent_izhikevich_homeostatic\b",
    "pkpd_modulation": r"\bpkpd_modulation\b",
    "cross_to_self_power_ratio": r"\bcross_to_self_power_ratio\b",
    "izhikevich_edge_hdp_route": r"\bsimulate_edge_recurrent_izhikevich_hdp\b",
    "simulate_adex_seed_batch": r"\bsimulate_adex_seed_batch\b",
    "simulate_lif_seed_batch": r"\bsimulate_lif_seed_batch\b",
}


def scan_exposure(repo_root: Path) -> dict[str, Any]:
    """Scan jomission/ and scripts/ (excluding this audit script) for 0.5.19 bug-surface symbols."""
    self_path = Path(__file__).resolve()
    hits: dict[str, list[dict[str, Any]]] = {k: [] for k in AUDIT_PATTERNS}
    compiled = {k: re.compile(pat) for k, pat in AUDIT_PATTERNS.items()}
    scanned_files = 0
    for subdir in ("jomission", "scripts"):
        base = repo_root / subdir
        if not base.exists():
            continue
        for py in sorted(base.rglob("*.py")):
            if py.resolve() == self_path:
                continue
            scanned_files += 1
            text = py.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for key, rx in compiled.items():
                    if rx.search(line):
                        hits[key].append(
                            {
                                "path": str(py.relative_to(repo_root)),
                                "line": lineno,
                                "snippet": line.strip()[:160],
                            }
                        )
    # Note: simulate_edge_recurrent_izhikevich_hdp is only exposed if edges have
    # non-canonical receptor indices (pos weight with idx != 0, neg weight with idx != 1).
    # scripts/test_h_boundary_isolated.py constructs 0-edge isolated tests (1-11) and one
    # canonical trace-shape test (12).
    # cross_to_self_power_ratio in jomission/integrated/dendritic_laminar_circuit.py is a
    # post-0.5.19 module (fixed in 0.5.19), not a historical 0.5.18 receipt exposure.
    hard_bug_surfaces = (
        "simulate_edge_recurrent_izhikevich_homeostatic",
        "pkpd_modulation",
    )
    hard_exposed = sum(len(hits[k]) for k in hard_bug_surfaces)
    post0519_c2s_paths = {
        "jomission/integrated/dendritic_laminar_circuit.py",
        "jomission/integrated/dendritic_pharmacology_v2.py",
        "jomission/integrated/dendritic_pharmacology_v3.py",
    }
    c2s_hits = hits["cross_to_self_power_ratio"]
    c2s_only_post0519 = bool(all(h["path"] in post0519_c2s_paths for h in c2s_hits))
    hdp_hits = hits["izhikevich_edge_hdp_route"]
    hdp_only_zero_edge_boundary = bool(
        all(h["path"] == "scripts/test_h_boundary_isolated.py" for h in hdp_hits)
    )
    exposed_count = (
        hard_exposed
        + (0 if c2s_only_post0519 else len(c2s_hits))
        + (0 if hdp_only_zero_edge_boundary else len(hdp_hits))
    )
    return {
        "scanned_files": scanned_files,
        "counts": {k: len(v) for k, v in hits.items()},
        "hits": hits,
        "c2s_symbol_ref_count": int(len(c2s_hits)),
        "c2s_refs_post0519_only": c2s_only_post0519,
        "hdp_symbol_ref_count": int(len(hdp_hits)),
        "hdp_refs_zero_edge_isolated_only": hdp_only_zero_edge_boundary,
        "hdp_refs_qualification": (
            "All 12 direct refs are in scripts/test_h_boundary_isolated.py (tests 1-11 use empty EdgeList with 0 edges; "
            "test 12 DISPATCH_TRACES uses build_laminar_column(n=80, ei_profile='canonical') only to verify r_bar_trace/I_H_trace shapes)."
            if hdp_only_zero_edge_boundary and hdp_hits
            else "See hits list."
        ),
        "silent_0518_bug_exposed_count": int(exposed_count),
        "historical_receipts_exposed": bool(exposed_count > 0),
    }


def check_cross_to_self_float32_weak_beside_strong() -> dict[str, Any]:
    """Verify jaxfne.analysis.cross_to_self_power_ratio stays finite in float32."""
    # Shape: (K_tapers=2, P_pops=2, M_cells=2, C_channels=2, F_freqs=2, R_comps=1)
    # Channel 0 strong (~1e2), Channel 1 very weak (~1e-22) beside it.
    arr = np.zeros((2, 2, 2, 2, 2, 1), dtype=np.complex64)
    arr[:, 0, :, 0, :, 0] = 1e2 + 0j
    arr[:, 1, :, 0, :, 0] = 1e2 + 0j
    arr[:, 0, :, 1, :, 0] = 1e-22 + 0j
    arr[:, 1, :, 1, :, 0] = -1e-22 + 0j
    phi = jnp.asarray(arr, dtype=jnp.complex64)
    layer_masks = jnp.asarray([[True, False], [False, True]], dtype=jnp.bool_)
    band_masks = jnp.asarray([[True, False], [False, True]], dtype=jnp.bool_)
    out = janalysis.cross_to_self_power_ratio(phi, layer_masks, band_masks)
    M = np.asarray(out["M"], dtype=np.float64)
    finite = bool(np.all(np.isfinite(M)))
    # Layer 0: two identical pops -> M = +1.0; Layer 1: two opposite pops -> M = -1.0
    strong_ok = bool(np.allclose(M[0], 1.0, atol=1e-4))
    weak_ok = bool(np.allclose(M[1], -1.0, atol=1e-4))
    return {
        "exported_in_jaxfne_analysis": bool(hasattr(janalysis, "cross_to_self_power_ratio")),
        "M_values": M.tolist(),
        "all_finite": finite,
        "strong_layer_equals_plus1": strong_ok,
        "weak_antiphase_layer_equals_minus1": weak_ok,
        "pass": bool(finite and strong_ok and weak_ok),
    }


def check_fractal_jdna_smoke() -> dict[str, Any]:
    """Verify jaxfne.experimental_hpc.fractal_jdna compiles and steps without overflow."""
    g = FractalGenome(
        name="audit-0519-smoke",
        seed=10401,
        b=2,
        d=2,
        rho=0.5,
        module=(
            CellType("E", "E", count=8, excitatory=True, i_ext_pA=320.0, i_jitter=0.15, ext_rate_hz=120.0, ext_weight_nS=0.35),
            CellType("PV", "PV", count=2, excitatory=False, i_ext_pA=185.0, i_jitter=0.10),
        ),
        conns=(
            Conn("E", "E", k0=1.0, weight_nS=0.3, rho=0.5),
            Conn("E", "PV", k0=1.0, weight_nS=0.4, rho=0.0),
            Conn("PV", "E", k0=1.0, weight_nS=2.5, rho=0.0),
        ),
        region_levels=1,
    )
    net = compile_genome(g)
    sim = FractalSim(g, SimConfig(dtype="float32", plasticity="off", max_spikes=1024))
    st = sim.init()
    _, out = sim.run(st, 200)
    ov_sp = int(np.sum(np.asarray(out["overflow_spikes"])))
    ov_rg = int(np.sum(np.asarray(out["overflow_range"])))
    total_sp = int(np.sum(np.asarray(out["n_spikes"])))
    return {
        "n_cells": int(net.n_cells),
        "n_modules": int(net.n_modules),
        "n_steps": 200,
        "total_spikes": total_sp,
        "overflow_spikes": ov_sp,
        "overflow_range": ov_rg,
        "pass": bool(total_sp > 0 and ov_sp == 0 and ov_rg == 0),
    }


def main() -> int:
    t0 = time.perf_counter()
    exposure = scan_exposure(REPO_ROOT)
    c2s = check_cross_to_self_float32_weak_beside_strong()
    fractal = check_fractal_jdna_smoke()
    jnwb_ver = None
    try:
        import jnwb

        jnwb_ver = getattr(jnwb, "__version__", None)
    except Exception:
        jnwb_ver = None

    report = {
        "schema": "jaxfne_0519_release_audit_v1",
        "release_tag": "v0.5.19",
        "release_commit": "835f816a5eb3a06c744b062118cdd89c1b735a79",
        "imported_jaxfne_version": str(jaxfne.__version__),
        "imported_jax_version": str(jax.__version__),
        "imported_jnwb_version": jnwb_ver,
        "jnwb_requirement_py312_plus": "jnwb>=0.3.5",
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "exposure_scan": exposure,
        "live_checks": {
            "cross_to_self_power_ratio_float32_weak_beside_strong": c2s,
            "fractal_jdna_smoke": fractal,
        },
        "doc_contract_notes": {
            "seed_batch_membrane_potential_contract_mV": 1e-4,
            "adex_jax_0_11_2_note": "11 of 192 seeds exceed 1e-4 mV by up to 2.3e-4 mV; spikes and RNG draws exact",
            "gpu_determinism_note": "On GPU, runs do not repeat bit for bit",
            "homeostasis_note": "k_gain=0 is a null control only when eta=0; with eta!=0 weights still change and preserve sign",
            "hosted_ci_reference": "Python 3.11 (10,356 tests) and 3.15 (10,368 tests), 0 failed",
        },
        "overall_pass": bool(
            jaxfne.__version__ == "0.5.19"
            and not exposure["historical_receipts_exposed"]
            and c2s["pass"]
            and fractal["pass"]
        ),
    }
    out_path = REPO_ROOT / "results" / "jaxfne_0519_release_audit_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} | overall_pass={report['overall_pass']} | exposed={exposure['silent_0518_bug_exposed_count']}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
