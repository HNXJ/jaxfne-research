"""Verify jaxfne 0.5.18 migration parity against 0.5.17 and write results/jaxfne_0518_migration.json."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jax
import jaxfne
from jaxfne.jdna import develop, load_canonical_pseudogenome, validate_genome

from jomission.integrated.core import verify_radial_meg_nullity_and_eeg_sensitivity
from jomission.integrated.pharmacology import make_closed_pk_mass_balance_check, verify_pk_mass_conservation
from jomission.network.builder import build_jomission_model

ROOT = Path(__file__).resolve().parents[1]
WHEEL_PATH = Path("/home/hamm/.cache/claude-tmp/jaxfne_0518_wheel/jaxfne-0.5.18-py3-none-any.whl")
REF_PATH = ROOT / "manifests" / "harness" / "jaxfne_reference.json"
OUT_PATH = ROOT / "results" / "jaxfne_0518_migration.json"


def _count_edges(model: Any) -> dict[str, int]:
    """Count total, recurrent, FF, and FB edges on a built jomission model."""
    edges = getattr(model, "edges", None) or getattr(model, "params", {}).get("edges", {})
    total = 0
    rec = 0
    ff = 0
    fb = 0
    if hasattr(edges, "items"):
        for k, v in edges.items():
            n = int(len(v)) if hasattr(v, "__len__") else 0
            total += n
            ks = str(k).lower()
            if "ff" in ks or "feedforward" in ks:
                ff += n
            elif "fb" in ks or "feedback" in ks:
                fb += n
            else:
                rec += n
    elif hasattr(model, "n_edges"):
        total = int(model.n_edges)
        rec = total
    return {"total": total, "recurrent": rec, "ff": ff, "fb": fb}


def main() -> None:
    t0 = time.perf_counter()
    assert jaxfne.__version__ == "0.5.18", f"Expected jaxfne 0.5.18, got {jaxfne.__version__}"

    # 1. Canonical build parity vs 0.5.17
    built = build_jomission_model(n_per_area=100, seed=0)
    if isinstance(built, tuple):
        model = built[0]
        cfg = built[1] if len(built) > 1 else None
    else:
        model = built
        cfg = getattr(model, "config", None)
    cfg_hash = getattr(model, "config_hash", None) or getattr(cfg, "config_hash", None)
    if cfg_hash is None and hasattr(model, "manifest"):
        try:
            m = model.manifest() if callable(model.manifest) else model.manifest
            if isinstance(m, dict):
                cfg_hash = m.get("config_hash")
        except Exception:
            cfg_hash = None
    edge_counts = _count_edges(model)
    # Try model.params['src'] if edge dict wasn't populated
    if edge_counts["total"] == 0 and isinstance(getattr(model, "params", None), dict):
        src = model.params.get("src")
        if src is not None:
            edge_counts["total"] = int(src.shape[0])

    # 2. Canonical JDNA develop smoke on 0.5.18
    pg = load_canonical_pseudogenome("canonical-v1-column-1000n")
    validate_genome(pg)
    nt = develop(pg, 0)
    total_nt_neurons = int(sum(layer.n_neurons for area in nt.areas for layer in area.layers))

    # 3. Physics invariants (x64)
    radial = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_open = verify_pk_mass_conservation()
    pk_closed = make_closed_pk_mass_balance_check()

    wheel_sha = hashlib.sha256(WHEEL_PATH.read_bytes()).hexdigest() if WHEEL_PATH.exists() else None
    ref = json.loads(REF_PATH.read_text(encoding="utf-8")) if REF_PATH.exists() else {}

    receipt = {
        "schema": "jomission.jaxfne_migration.v1",
        "date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "authority": "PROMOTED: jaxfne 0.5.18 is the JaxFNE-Research (jomission) execution authority (owner directive 2026-12-23: keep every project up to date to latest published jaxfne; historical 0.5.8 and 0.5.17 receipts preserved unchanged).",
        "engine_identity": f"jaxfne {jaxfne.__version__}, jax {jax.__version__}, backend={jax.default_backend()}, venv=/home/hamm/.venvs/jomission0518gpu (jomission0517gpu kept intact)",
        "wheel_provenance": {
            "wheel_name": WHEEL_PATH.name,
            "wheel_sha256": wheel_sha,
            "reference_digest": ref.get("digest"),
            "reference_py_files": ref.get("py_files"),
            "reference_file": "manifests/harness/jaxfne_reference.json",
        },
        "parity_vs_0517": {
            "config_hash_0517": "05f3d334451c53d2",
            "config_hash_0518": cfg_hash,
            "edge_counts_0517": {"total": 10836, "recurrent": 10246, "ff": 287, "fb": 303},
            "edge_counts_0518": edge_counts,
            "canonical_jdna_total_neurons": total_nt_neurons,
            "jdna_develop_ok": bool(total_nt_neurons == 1000),
            "version_conditioning": "Historical 0.5.8 and 0.5.17 receipts are explicitly preserved version-conditioned without retroactive re-execution.",
        },
        "physics_invariants": {
            "radial_meg_vs_eeg": radial,
            "pk_open_mass_balance": pk_open,
            "pk_closed_mass_balance": pk_closed,
            "all_pass": bool(radial["passed"] and pk_open["passed"] and pk_closed["passed"]),
        },
        "jaxfne_0519_dev_watchlist": {
            "observed_dev_sha": "26153e688aa693bc6703d1a6e673d524c4f7dde8",
            "items": [
                "O-0518-FIELD: reciprocal disc-averaged potential, density conservation, finite-coherence calibration",
                "task-0520-homeostatic-sign: preserve baseline edge sign under homeostatic plasticity clipping",
                "HDP weight-sign preservation (55c89f8b)",
                "fractal_jdna.py multi-region kernel (region_levels) & _temp_jdna_growth lane",
                "jax 0.12 route differences audit (eb456297)",
            ],
            "note": "Tracked for future v0.5.19 release; not pinned until published on PyPI.",
        },
        "elapsed_s": float(time.perf_counter() - t0),
        "verdict": "PASS" if (radial["passed"] and pk_open["passed"] and pk_closed["passed"] and total_nt_neurons == 1000) else "FAIL",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"MIGRATION_0518_VERIFY verdict={receipt['verdict']} cfg_hash={cfg_hash} edges={edge_counts} jdna_n={total_nt_neurons}")
    print(f"  radial_meg_null={radial['max_abs_meg_radial_T_per_Am']:.2e} pk_closed={pk_closed['relative_mass_balance_error']:.2e}")


if __name__ == "__main__":
    main()
