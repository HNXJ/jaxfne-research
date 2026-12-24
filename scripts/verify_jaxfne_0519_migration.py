"""Verify jaxfne 0.5.19 migration parity against 0.5.18 and write results/jaxfne_0519_migration.json."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
from pathlib import Path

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
WHEEL_PATH = Path("/home/hamm/.cache/claude-tmp/jaxfne_0519_wheel/jaxfne-0.5.19-py3-none-any.whl")
REF_PATH = ROOT / "manifests" / "harness" / "jaxfne_reference.json"
OUT_PATH = ROOT / "results" / "jaxfne_0519_migration.json"


def main() -> None:
    t0 = time.perf_counter()
    assert jaxfne.__version__ == "0.5.19", f"Expected jaxfne 0.5.19, got {jaxfne.__version__}"

    # 1. Canonical build parity vs 0.5.18
    built = build_jomission_model(n_per_area=100, seed=0)
    model = built[0] if isinstance(built, tuple) else built
    cfg = built[1] if isinstance(built, tuple) and len(built) > 1 else getattr(model, "config", None)
    cfg_hash = getattr(model, "config_hash", None) or getattr(cfg, "config_hash", None)
    if cfg_hash is None and hasattr(model, "manifest"):
        m = model.manifest() if callable(model.manifest) else model.manifest
        if isinstance(m, dict):
            cfg_hash = m.get("config_hash")

    # 2. Canonical JDNA develop smoke on 0.5.19
    pg = load_canonical_pseudogenome("canonical-v1-column-1000n")
    validate_genome(pg)
    nt = develop(pg, 0)
    total_nt_neurons = int(sum(layer.n_neurons for area in nt.areas for layer in area.layers))

    # 3. Check fractal_jdna multi-region kernel presence on 0.5.19
    fractal_info = {"importable": False, "has_region_levels": False}
    try:
        fmod = importlib.import_module("jaxfne.experimental_hpc.fractal_jdna")
        fractal_info["importable"] = True
        src = Path(fmod.__file__).read_text(encoding="utf-8") if fmod.__file__ else ""
        fractal_info["has_region_levels"] = "region_levels" in src
    except Exception as exc:
        fractal_info["error"] = f"{type(exc).__name__}: {exc}"

    # 4. Physics invariants (x64)
    radial = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_open = verify_pk_mass_conservation()
    pk_closed = make_closed_pk_mass_balance_check()

    wheel_sha = hashlib.sha256(WHEEL_PATH.read_bytes()).hexdigest() if WHEEL_PATH.exists() else None
    ref = json.loads(REF_PATH.read_text(encoding="utf-8")) if REF_PATH.exists() else {}

    all_ok = bool(
        cfg_hash == "05f3d334451c53d2"
        and total_nt_neurons == 1000
        and radial["passed"]
        and pk_open["passed"]
        and pk_closed["passed"]
    )
    receipt = {
        "schema": "jomission.jaxfne_migration.v1",
        "date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "authority": "PROMOTED: jaxfne 0.5.19 is the JaxFNE-Research (jomission) execution authority (owner directive 2026-12-23/24: keep every project up to date to latest published jaxfne; historical 0.5.8/0.5.17/0.5.18 receipts preserved unchanged).",
        "engine_identity": f"jaxfne {jaxfne.__version__}, jax {jax.__version__}, backend={jax.default_backend()}, venv=/home/hamm/.venvs/jomission0519gpu (0.5.17 and 0.5.18 venvs kept intact)",
        "wheel_provenance": {
            "wheel_name": WHEEL_PATH.name,
            "wheel_sha256": wheel_sha,
            "reference_digest": ref.get("digest"),
            "reference_py_files": ref.get("py_files"),
            "reference_file": "manifests/harness/jaxfne_reference.json",
        },
        "parity_vs_0518": {
            "config_hash_0518": "05f3d334451c53d2",
            "config_hash_0519": cfg_hash,
            "config_hash_exact_match": bool(cfg_hash == "05f3d334451c53d2"),
            "canonical_jdna_total_neurons": total_nt_neurons,
            "jdna_develop_ok": bool(total_nt_neurons == 1000),
            "fractal_jdna": fractal_info,
            "version_conditioning": "Historical 0.5.8, 0.5.17, and 0.5.18 receipts are preserved version-conditioned without retroactive re-execution.",
        },
        "physics_invariants": {
            "radial_meg_vs_eeg": radial,
            "pk_open_mass_balance": pk_open,
            "pk_closed_mass_balance": pk_closed,
            "all_pass": bool(radial["passed"] and pk_open["passed"] and pk_closed["passed"]),
        },
        "elapsed_s": float(time.perf_counter() - t0),
        "verdict": "PASS" if all_ok else "FAIL",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"MIGRATION_0519_VERIFY verdict={receipt['verdict']} cfg_hash={cfg_hash} jdna_n={total_nt_neurons} fractal={fractal_info}")
    print(f"  radial_meg_null={radial['max_abs_meg_radial_T_per_Am']:.2e} pk_closed={pk_closed['relative_mass_balance_error']:.2e}")


if __name__ == "__main__":
    main()
