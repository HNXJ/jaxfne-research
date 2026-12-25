"""Tier-0 verification for the simulated works/<work>/data/ NWB + DANDI freeze.

Checks manifest integrity, artifact sizes (< 512 KB), SHA-256 hashes, zero
forbidden/locked/retired seeds, 6/6 validation layer certificates,
DATA_MANIFEST.json pointers, and (when ``jnwb`` is installed in the active
environment) runs live read-only ``jnwb.validate_nwb()`` on all 8 NWB files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_MANIFEST = REPO_ROOT / "works" / "NWB_DANDI_FREEZE_MANIFEST.json"
EXPECTED_WORKS = (
    "lansa",
    "lansa-scz",
    "propofol",
    "fixation-glo",
    "fixation-oglo",
    "biophys-oed",
    "agsdr",
    "integrated",
)
EXPECTED_LAYERS = (
    "read",
    "pynwb_schema",
    "pynwb_core",
    "integrity",
    "nwbinspector",
    "dandi",
)
FORBIDDEN_SEEDS = frozenset({1377, 2026, *range(4027, 4035)})
MAX_NWB_BYTES = 512 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_freeze_manifest() -> dict:
    assert FREEZE_MANIFEST.is_file(), f"missing {FREEZE_MANIFEST}"
    return json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))


def test_freeze_manifest_covers_all_8_works() -> None:
    manifest = _load_freeze_manifest()
    assert manifest["schema"] == "jaxfne_research.works_nwb_dandi_freeze.v1"
    assert manifest["synthetic"] is True
    assert manifest["empirical_omission_data_accessed"] is False
    assert manifest["jaxfne_version"] == "0.5.19"
    assert manifest["experimenter"] == ["HN"]
    assert manifest["n_works"] == len(EXPECTED_WORKS)
    got_works = [entry["work"] for entry in manifest["works"]]
    assert set(got_works) == set(EXPECTED_WORKS)
    assert len(got_works) == len(EXPECTED_WORKS)


def test_all_nwb_files_and_certificates_verified() -> None:
    manifest = _load_freeze_manifest()
    for entry in manifest["works"]:
        work = entry["work"]
        seed = int(entry["seed"])
        assert seed not in FORBIDDEN_SEEDS, f"forbidden seed {seed} in {work}"

        nwb_path = REPO_ROOT / entry["nwb_path"]
        cert_path = REPO_ROOT / entry["certificate_path"]
        assert nwb_path.is_file(), f"missing NWB file {nwb_path}"
        assert cert_path.is_file(), f"missing certificate {cert_path}"

        size_bytes = nwb_path.stat().st_size
        assert 0 < size_bytes < MAX_NWB_BYTES, f"{nwb_path} size {size_bytes} >= {MAX_NWB_BYTES}"
        assert size_bytes == int(entry["nwb_bytes"])

        sha = _sha256_file(nwb_path)
        assert sha == entry["nwb_sha256"], f"SHA-256 mismatch for {nwb_path}"

        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        assert cert["schema"] == "jaxfne_research.nwb_dandi_certificate.v1"
        assert cert["work"] == work
        assert cert["nwb_sha256"] == sha
        assert int(cert["nwb_bytes"]) == size_bytes
        assert int(cert["seed"]) == seed
        assert seed not in FORBIDDEN_SEEDS
        assert cert["synthetic"] is True
        assert cert["empirical_omission_data_accessed"] is False
        assert cert["jaxfne_version"] == "0.5.19"
        assert cert["experimenter"] == ["HN"]
        assert cert["write_verify_ok"] is True
        assert cert["ok"] is True
        assert cert["complete"] is True
        assert cert["dandi_ready"] is True

        for lname in EXPECTED_LAYERS:
            lay = cert["layers"][lname]
            assert lay["status"] == "pass", f"{work} layer {lname} status={lay['status']}"
            assert int(lay["n_errors"]) == 0, f"{work} layer {lname} n_errors={lay['n_errors']}"

        dm_path = REPO_ROOT / "works" / work / "data" / "DATA_MANIFEST.json"
        assert dm_path.is_file(), f"missing {dm_path}"
        dm = json.loads(dm_path.read_text(encoding="utf-8"))
        freeze = dm["nwb_dandi_freeze"]
        assert freeze["nwb_path"] == entry["nwb_path"]
        assert freeze["certificate_path"] == entry["certificate_path"]
        assert freeze["nwb_sha256"] == sha
        assert int(freeze["nwb_bytes"]) == size_bytes
        assert freeze["dandi_ready"] is True
        assert int(freeze["layers_passed"]) == len(EXPECTED_LAYERS)
        assert freeze["synthetic"] is True
        assert freeze["jaxfne_version"] == "0.5.19"


@pytest.mark.skipif(
    importlib.util.find_spec("jnwb") is None,
    reason="jnwb not installed in this venv; live 6-layer validation runs in the jnwb venv",
)
def test_live_jnwb_validate_all_8_works() -> None:
    import jnwb

    manifest = _load_freeze_manifest()
    for entry in manifest["works"]:
        nwb_path = REPO_ROOT / entry["nwb_path"]
        report = jnwb.validate_nwb(nwb_path)
        assert report.ok, f"{entry['work']}: validate_nwb ok=False: {report}"
        assert report.complete, f"{entry['work']}: validate_nwb complete=False: {report}"
        assert report.dandi_ready, f"{entry['work']}: validate_nwb dandi_ready=False: {report}"
        for lname in EXPECTED_LAYERS:
            lay = report.layer(lname)
            assert lay.status == "pass", f"{entry['work']}: layer {lname} status={lay.status}"
            assert int(lay.n_errors) == 0, f"{entry['work']}: layer {lname} n_errors={lay.n_errors}"
