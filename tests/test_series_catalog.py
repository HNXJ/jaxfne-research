"""Tests validating manifests/series_catalog.json integrity and on-disk paths."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "manifests" / "series_catalog.json"

PATH_FIELDS = (
    "manuscript",
    "manuscript_pdf",
    "additional_manuscripts",
    "code_paths",
    "formal_paths",
    "doc_paths",
    "atlas_pages",
)


def _iter_referenced_paths(series_entry: dict) -> list[str]:
    out: list[str] = []
    for field in PATH_FIELDS:
        val = series_entry.get(field)
        if isinstance(val, str):
            out.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    out.append(item)
    return out


def test_series_catalog_schema_and_eight_series() -> None:
    assert CATALOG_PATH.exists(), f"Missing {CATALOG_PATH}"
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "jomission.series_catalog.v1"
    assert data["jaxfne_authority"] == "0.5.19"
    assert data["empirical_omission_data_accessed"] is False

    pillars = data["pillars"]
    assert len(pillars) == 3
    pillar_ids = {p["id"] for p in pillars}
    assert pillar_ids == {
        "models_of_data",
        "mechanistic_insights",
        "autonomous_discovery_and_methods",
    }

    series = data["series"]
    assert len(series) == 8
    series_ids = [s["id"] for s in series]
    assert series_ids == [f"S{i}" for i in range(1, 9)]

    covered_by_pillars = [sid for p in pillars for sid in p["series_ids"]]
    assert sorted(covered_by_pillars) == sorted(series_ids)
    assert len(covered_by_pillars) == len(set(covered_by_pillars))

    for s in series:
        assert s["pillar"] in pillar_ids
        assert s["name"].strip()
        assert s["short_name"].strip()
        assert _iter_referenced_paths(s), f"Series {s['id']} has no referenced paths"


def test_series_catalog_all_referenced_paths_exist() -> None:
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert (REPO_ROOT / data["jaxfne_authority_evidence"]).exists()

    missing: list[str] = []
    for s in data["series"]:
        for rel_path in _iter_referenced_paths(s):
            if not (REPO_ROOT / rel_path).exists():
                missing.append(f"{s['id']}: {rel_path}")
    assert not missing, f"Missing paths referenced in series_catalog.json: {missing}"
