"""Figure S3 must show the same nine model variants as the main-text table of anatomical changes."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_lansa_v5_supplement as supp  # noqa: E402


@pytest.fixture(scope="module")
def maps():
    return supp.campbell_intervention_maps(supp._load_json(supp.P5_JSON))


TABLE = json.loads(supp.CAMPBELL_JSON.read_text(encoding="utf-8"))["part1_interventions"]


def test_same_variants(maps) -> None:
    assert set(maps) == set(TABLE) == set(supp.FIGS03_LABELS)


@pytest.mark.parametrize("name", sorted(TABLE))
def test_scores_equal_the_table(maps, name: str) -> None:
    scores, _ = maps[name]
    for key in ("r_ab", "r_gm40", "ssim_100", "M_slope"):
        assert scores[key] == pytest.approx(TABLE[name][key], abs=1e-6), (name, key)
