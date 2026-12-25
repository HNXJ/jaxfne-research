"""The stored OM-SPK-1 pilot result agrees with itself: contrasts and session shape. Runs no simulation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import omission_spk1_atlas as atlas  # noqa: E402

from jomission.omission import spiking_v1 as m  # noqa: E402

R = json.loads(atlas.PILOT.read_text(encoding="utf-8"))


def test_contrasts_recomputed_from_trials_match_the_stored_ones() -> None:
    d_e, d_p = atlas.contrasts(R, "E"), atlas.contrasts(R, "P")
    for i, arm in enumerate(atlas.ARMS):  # also fixes the row order, which the file does not name
        a = R["arms"][arm]
        assert d_e[i] == pytest.approx([a["d_A"], a["d_B"]], abs=2e-5)
        assert d_p[i] == pytest.approx([a["prediction_only"]["d_A"], a["prediction_only"]["d_B"]], abs=2e-5)


def test_the_session_is_the_sealed_one() -> None:
    start = json.loads(atlas.PILOT.with_name("om_spk1_pilot_seed8018_start.json").read_text(encoding="utf-8"))
    assert R["head"] == R["seal_commit"] == start["head"] == "8928c7a689119c35a249dd6a36019025eb18b7b9"
    assert (R["seed"], len(R["trials"]), R["phase"].count("test")) == (8018, 840, 160)
    assert not R["empirical_omission_data_accessed"] and not R["S7_runtime_exceeded"]
    assert all(a["stop"] == m.stop_rules(arm, a) == [] for arm, a in R["arms"].items())
