"""OM-SPK-2B result: the stored analysis follows from the tracked extract of the seeds, down to single omitted trials."""
import json
from pathlib import Path

import numpy as np
import pytest

from jomission.omission import mixed_control as mc

RES = Path(__file__).resolve().parents[1] / "results" / "omission_theory" / "om_spk2b"


@pytest.fixture(scope="module")
def stored():
    return [json.loads((RES / f).read_text(encoding="utf-8")) for f in ("seeds_compact.json", "analysis.json")]


def test_analysis_follows_from_the_seed_summaries(stored):
    seeds, analysis = stored[0]["seeds"], stored[1]
    assert [s["seed"] for s in seeds] == analysis["seeds"] == list(range(8035, 8043))
    again = mc.claims([s["summary"] for s in seeds], [s["first_context"] for s in seeds])
    assert again == {k: analysis[k] for k in again}
    assert all(c["supported"] for c in again["claims"].values()) and not again["leak_found"] and not again["stop"]


def test_summaries_follow_from_the_single_omitted_trials(stored):
    for s in stored[0]["seeds"]:
        ctx = np.array(s["omitted_test_trials"]["context"])
        assert set(s["omitted_test_trials"]["P"]) == set(mc.CONDITIONS)
        assert (ctx == "AAAA").sum() == (ctx == "AAAB").sum() == 12
        for name, p in s["omitted_test_trials"]["P"].items():
            a, b = (np.array(p)[ctx == c].mean(axis=0) for c in ("AAAA", "AAAB"))
            got = [a[0] - b[0], b[1] - a[1], a[0] - a[1], b[1] - b[0]]
            assert np.allclose(got, [s["summary"][name][k] for k in ("s_A", "s_B", "c_A", "c_B")], rtol=0, atol=1e-5)
