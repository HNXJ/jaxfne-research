"""Omission settings of OPEN-86: HN's values, schedule, cue plus force, and what the cue changes."""
from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np
import pytest

from jomission.paradigm import omission_protocol as op

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "results/omission_theory/omission_settings_smoke_2026-12-25.json"
P = op.OmissionProtocol()


def test_ruled_values_and_provenance_labels() -> None:
    assert (P.omitted_fraction, P.cue, P.force, P.on_ms, P.off_ms) == (0.15, True, True, 531.0, 500.0)
    assert P.contexts == ("AAAA", "AAAB")
    names = {f.name for f in fields(P)}
    assert set(op.RULED) | set(op.CHOSEN) <= names
    assert not set(op.RULED) & set(op.CHOSEN)
    assert {"block_trials", "lead_in_trials", "omission_removes"} <= set(op.RULED)
    assert set(op.CHOSEN) == {"impulse", "iti_ms"}


@pytest.mark.parametrize("seed", op.OMISSION_DEV_SEEDS_8)
def test_schedule_shares_separate_blocks_and_exact_omissions(seed: int) -> None:
    blocks = op.generate_blocks(P, 6, seed=seed)
    labels = [b[0] for b in blocks]
    assert labels.count("AAAA") == labels.count("AAAB") == 3
    assert labels[0] == P.contexts[seed % 2]
    for label, block in zip(labels, blocks):
        assert set(block) == {label, "AAAO"}
        om = [i for i, s in enumerate(block) if s == "AAAO"]
        assert len(om) == 6 == 0.15 * len(block)
        assert min(om) >= P.lead_in_trials and min(np.diff(om)) >= 2


def test_control_block_is_balanced() -> None:
    block = op.generate_control_block(P, seed=8018)
    assert [block.count(s) for s in ("AAAA", "AAAB", "AAAO")] == [17, 17, 6]


@pytest.mark.parametrize("seed", [1377, 2026, 2030, 3027, 4027, 4034, 5027, 6027, 7027, 0, 8017, 8027])
def test_locked_and_unlisted_seeds_refused(seed: int) -> None:
    with pytest.raises(RuntimeError):
        op.generate_blocks(P, 2, seed=seed)


def test_invalid_protocols_refused() -> None:
    for bad in ({"block_trials": 30}, {"block_trials": 20, "lead_in_trials": 16}, {"omission_removes": "cue"}):
        with pytest.raises(ValueError):
            replace(P, **bad)
    with pytest.raises(ValueError):
        op.generate_blocks(P, 3, seed=8018)


def test_cue_and_force_share_slots_and_vanish_together() -> None:
    force, cue = op.trial_force(P, "AAAB"), op.trial_cue(P, "AAAB", "AAAB")
    on = cue.any(axis=1)
    assert on.sum() == 4 * 531
    assert not force[~on].any()
    m = P.slot_mask(4)
    np.testing.assert_allclose(force[m].sum(axis=0) * 1e-3, P.impulse * op.V_FORCE["B"], rtol=1e-5)
    assert cue[m, 1].all() and not cue[m, 0].any()
    for arr in (op.trial_force(P, "AAAO"), op.trial_cue(P, "AAAO", "AAAB")):
        assert not arr[m].any()
    kept = replace(P, omission_removes="force_only")
    assert op.trial_cue(kept, "AAAO", "AAAB")[m, 1].all() and not op.trial_force(kept, "AAAO")[m].any()


def test_context_state_uses_past_trials_only_and_settles_in_the_lead_in() -> None:
    trials = ["AAAA"] * 40 + ["AAAB"] * 40
    z = op.context_memory(P, trials)
    changed = op.context_memory(P, trials[:40] + ["AAAA"] * 40)
    assert np.array_equal(z[:41], changed[:41]) and z[41] != changed[41]
    assert z[39] > 0 > z[40 + P.lead_in_trials]
    assert abs(z[40 + P.lead_in_trials] / z[39] + 1.0) < 0.025


def test_theorem_1_null_needs_the_cue_to_vanish_with_the_force() -> None:
    """A cue-driven controller with no memory cannot tell the contexts apart unless the cue stays on."""
    train = op.generate_blocks(P, 2, seed=8018)
    test = op.generate_blocks(P, 2, seed=8020)

    def cue_only(proto: op.OmissionProtocol) -> np.ndarray:
        ro = op.SharedReadout(proto, use_cue=True, use_context=False)
        ro.bank = np.zeros_like(ro.bank)
        return op.compensation_matrix(ro.fit(train), test)

    both = cue_only(P)
    np.testing.assert_allclose(both[0], both[1], atol=1e-12)
    kept = cue_only(replace(P, omission_removes="force_only"))
    assert kept[0, 0] - both[0, 0] > 0.5 and kept[1, 1] - both[1, 1] > 0.5


def test_smoke_record_reproduces() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import verify_omission_settings as smoke

    now, saved = smoke.run(), json.loads(SMOKE.read_text(encoding="utf-8"))
    assert saved["empirical_omission_data_accessed"] is False and saved["omission_firewall_preserved"] is True
    assert {**now["settings"], "contexts": list(P.contexts)} == saved["settings"]
    for key in ("ideal_prediction", "saturation"):
        for name, r in saved[key].items():
            assert now[key][name] == pytest.approx(r, rel=1e-6, abs=1e-9)
    for name, r in saved["random_control_E_A_per_block"].items():
        assert now["random_control_E_A_per_block"][name] == pytest.approx(r, rel=1e-5)
    for name, r in saved["readouts"].items():
        np.testing.assert_allclose(now["readouts"][name]["M_minus_feedback"], r["M_minus_feedback"], rtol=1e-5, atol=1e-7)
    r = saved["readouts"]
    assert r["no_context_state"]["context_separation"] < 1e-9
    assert np.abs(r["memory_gated_by_cue"]["M_minus_feedback"]).max() < 0.1
    assert r["memory_no_cue"]["context_separation"] > 2 * r["memory_and_cue"]["context_separation"]


def test_cue_gate_needs_cue():
    with pytest.raises(ValueError, match="use_cue"):
        op.SharedReadout(op.OmissionProtocol(), use_cue=False, cue_gates_memory=True)
