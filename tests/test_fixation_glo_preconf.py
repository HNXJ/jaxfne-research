"""Unit and invariant tests for Fixation-GLO preconfirmatory mechanistic qualification."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_fixation_glo_preconf_qualification as pq  # noqa: E402


def test_seed_2026_locked_and_iid_entropy_properties() -> None:
    assert 2026 not in pq.DEV_SEEDS_8
    with pytest.raises(RuntimeError, match="2026"):
        pq._guard_seed(2026)

    s_det, ep_det = pq.generate_iid_conditional_stream(2018, p_rule=1.0)
    assert len(s_det) == 240 and len(ep_det) == 240
    e_det_ep1 = pq.compute_sequence_entropy_audit(s_det[:80])
    e_det_ep2 = pq.compute_sequence_entropy_audit(s_det[80:160])
    assert e_det_ep1["H_p4_given_p3_bits"] == pytest.approx(0.0, abs=1e-9)
    assert e_det_ep2["H_p4_given_p3_bits"] == pytest.approx(0.0, abs=1e-9)
    assert e_det_ep1["MI_p3_p4_bits"] > 0.9
    assert e_det_ep2["MI_p3_p4_bits"] > 0.9

    s_sto, _ = pq.generate_iid_conditional_stream(2018, p_rule=0.8)
    e_sto = pq.compute_sequence_entropy_audit(s_sto[:80])
    # Theoretical H(0.8) = 0.7219 bits; allow finite-sample tolerance on 80 trials
    assert 0.35 <= e_sto["H_p4_given_p3_bits"] <= 0.98


def test_cond_1step_tracker_strictly_causal() -> None:
    s_det, _ = pq.generate_iid_conditional_stream(2018, p_rule=1.0)
    ctx = pq.eval_cond_1step_tracker(s_det, alpha=0.15)
    # First trial prediction MUST be 0.0 (uninformed prior before observing any p4)
    assert ctx[0] == pytest.approx(0.0)
    # Mutating p4 at trial 20 MUST NOT affect prediction at trial 20 (or earlier)
    s_mut = list(s_det)
    p0, p1, p2, p3 = s_mut[20]
    s_mut[20] = (p0, p1, p2, "A" if p3 == "B" else "B")
    ctx_mut = pq.eval_cond_1step_tracker(s_mut, alpha=0.15)
    assert np.array_equal(ctx[:21], ctx_mut[:21])


def test_loop_margins_math_positive_damping() -> None:
    freqs = [0.1, 0.2, 0.5, 1.0, 2.0, 4.0]
    # Simple negative-feedback PD: C(s) = 4 + 2*s
    ctrl = [complex(4.0, 2.0 * (2.0 * math.pi * f)) for f in freqs]
    res = pq.compute_loop_margins(freqs, ctrl, mass=1.0, beta=0.5, delay_s=0.0)
    assert res["phase_margin_deg"] is not None and res["phase_margin_deg"] > 20.0
    assert res["peak_sensitivity_Ms"] > 0.0
