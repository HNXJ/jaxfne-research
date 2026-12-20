"""Unit and invariant tests for Fixation-GLO Stage B mechanistic repair."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_fixation_glo_stageB_mechanistic_repair as stB  # noqa: E402


def test_seed_2026_locked_and_balanced_conditional_stream() -> None:
    assert 2026 not in stB.DEV_SEEDS_8
    with pytest.raises(RuntimeError, match="2026"):
        stB._guard_seed(2026)
    stream, epochs = stB.generate_balanced_conditional_stream(2018)
    assert len(stream) == 240 and len(epochs) == 240
    # Exact 50/50 marginal P(p4=B) in ep1 and ep2
    p_b_ep1 = sum(1 for seq in stream[:80] if seq[3] == "B") / 80.0
    p_b_ep2 = sum(1 for seq in stream[80:160] if seq[3] == "B") / 80.0
    assert p_b_ep1 == pytest.approx(0.5)
    assert p_b_ep2 == pytest.approx(0.5)


def test_lead_tonic_weights_symmetry_and_scaling() -> None:
    W = np.ones((4, 12), dtype=np.float64)
    W_lt = stB.build_lead_tonic_weights(W, prop_scale=0.70, deriv_scale=2.40)
    assert np.allclose(W_lt[:, :4], 0.70)
    assert np.allclose(W_lt[:, 4:], 2.40)
