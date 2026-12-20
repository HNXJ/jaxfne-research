"""Unit and receipt tests for Fixation-GLO P4 (Autonomous Competence & Carrier Dynamics)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.fixation_boat.glo_p4_carrier_and_competence import (
    _extract_pfc_endogenous_context,
    eval_p4_carrier_and_competence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p4_carrier_and_competence_v1.json"


def test_seed_2026_strictly_blocked() -> None:
    with pytest.raises(RuntimeError):
        eval_p4_carrier_and_competence([2026])
    with pytest.raises(RuntimeError):
        _extract_pfc_endogenous_context([2026], plastic=True, tau_iti_s=0.25, n_ep1=4, n_ep2=4, n_ep3=2)


def test_static_pfc_outputs_exact_zero_context() -> None:
    """With unplastic W_p == 0, M4_Static_3Area_PFC outputs exact zero predictive differential."""
    ctx, _, _ = _extract_pfc_endogenous_context([2018], plastic=False, tau_iti_s=None, n_ep1=5, n_ep2=5, n_ep3=4)
    assert ctx.shape == (14, 1)
    assert float(abs(ctx).max()) == 0.0


def test_p4_receipt_invariants() -> None:
    if not RECEIPT_PATH.exists():
        pytest.skip("P4 receipt not yet generated")
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "fixation_glo_p4_carrier_and_competence_v1"
    assert data["seed_2026_locked"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["s_est_free_readout"] is True
    assert data["seeds"] == list(range(2018, 2026))
    # Verify all 5 regimes present in Part A
    assert len(data["part_a_autonomous_competence"]["ladder"]) == 5
    # Verify all 3 pulse amplitudes present in Part B
    assert set(data["part_b_carrier_vs_information"]["dose_response"].keys()) == {"p4_18", "p4_22", "p4_26"}
