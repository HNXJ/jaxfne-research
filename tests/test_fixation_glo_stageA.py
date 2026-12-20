"""Unit and invariant tests for Fixation-GLO Stage A discriminating experiment."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_fixation_glo_stageA_discrimination as stA  # noqa: E402


def test_seed_2026_guard_and_dev_seeds() -> None:
    assert 2026 not in stA.DEV_SEEDS_8
    assert stA.DEV_SEEDS_8 == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    with pytest.raises(RuntimeError, match="2026"):
        stA._guard_seed(2026)


def test_dprime_and_auc_exact() -> None:
    pos = np.array([10.0, 11.0, 12.0, 13.0])
    neg = np.array([0.0, 1.0, 2.0, 3.0])
    res = stA.compute_dprime_and_auc(pos, neg)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["dprime"] > 5.0
    res_null = stA.compute_dprime_and_auc(pos, pos)
    assert res_null["roc_auc"] == pytest.approx(0.5)
    assert res_null["dprime"] == pytest.approx(0.0)


def test_phase_margin_math_double_integrator() -> None:
    # For m=1, beta=0, delay=0: G_p(jw) = -1/w^2 -> angle = -180 deg.
    # With zero controller lag (0 deg), loop angle = -180 -> PM = 0 deg.
    res = stA.compute_loop_phase_margin_deg(1.0, 0.0, 1.0, mass=1.0, beta=0.0, delay_s=0.0)
    assert res["loop_mag"] == pytest.approx(1.0 / ((2.0 * math.pi) ** 2), rel=1e-6)
    assert abs(res["phase_margin_deg"]) < 1e-6 or abs(res["phase_margin_deg"] - 360.0) < 1e-6


def test_symmetrize_and_scale_w_preserves_symmetry() -> None:
    W = np.arange(48, dtype=np.float64).reshape(4, 12)
    Ws = stA._symmetrize_and_scale_w(W, deriv_scale=1.6)
    assert Ws[0, 0] == pytest.approx(Ws[1, 2])
    assert Ws[0, 4] == pytest.approx(Ws[1, 6])
    assert Ws[2, 1] == pytest.approx(Ws[3, 3])
