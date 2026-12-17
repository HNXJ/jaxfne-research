"""Unit tests for AdaptiveComputeGSDRController (T18/T19) and AGSDR-P4f artifact schema."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from jomission.agsdr_theory import AdaptiveComputeGSDRController

ROOT = Path(__file__).resolve().parents[1]
P4F_JSON = ROOT / "results" / "agsdr" / "agsdr_p4f_adaptive_compute_and_snn_v1.json"


def test_adaptive_compute_controller_budget_and_zero_aux_decisions() -> None:
    ctrl = AdaptiveComputeGSDRController(
        eps_budget=0.25,
        drift_scale=1.0,
        transition_thresh=1.25,
        k_min=1,
        k_max=10,
    )
    calls = 0

    def _r_fn(step_idx: int) -> dict[str, np.ndarray]:
        nonlocal calls
        calls += 1
        return {"w1": np.ones(4, dtype=np.float64) * (0.2 + 0.01 * step_idx)}

    w = np.zeros(4, dtype=np.float64)
    # Initial calm regime: small parameter steps -> aux_evals << step_count
    for t in range(18):
        s_vec = np.ones(4, dtype=np.float64) * 0.5
        w = w + 0.01 * s_vec
        alphas, mixed = ctrl.step_layerwise({"w1": s_vec}, lambda t=t: _r_fn(t), w)
        assert set(alphas.keys()) == {"w1"}
        assert 0.0 <= alphas["w1"] <= 1.0
        assert np.all(np.isfinite(mixed["w1"]))

    assert ctrl.step_count == 18
    assert ctrl.aux_evals == calls
    assert 1 <= ctrl.aux_evals < ctrl.step_count

    # Abrupt regime shift in S_t while (1 - alpha_mean) > 0.05 should trigger immediate recompute
    ctrl.cached_alpha = {"w1": 0.4}
    ctrl.steps_since_aux = 1
    assert ctrl.s_anchor_vec is not None
    shifted_s = -4.0 * ctrl.s_anchor_vec
    assert ctrl.should_recompute(shifted_s, 0.4) is True


def test_agsdr_p4f_artifact_schema_and_bounds() -> None:
    assert P4F_JSON.exists(), f"Missing P4f artifact: {P4F_JSON}"
    data = json.loads(P4F_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "agsdr.p4f_adaptive_compute_and_snn.v1"
    assert data["seeds_ann"] == [7001, 7002, 7003, 7004, 7005]
    assert data["seeds_snn"] == [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]

    # Block 1: T15 vs T17 minimax regret separation + noisy proxy falsifier
    b1 = data["block1_t15_t17_state_resolution"]
    floor = float(b1["theoretical_t15_floor"])
    assert floor > 0.0
    b1_methods = b1["methods"]
    for key in (
        "GradientOnly-AGSDR-B",
        "GradientOnly-AGSDR-C",
        "StateAugmented-AGSDR-WX",
        "Falsifier-NoisyStateProxy",
    ):
        entry = b1_methods[key]
        assert math.isfinite(entry["minimax_regret_mean"])
        assert math.isfinite(entry["alpha_separation_mean"])

    # Gradient-only arms cannot beat the T15 floor; state-augmented WX separates A vs B
    assert b1_methods["GradientOnly-AGSDR-B"]["minimax_regret_mean"] >= floor - 1e-12
    assert b1_methods["GradientOnly-AGSDR-C"]["minimax_regret_mean"] >= floor - 1e-12
    assert b1_methods["StateAugmented-AGSDR-WX"]["alpha_separation_mean"] > 0.1
    assert b1_methods["StateAugmented-AGSDR-WX"]["minimax_regret_mean"] < floor

    # Block 2: Adaptive K_R(t) and 3-layer MLP holdouts; no oracle cheating
    b2 = data["block2_adaptive_kr_and_deeper_ann"]
    for bm in (
        "unseen_transition_schedule",
        "nonstat_unsup_bias",
        "mlp3_16x16_corrupt",
        "mlp3_16x16_sparse",
    ):
        assert bm in b2
        bm_entry = b2[bm]
        assert bm_entry["matched_fixed_k"] >= 1
        methods = bm_entry["methods"]
        assert "Adaptive-KR-B-Layer" in methods
        assert "Fixed-B-Layer-BudgetMatched" in methods
        for m_name, m_val in methods.items():
            assert m_val["is_oracle"] is False, f"{bm}/{m_name} unexpectedly marked oracle"
            assert 0.0 <= m_val["acc_mean"] <= 1.0
            assert 0.0 <= m_val["auac_mean"] <= 1.0
            assert math.isfinite(m_val["compute_cost"]["overhead_vs_adamw_pct"])
            for c_key in ("contrast_vs_best_static", "contrast_vs_best_ssl", "contrast_vs_budget_matched_fixed"):
                ci = m_val[c_key]
                assert ci["ci95_low"] <= ci["mean_diff"] <= ci["ci95_high"]

    # Block 3: SNN 2x2 factorial + Adaptive-KR-SNN-X (n=8 seeds)
    b3 = data["block3_snn_2x2_factorial"]
    fme = b3["factorial_main_effects"]
    for prefix in ("kr_5_vs_1", "ka_5_vs_1"):
        ci = fme[f"{prefix}_ci95"]
        assert len(ci) == 2 and ci[0] <= fme[f"{prefix}_mean"] <= ci[1]
    for arm in (
        "Supervised-AdamW",
        "PiModel-SSL-0.50",
        "SNN-X-KR1-KA1",
        "SNN-X-KR5-KA1",
        "SNN-X-KR1-KA5",
        "SNN-X-KR5-KA5",
        "Adaptive-KR-SNN-X",
    ):
        row = b3["methods"][arm]
        assert row["is_oracle"] is False
        assert 0.0 <= row["acc_mean"] <= 1.0
        assert math.isfinite(row["weight_drift_mean"])
        assert math.isfinite(row["aux_step_norm_mean"])
