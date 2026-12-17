"""Tests for oscillatory controllers (T23-T25) and P4g/P5a schemas."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from jomission.agsdr_theory import AdaptiveOscillatoryController, oscillatory_alpha

ROOT = Path(__file__).resolve().parents[1]
P4G_JSON = ROOT / "results" / "agsdr" / "agsdr_p4g_stochasticity_dissection_v1.json"
P5A_JSON = ROOT / "results" / "agsdr" / "agsdr_p5a_oscillatory_controls_v1.json"


def test_oscillatory_alpha_bounds_and_controller() -> None:
    for phase in np.linspace(0.0, 2.0 * np.pi, 37):
        val = oscillatory_alpha(0.50, 0.35, float(phase))
        assert 0.15 - 1e-12 <= val <= 0.85 + 1e-12

    ctrl = AdaptiveOscillatoryController(alpha_0=0.50, max_amp=0.35, ema_decay=0.80)
    psi = 0.6
    vals = []
    for k in range(60):
        theta = 0.25 * k
        # Coherent difference oscillating at phi = psi
        s_t = np.array([1.5 + 1.0 * np.cos(theta + psi), 0.2], dtype=np.float64)
        r_t = np.array([0.2, 0.2], dtype=np.float64)
        a_t = ctrl.step(s_t, r_t, theta)
        assert 0.0 <= a_t <= 1.0
        vals.append(a_t)
    assert ctrl.steps == 60
    assert ctrl.amp > 0.05


def test_p4g_stochasticity_dissection_schema() -> None:
    assert P4G_JSON.exists(), f"Missing P4g JSON: {P4G_JSON}"
    d = json.loads(P4G_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p4g_stochasticity_dissection.v1"
    assert d["seeds_ann"] == [7001, 7002, 7003, 7004, 7005]
    assert d["seeds_snn"] == [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]

    for sc in ("positive_valley", "saddle_escape"):
        sc_d = d["landscapes_t21_t22"][sc]
        for arm, row in sc_d.items():
            assert row["is_oracle"] is False
            assert math.isfinite(row["final_loss_mean"])
            assert math.isfinite(row["tr_h_sigma_mean"])
            assert row["persistence_var_ratio_mean"] > 0.0

    # Persistence check: A4 AR(1) temporally correlated noise amplifies cumulative displacement > A2 isotropic
    assert (
        d["landscapes_t21_t22"]["positive_valley"]["A4-Sup-CorrAR1Noise"]["persistence_var_ratio_mean"]
        > d["landscapes_t21_t22"]["positive_valley"]["A2-Sup-IsotropicNoise"]["persistence_var_ratio_mean"]
    )

    for bm in ("moons_corrupt", "digits_sparse"):
        for arm, row in d["ann_experiment_a"][bm].items():
            assert row["is_oracle"] is False
            assert 0.0 <= row["acc_mean"] <= 1.0

    for arm, row in d["snn_persistence_experiment_a"].items():
        assert row["is_oracle"] is False
        assert 0.0 <= row["acc_mean"] <= 1.0


def test_p5a_oscillatory_controls_schema() -> None:
    assert P5A_JSON.exists(), f"Missing P5a JSON: {P5A_JSON}"
    d = json.loads(P5A_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p5a_oscillatory_controls.v1"
    assert d["t24_cycle_average_check"]["max_abs_err"] < 1e-10

    for sc in ("phase_coupled_nonstat", "stationary_null_control"):
        for arm, row in d["ann_experiment_b"][sc].items():
            assert row["is_oracle"] is False
            assert 0.0 <= row["acc_mean"] <= 1.0

    for flbl in ("DC", "4Hz", "10Hz", "20Hz", "50Hz"):
        for arm, row in d["snn_frequency_sweep"][flbl].items():
            assert row["is_oracle"] is False
            assert 0.0 <= row["acc_mean"] <= 1.0
