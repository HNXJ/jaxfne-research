"""Verification tests for LANSA-P12 analytical transfer-function and two-area loop theory."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "lansa_p12_loop_theory_v1.json"
FIG_PATH = ROOT / "results" / "lansa_divergence" / "fig_lansa_p12_loop_theory.png"


def test_lansa_p12_loop_theory_receipt() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 10_000
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p12_loop_theory_v1"
    assert d["simulation_type"] == "ANALYTICAL_LINEARIZED_NO_SPIKING"

    # Conduction delay alone does NOT select theta under fast AMPA positive feedback
    kc = d["key_conclusions"]
    assert kc["conduction_delay_alone_selects_theta"] is False
    assert 15.0 < kc["fast_ampa_pos_fb_at_30ms_hz"] < 30.0  # alpha/beta, not theta
    assert 4.0 <= kc["inh_fb_nmda50_sst_at_30ms_hz"] <= 8.0
    assert 4.0 <= kc["inh_fb_nmda100_sst_at_30ms_hz"] <= 8.0

    # Local column resolvent is subcritical across all audited kappa
    for kap in ("kappa_0.3", "kappa_0.6", "kappa_0.9"):
        rho = d["local_column_transfer"][kap]["rho_max"]
        assert 0.0 < rho < 1.0

    # Non-vacuous dispersion check: narrow sigma=3ms is vacuous (<1% attenuation at 6Hz),
    # whereas bimodal {1,29}ms (mean 30ms) achieves >20% attenuation at 6Hz.
    disp = d["dispersed_delay_attenuation"]
    assert disp["narrow_gaussian_sigma3ms_1way"]["attenuation_pct_at_6Hz"] < 1.0
    assert disp["bimodal_1_29ms_rt_mean30ms"]["attenuation_pct_at_6Hz"] > 20.0
    assert math.isfinite(disp["bimodal_1_29ms_rt_mean30ms"]["M_at_20Hz"])
