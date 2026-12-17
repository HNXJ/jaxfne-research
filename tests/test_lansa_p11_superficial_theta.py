"""Schema and conservation tests for LANSA-P11 endogenous superficial theta emergence."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P11_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p11_superficial_theta_v1.json"
P11_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p11_superficial_theta.png"

EXPECTED_ARMS = (
    "T0_Baseline_R0.8_N5k",
    "T1a_ConstDens_R1.13_N10k",
    "T1b_ConstDens_R1.60_N20k",
    "T2a_UniformHoriz_R3.2_N5k",
    "T2b_SupHoriz_R3.2_N5k",
    "T2c_SupHoriz_R6.4_N5k",
    "T3a_SlowNMDA_Uniform_R0.8",
    "T3b_SlowNMDA_SupEnriched_R0.8",
    "T3c_Adapt150ms_Sup_R0.8",
    "T4_Joint_SupHoriz_R3.2_SlowNMDA",
    "T5_ConstDens_SupHoriz_R1.60_N20k",
)


def test_lansa_p11_superficial_theta_receipt() -> None:
    assert P11_JSON.exists(), f"Missing P11 receipt: {P11_JSON}"
    assert P11_FIG.exists() and P11_FIG.stat().st_size > 20_000
    d = json.loads(P11_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p11.superficial_theta.v1"
    assert d["smoke_mode"] is False
    assert d["seeds"] == [1001, 1002, 1003]
    assert d["jaxfne_version"] == "0.5.8"
    assert d["jax_backend"] == "gpu"
    assert d["operator"] == "O1_LSA_excl0.030"
    assert d["external_theta_drive"] is False
    assert float(d["kirchhoff_err"]) < 1e-12

    arms = d["arms"]
    comp_keys = ("AMPA_NMDA_local", "AMPA_S2D", "PV", "SST_VIP", "cross_component")
    for arm_name in EXPECTED_ARMS:
        assert arm_name in arms, f"Missing arm {arm_name}"
        row = arms[arm_name]
        for k in ("r_th", "r_ab", "r_gm40", "ssim_100", "delta_th_minus_ab_log10", "th_sup_deep_ratio", "sup_theta_peak_db"):
            assert math.isfinite(float(row[k]["mean"]))
        assert 0.0 <= float(row["ssim_100"]["mean"]) <= 1.0
        comp_sum = sum(float(row["sup_theta_components"][ck]["mean"]) for ck in comp_keys)
        raw_th = float(row["sup_theta_raw"]["mean"])
        assert abs(comp_sum - raw_th) / max(raw_th, 1e-12) < 1e-6

        radial_sum = (
            float(row["sup_theta_frac_core"]["mean"])
            + float(row["sup_theta_frac_annulus"]["mean"])
            + float(row["sup_theta_frac_core_annulus_cross"]["mean"])
        )
        assert abs(radial_sum - 1.0) < 1e-6

        f_cross = float(row["sup_f_cross_theta"]["mean"])
        circ_f_cross = float(row["circ_sup_f_cross_theta"]["mean"])
        assert f_cross > circ_f_cross
        assert abs(circ_f_cross) < 0.30
        if float(row["r_sheet_mm"]) <= 1.61:
            assert f_cross > 0.75
        else:
            assert f_cross > 0.20

    assert len(arms["T2c_SupHoriz_R6.4_N5k"]["spatial_coherence"]["S_E"]) >= 2

    for cname in ("T2b_vs_T2a_SupVsUniformHoriz", "T3b_vs_T3a_SupVsUniformNMDA", "T5_vs_T1b_SupHorizNMDAVsLocalN20k"):
        assert cname in d["paired_contrasts"]
        assert len(d["paired_contrasts"][cname]["delta_th_minus_ab_log10"]["ci95"]) == 2
