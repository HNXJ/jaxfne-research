"""Verification tests for Fixation-GLO p2b scientific & manuscript closure."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "fixation_boat" / "fixation_glo_p2b_closure_v1.json"
VIZ_DIR = ROOT / "results" / "viz" / "fixation_glo_p2b"
MS_DIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx"
FIG6_PATH = MS_DIR / "figures" / "fig6_p2b_spiking_and_pLO.png"


def test_p2b_closure_locks_and_metrics() -> None:
    """Verify strict holds, finite p2b metrics, and physiological PFC_E rate."""
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    assert data["seed_2026_executed"] is False
    assert data["held_out_seed_2026_untouched"] is True
    assert data["oglo_omission_firewall_intact"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in data["dev_seeds_8"]

    # Control A: spiking-V4 readout
    ca = data["control_a_spiking_v4_readout"]
    assert ca["eff_ab_bypass"] == 0.0
    assert ca["pfc_e_within_2_80_hz"] is True
    pfc_rate = ca["pfc_e_physiological_hz"]
    assert math.isfinite(pfc_rate) and 2.0 <= pfc_rate <= 80.0
    for arm in ("u_ab_oracle_baseline", "p2b_spiking_readout"):
        for ar in ("V1", "V4", "PFC"):
            for key in ("E_LO", "E_GO", "extragranular_minus_granular_GO"):
                val = ca[arm]["areas"][ar][key]["mean"]
                assert math.isfinite(val)

    # Control B: 3-area p_LO scaling
    cb = data["control_b_3area_plo_scaling"]
    for pk in ("p_lo_1.000", "p_lo_0.800", "p_lo_0.125"):
        for ar in ("V1", "V4", "PFC"):
            val = cb[pk][f"{ar}_E_LO_hz"]["mean"]
            assert math.isfinite(val)
    assert cb["p_lo_0.125"]["V1_E_LO_hz"]["mean"] > cb["p_lo_1.000"]["V1_E_LO_hz"]["mean"]

    # Control C: dt = 0.5 ms exact_exp on 8 seeds
    cc = data["control_c_dt_0p5_exact_exp"]
    assert cc["integrator"] == "exact_exp"
    for dk in ("dt_2.0ms", "dt_0.5ms"):
        for ar in ("V1", "V4", "PFC"):
            assert math.isfinite(cc[dk]["areas"][ar]["E_GO"]["mean"])
            assert math.isfinite(cc[dk]["mean_rates_hz"][f"{ar}_E"])


def test_p2b_viz_and_fig6_artifacts_exist() -> None:
    """Verify V0-V3 and Figure 6 artifacts exist and main.tex embeds Figure 6."""
    expected_viz = [
        "V0_architecture.png",
        "V1_raster.png",
        "V2_p2b_spiking_vs_oracle.png",
        "V3_pLO_and_dt_atlas.png",
    ]
    for name in expected_viz:
        p = VIZ_DIR / name
        assert p.exists() and p.stat().st_size > 1_000, f"Missing or empty {p}"

    assert FIG6_PATH.exists() and FIG6_PATH.stat().st_size > 1_000
    tex = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    assert "fig6_p2b_spiking_and_pLO.png" in tex
