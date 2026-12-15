"""Unit and contract tests for LANSA P2 full Herrera Fig. 1-5 experimental battery."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p2_herrera_full_battery_v1.json"
FIG_12 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p2_lansa_herrera_fig1_fig2_stim_invariance.png"
FIG_345 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p2_lansa_herrera_fig3_fig4_fig5_perturbations.png"


def test_lansa_p2_receipt_and_23_conditions() -> None:
    assert SPEC_PATH.exists()
    assert OUT_JSON.exists(), "LANSA P2 production JSON missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p2_herrera_full_battery_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
    assert d["kirchhoff_max_err_in_vivo_Ih"] < 1e-12
    assert d["n_seeds"] == 5

    b1 = d["battery1_fig1_fig2_stimuli"]
    assert set(b1.keys()) == {"grating_0deg", "grating_45deg", "natural_scene_static", "natural_movie_dynamic"}
    for nm, cond in b1.items():
        assert 0.5 < cond["mean_E_rate_hz"]["mean"] <= 50.0, f"Baseline rate out of bounds on {nm}"
        assert "lfp_summary" in cond and "raster_1s_seed0" in cond
        assert len(cond["raster_1s_seed0"]["t_ms"]) > 0

    b2 = d["battery2_fig3_interneuron_silencing"]
    assert set(b2.keys()) == {"silence_all_PV", "silence_all_SST", "silence_all_VIP", "silence_S_PV", "silence_M_PV", "silence_D_PV"}
    for nm, cond in b2.items():
        assert math.isfinite(cond["mean_E_rate_hz"]["mean"]) and cond["mean_E_rate_hz"]["mean"] < 200.0
    assert b2["silence_all_PV"]["rates_hz"]["M_PV"]["mean"] <= 0.01
    assert b2["silence_all_SST"]["rates_hz"]["M_SST"]["mean"] <= 0.01
    assert b2["silence_all_VIP"]["rates_hz"]["M_VIP"]["mean"] <= 0.01

    b3 = d["battery3_fig4_layer_and_fractional_pv"]
    assert len(b3) == 10
    assert b3["isolate_M_only"]["rates_hz"]["S_E"]["mean"] <= 0.01
    assert b3["isolate_M_only"]["rates_hz"]["D_E"]["mean"] <= 0.01
    assert b3["M_PV_silence_100pct"]["rates_hz"]["M_PV"]["mean"] <= 0.01

    b4 = d["battery4_fig5_isolated_m_to_d_swaps"]
    assert set(b4.keys()) == {"swap_M_with_D_tau_PV", "swap_M_with_D_rec_weight", "swap_M_with_D_both"}
    for cond in b4.values():
        assert math.isfinite(cond["gm_pow"]["M"]["mean"])
        assert math.isfinite(cond["ab_pow"]["M"]["mean"])


def test_lansa_p2_figures_exist() -> None:
    for p in (FIG_12, FIG_345):
        assert p.exists(), f"Missing LANSA P2 figure: {p}"
        assert p.stat().st_size > 10_000
