"""Mechanical verification tests for P7 mechanistic dissection."""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P7_COVARIANCE_MODES_PASSIVE_REPLAY_DELAYS_SCALING_2026-12-16.md"
P7_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p7_mechanistic_dissection_v1.json"


def test_p7_spec_invariants_and_blocks() -> None:
    assert P7_JSON.exists(), f"Missing {P7_JSON}"
    d = json.loads(P7_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p7_mechanistic_dissection_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
    assert float(d["kirchhoff_max_err"]) < 1e-12
    assert int(d["n_total"]) == 5000
    assert int(d["n_e_exact"]) == 4490

    # Block 1: spatial & collective eigenmodes
    b1 = d["block1_spatial_and_modes"]
    assert set(b1.keys()) == {"sigma_0.10_raw", "sigma_0.20_raw", "sigma_inf_Kmatched", "sigma_inf_raw"}
    for obj in b1.values():
        assert int(obj["n_seeds"]) == 3
        assert float(obj["max_closure_rel_err"]) < 1e-5
        assert float(obj["modes"]["max_mode_closure_rel_err"]) < 1e-5
        assert float(obj["modes"]["min_psd_ratio"]) >= -1e-10

    # Block 2: 4-stage passive/replay/closed-loop ladder
    b2 = d["block2_passive_replay_ladder"]
    for sk in ("sigma_0.20_raw", "sigma_inf_raw"):
        assert set(b2[sk].keys()) == {"L0_passive_shot", "L1_indep_replay", "L2_within_replay", "L3_closed_loop"}

    # Block 3: matched delay isolation
    b3 = d["block3_delay_isolation"]
    assert set(b3.keys()) == {"Del_3d_orig", "Del_det_2ms", "Del_det_lam", "Del_shuffled_strat"}
    # Del_3d_orig records pre-quantization continuous delay_ms while Del_shuffled_strat records dsteps*0.2 ms (< 5e-3 ms diff)
    assert abs(float(b3["Del_shuffled_strat"]["delay_stats_ms"]["mean_ms"]) - float(b3["Del_3d_orig"]["delay_stats_ms"]["mean_ms"])) < 1e-3
    assert abs(float(b3["Del_shuffled_strat"]["delay_stats_ms"]["std_ms"]) - float(b3["Del_3d_orig"]["delay_stats_ms"]["std_ms"])) < 5e-3

    # Block 4: density vs radius scaling & r0 sensitivity
    b4 = d["block4_scaling_and_r0"]
    assert set(b4["scaling_by_sigma"].keys()) == set(b1.keys())
    assert set(b4["r0_sensitivity"].keys()) == {"r0_0.02", "r0_0.05", "r0_0.10", "r0_0.15", "r0_0.20"}
    for s_obj in b4["scaling_by_sigma"].values():
        assert 0.90 <= float(s_obj["beta_self_dens_gm"]["mean"]) <= 1.10
        assert np.isfinite(float(s_obj["beta_coh_rad_fall_gm"]["mean"]))
        assert np.isfinite(float(s_obj["beta_coh_rad_nofall_gm"]["mean"]))

    # Block 5: 2x2x2 factorial + peak-matched counterexample
    b5 = d["block5_morph_kin_pv_factorial"]
    assert len(b5["arms"]) == 9
    assert "MorphBio_KinFlatPeak_PVIntra" in b5["arms"]
    assert "ssim_100" in b5["effects"]

    # Block 6: ephaptic strength quantification
    b6 = d["block6_ephaptic_strength"]
    assert set(b6.keys()) == {"alpha_0.0", "alpha_1.0", "alpha_5.0", "alpha_20.0"}
    assert all(float(x) == 0.0 for x in b6["alpha_0.0"]["eph_stats"]["E_rms_mV_per_mm"]["mean"])
    assert all(float(x) > 0.0 for x in b6["alpha_1.0"]["eph_stats"]["E_rms_mV_per_mm"]["mean"])


def test_p7_lansa_v4_manuscript_parity() -> None:
    paper_dir = ROOT / "paper" / "_archive" / "jomission_lansa_v4_herrera"
    pdf = paper_dir / "main.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    for tok in ("0.978", "0.266", "0.248", "0.436", "0.898", "0.384", "0.732", "1.994", "0.490", "0.0729", "0.445"):
        assert tok in tex, f"Missing P7 receipt token {tok!r} in main.tex"
