"""Regression and structural verification tests for P8 Scientific Closure."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_lansa_p8_scientific_closure import (
    _lsa_kernel_segment,
    _make_bandlimited_white_noise,
    paired_contrast,
    verify_lsa_farfield,
)

SPEC_PATH = ROOT / "docs/programme/SPEC_P8_NEARFIELD_SUSCEPTIBILITY_MODE_SCALING_2026-12-16.md"
JSON_PATH = ROOT / "results/lansa_divergence/lansa_p8_scientific_closure_v1.json"


@pytest.fixture(scope="module")
def p8_data() -> dict:
    assert JSON_PATH.exists(), f"Missing P8 artifact: {JSON_PATH}"
    return json.loads(JSON_PATH.read_text())


def test_lsa_kernel_unit_properties() -> None:
    ff = verify_lsa_farfield()
    assert ff["lsa_farfield_rel_err_1mm"] < 1e-3

    z_all = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
    z_seg = np.array([[0.0, 0.2], [0.0, -0.2]], dtype=np.float64)
    ds = np.array([0.02, 0.02], dtype=np.float64)
    rho = np.array([0.03, 0.03], dtype=np.float64)
    g = _lsa_kernel_segment(z_all, z_seg, ds, rho)
    assert g.shape == (2, 3, 2)
    assert np.all(np.isfinite(g)) and np.all(g > 0.0)
    # Symmetry: z_seg[0,1]=+0.2 at z_all=0.5 equals z_seg[1,1]=-0.2 at z_all=-0.5
    assert np.isclose(g[0, 2, 1], g[1, 0, 1], rtol=1e-12)


def test_bandlimited_white_noise_properties() -> None:
    rng = np.random.default_rng(42)
    u = _make_bandlimited_white_noise(rng, 9000, 80.0, 2.0, 150.0)
    assert u.shape == (9000,)
    assert abs(float(np.mean(u))) < 1e-4
    assert math.isclose(float(np.std(u)), 80.0, rel_tol=1e-4)
    freqs = np.fft.rfftfreq(9000, d=0.001)
    p = np.abs(np.fft.rfft(u.astype(np.float64))) ** 2
    out_band = p[(freqs > 155.0) | (freqs < 1.5)]
    in_band = p[(freqs >= 2.5) & (freqs <= 149.5)]
    assert float(np.max(out_band)) < 1e-6 * float(np.mean(in_band))


def test_paired_contrast_arithmetic() -> None:
    c = paired_contrast([1.0, 2.0, 3.0], [0.5, 1.0, 1.5])
    assert c["contrast_coding"] == "+1*A - 1*B"
    assert c["per_seed_deltas"] == [0.5, 1.0, 1.5]
    assert math.isclose(c["mean_delta"], 1.0, rel_tol=1e-12)
    expected_sem = float(np.std([0.5, 1.0, 1.5], ddof=1) / math.sqrt(3.0))
    assert math.isclose(c["sem_paired"], expected_sem, rel_tol=1e-12)
    assert math.isclose(c["t_crit"], 4.30265, rel_tol=1e-12)


def test_p8_spec_and_meta(p8_data: dict) -> None:
    assert SPEC_PATH.exists()
    spec_txt = SPEC_PATH.read_text()
    for tag in ("Amendment v1.1", "Amendment v1.2", "Amendment v1.3", "Amendment v1.4"):
        assert tag in spec_txt
    meta = p8_data["meta"]
    assert meta["smoke_mode"] is False
    assert meta["seeds"] == [1001, 1002, 1003]
    assert len(meta["freqs_hz"]) == 150
    assert len(meta["channels_mm"]) == 21


def test_p8_block1_nearfield_operators(p8_data: dict) -> None:
    b1 = p8_data["block1_nearfield_operators"]
    assert b1["farfield_check"]["lsa_farfield_rel_err_1mm"] < 1e-3
    assert b1["max_kirchhoff_err"] < 1e-12
    expected_ops = {
        "O1_LSA_excl0.030", "O1_LSA_excl0.020", "O1_LSA_excl0.050",
        "O2_DiskLSA_a0.025",
        "O3_Point_r0_0.02", "O3_Point_r0_0.05", "O3_Point_r0_0.10", "O3_Point_r0_0.20",
    }
    for arm in ("Baseline", "sigma_inf_raw"):
        assert set(b1["arms"][arm].keys()) == expected_ops
        for op_name, op_res in b1["arms"][arm].items():
            assert op_res["max_closure_rel_err"] < 1e-5, f"{arm}/{op_name} closure failed"
            for mk in ("r_ab", "r_gm40", "ssim_100", "l2_map_err"):
                assert math.isfinite(op_res["scores_exact"][mk]["mean"])


def test_p8_block2_susceptibility(p8_data: dict) -> None:
    b2 = p8_data["block2_broadband_susceptibility"]
    s020 = b2["sigma_0.20_raw"]
    sinf = b2["sigma_inf_raw"]
    assert s020["sigma_stim_pA"] == 80.0
    assert s020["duration_ms"] == 9000.0
    assert s020["min_snr_across_all"] > 2.0
    assert s020["pooled_min_snr"] > 2.0
    assert np.asarray(s020["chi_rate_mag_mean_3x3xF"]).shape == (3, 3, 150)
    assert s020["linearity_check_half_vs_full_S_seed0"]["half_amp_pA"] == 40.0
    assert s020["linearity_check_half_vs_full_S_seed0"]["full_amp_pA"] == 80.0

    assert sinf["sigma_stim_pA"] == 80.0
    assert sinf["duration_ms"] == 9000.0
    assert math.isfinite(sinf["min_snr_across_all"])
    assert math.isfinite(sinf["pooled_min_snr"])
    assert np.asarray(sinf["chi_rate_mag_mean_3x3xF"]).shape == (3, 3, 150)


def test_p8_block3_indegree_sweep(p8_data: dict) -> None:
    b3 = p8_data["block3_indegree_weight_sweep"]
    expected = ["mK1_base"] + [f"mK{m}_{law}" for m in (1, 3, 9) for law in ("w_const", "w_invK", "w_invSqrtK")]
    for k in expected:
        assert k in b3
        arm = b3[k]
        assert arm["modes_O1_LSA"]["max_mode_closure_rel_err"] < 1e-5
        assert arm["modes_O1_LSA"]["min_psd_ratio"] > -1e-10
        assert math.isfinite(arm["O1_LSA_excl0.030"]["ssim_100"]["mean"])
        assert math.isfinite(arm["O3_Point_r0_0.10"]["ssim_100"]["mean"])


def test_p8_block4_contrasts_and_maps(p8_data: dict) -> None:
    b4 = p8_data["block4_paired_contrasts"]
    expected_groups = {
        "operators_Baseline", "operators_sigma_inf_raw",
        "mK9_minus_mK1_O1_LSA", "mK9_minus_mK1_O3_Point_0.10",
        "ablations_minus_Baseline_O1_LSA", "ablations_minus_Baseline_O3_Point_0.10",
        "ephaptic_alpha20_minus_alpha0",
    }
    assert expected_groups.issubset(set(b4.keys()))
    for gname, gdict in b4.items():
        for cname, cdict in gdict.items():
            for mk, mval in cdict.items():
                if mval is None:
                    continue
                assert mval["contrast_coding"] == "+1*A - 1*B"
                deltas = mval["per_seed_deltas"]
                assert len(deltas) == 3, f"{gname}/{cname}/{mk} len != 3"
                assert math.isclose(mval["t_crit"], 4.30265, rel_tol=1e-6)
                assert math.isclose(mval["mean_delta"], float(np.mean(deltas)), rel_tol=1e-12, abs_tol=1e-12)
                exp_sem = float(np.std(deltas, ddof=1) / math.sqrt(3.0))
                assert math.isclose(mval["sem_paired"], exp_sem, rel_tol=1e-12, abs_tol=1e-12)

    maps = p8_data["retained_spectral_maps_21xF"]
    required_maps = [
        "Baseline__O1_LSA_excl0.030", "Baseline__O2_DiskLSA_a0.025", "Baseline__O3_Point_r0_0.10",
        "sigma_inf_raw__O1_LSA_excl0.030", "sigma_inf_raw__O2_DiskLSA_a0.025", "sigma_inf_raw__O3_Point_r0_0.10",
        "L0_passive_shot__O1_LSA_excl0.030", "L0_passive_shot__O3_Point_r0_0.10",
        "chi_pred_LFP__sigma_0.20_raw", "chi_pred_LFP__sigma_inf_raw",
        "mK9_w_const__O1_LSA_excl0.030", "mK9_w_const__O3_Point_r0_0.10",
        "mK9_w_invK__O1_LSA_excl0.030", "mK9_w_invK__O3_Point_r0_0.10",
        "mK9_w_invSqrtK__O1_LSA_excl0.030", "mK9_w_invSqrtK__O3_Point_r0_0.10",
    ]
    for mname in required_maps:
        arr = np.asarray(maps[mname], dtype=np.float64)
        assert arr.shape == (21, 150), f"{mname} wrong shape {arr.shape}"
        assert np.all(np.isfinite(arr)) and np.all(arr >= 0.0)


def test_p8_figure8_and_lansa_v4_tex_parity() -> None:
    paper_dir = ROOT / "paper/_archive/jomission_lansa_v4_herrera"
    fig8 = paper_dir / "figures/fig8_p8_nearfield_modes_and_ablations.png"
    pdf = paper_dir / "main.pdf"
    tex_path = paper_dir / "main.tex"
    assert fig8.exists() and fig8.stat().st_size > 10_000
    assert pdf.exists() and pdf.stat().st_size > 100_000
    tex = tex_path.read_text(encoding="utf-8")
    assert r"\mathbf{R}(\omega)" in tex or r"R(\omega)" in tex
    for tok in ("0.310", "0.246", "0.434", "3.899", "1.378", "10.92", "1.47", "0.728", "-0.179", "-0.081", "+0.074"):
        assert tok in tex, f"Missing P8 parity token {tok!r} in main.tex"
