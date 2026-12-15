"""Unit and contract tests for LANSA P1-B dipole resolution, referencing, and graded ephaptic sweeps."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p1b_lfp_dipole_resolution_v1.json"
FIG_PATH = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p1b_lansa_dipole_resolution_and_sl_maps.png"


def test_lansa_p1b_receipt_and_invariants() -> None:
    assert SPEC_PATH.exists()
    assert OUT_JSON.exists(), "LANSA P1-B production JSON missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p1b_lfp_dipole_resolution_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()

    # Kirchhoff current conservation across both in vitro and in vivo I_h cable operators
    for op_name, err in d["kirchhoff_max_err"].items():
        assert err < 1e-12, f"Kirchhoff violation on {op_name}: {err}"

    # 2x2x4 circuit x rm x referencing grid + f_tuft_ext sensitivity
    part_a = d["part_a_2x2_circuit_x_rm_x_ref"]
    for cname in ("U2_LayerSpecific_Campagnola", "U4_LaminarSeparated_Macaque"):
        assert cname in part_a
        sp = part_a[cname]["spiking"]
        assert 0.5 < sp["mean_E_rate_hz"]["mean"] <= 50.0
        assert math.isfinite(sp["crossover_poisson"]["mean"])
        for rm_key in ("rm_invitro_20", "rm_invivo_Ih_5_10"):
            for rmode in ("unipolar", "guide_tube_m0.80", "pia_m0.50", "csd"):
                cell = part_a[cname]["lfp_2x2"][rm_key][rmode]
                for mk in ("r_ab", "r_gm40", "r_gm50", "ssim", "m500_r_ab", "m500_r_gm40"):
                    assert math.isfinite(cell[mk]["mean"])
        for ft_key in ("ft_0.20", "ft_0.50", "ft_0.80"):
            assert ft_key in part_a[cname]["lfp_ftuft_sweep"]

    # Graded ephaptic acute vs recalibrated separation + W_Int_1200ms_randPhi F1 decoding
    acute = d["part_b_ephaptic_acute"]
    recal = d["part_b_ephaptic_recalibrated"]
    for a_str in ("alpha_0.00", "alpha_0.25", "alpha_0.50", "alpha_0.75", "alpha_1.00"):
        assert a_str in acute and a_str in recal
        assert math.isfinite(acute[a_str]["summary"]["crossover_poisson"]["mean"])
        assert math.isfinite(recal[a_str]["summary"]["crossover_poisson"]["mean"])
        assert math.isfinite(acute[a_str]["w_int_1200ms_randPhi_f1"]["d_prime"])
    assert "surrogate_alpha_1.00" in acute
    assert "holm_p_vs_alpha0" in acute
    assert "holm_p_vs_alpha0" in recal
    for p in acute["holm_p_vs_alpha0"].values():
        assert 0.0 <= p <= 1.0
    for p in recal["holm_p_vs_alpha0"].values():
        assert 0.0 <= p <= 1.0


def test_lansa_p1b_figure_exists() -> None:
    assert FIG_PATH.exists(), f"Missing LANSA P1-B figure: {FIG_PATH}"
    assert FIG_PATH.stat().st_size > 10_000
