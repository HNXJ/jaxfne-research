"""Mechanical verification tests for P5 7-figure LANSA programme and manuscript parity."""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
PAPER_DIR = ROOT / "paper" / "jomission_lansa_v4_herrera"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_p5"


def test_p5_json_contracts_and_bounds() -> None:
    assert P5_JSON.exists(), f"Missing {P5_JSON}"
    d = json.loads(P5_JSON.read_text(encoding="utf-8"))
    assert float(d["kirchhoff_max_err"]) < 1e-12
    assert int(d["n_total"]) == 5000

    ma = d["module_a_rate_matched_baseline"]
    assert float(ma["irregularity"]["cv_isi"]["mean"]) >= 0.45
    assert float(ma["irregularity"]["sync_frac_5pct"]["mean"]) < 0.05
    # Verify rate-matching eliminated 28-32 Hz over-firing
    assert float(ma["rates_hz"]["S_PV"]["mean"]) < 25.0
    assert float(ma["rates_hz"]["D_PV"]["mean"]) < 25.0
    assert float(ma["rates_hz"]["S_VIP"]["mean"]) < 15.0
    assert float(ma["lfp_summary"]["pia_m0.70"]["row_max_min"]["mean"]) > 0.0

    # Angular probe 0..90 deg
    mb = d["module_b_angular_probe"]["angles"]
    assert len(mb) == 7
    assert float(mb["deg_0"]["scores"]["M_slope"]) > float(mb["deg_90"]["scores"]["M_slope"])

    # Both 2x2x2 sweeps have 8 corners with finite FTLE
    assert len(d["module_c_celltype_2x2x2"]) == 8
    assert len(d["module_d_drive_2x2x2"]) == 8
    for v in list(d["module_c_celltype_2x2x2"].values()) + list(d["module_d_drive_2x2x2"].values()):
        assert np.isfinite(float(v["lyapunov"]["lambda_ftle_per_s"]))

    # Toy model Campbell + MC
    me = d["module_e_spatial_toy_model"]
    assert float(me["analytical_campbell"]["rho_0"]["scores"]["ssim_100"]) > 0.35
    assert float(me["mc_convergence"]["T_60s"]["scores"]["ssim_100"]) > 0.35


def test_p5_seven_figures_and_tex_parity() -> None:
    figs = [
        "fig1_architecture_overview.png",
        "fig2_rate_matched_spiking_to_lfp.png",
        "fig3_angular_probe_and_2x2x2_celltypes.png",
        "fig4_lyapunov_dynamics_celltype_2x2x2.png",
        "fig5_poisson_drive_2x2x2_sweeps.png",
        "fig6_lyapunov_dynamics_drive_2x2x2.png",
        "fig7_spatial_point_process_toy_model.png",
    ]
    for fn in figs:
        p1 = PAPER_DIR / "figures" / fn
        p2 = VIZ_DIR / fn
        assert p1.exists() and p1.stat().st_size > 10_000, f"Missing/empty {p1}"
        assert p2.exists() and p2.stat().st_size > 10_000, f"Missing/empty {p2}"

    pdf = PAPER_DIR / "main.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000

    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    for tok in ("0.612", "0.730", "0.888", "0.772", "0.425", "0.403", "5.18"):
        assert tok in tex, f"Missing P5 receipt token {tok!r} in main.tex"
