"""Contract and receipt-parity tests for P3 reference-driven manuscripts (LANSA v4 & Fixation GLO v2)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANSA_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v4_herrera"
GLO_DIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx"


def test_p3_pdfs_and_figures_exist() -> None:
    lansa_pdf = LANSA_DIR / "main.pdf"
    glo_pdf = GLO_DIR / "main.pdf"
    assert lansa_pdf.exists() and lansa_pdf.stat().st_size > 100_000
    assert glo_pdf.exists() and glo_pdf.stat().st_size > 100_000

    lansa_figs = [
        "fig1_architecture_overview.png",
        "fig2_rate_matched_spiking_to_lfp.png",
        "fig3_angular_probe_and_2x2x2_celltypes.png",
        "fig4_lyapunov_dynamics_celltype_2x2x2.png",
        "fig5_poisson_drive_2x2x2_sweeps.png",
        "fig6_lyapunov_dynamics_drive_2x2x2.png",
        "fig7_spatial_point_process_toy_model.png",
    ]
    for fn in lansa_figs:
        p = LANSA_DIR / "figures" / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing {p}"

    glo_figs = [
        "fig1_wx_paradigm_and_3area_architecture.png",
        "fig2_wx_local_oddball_feedforward_and_ed7.png",
        "fig3_wx_global_oddball_feedback_and_ablations.png",
        "fig4_wx_inhibitory_cell_types.png",
        "fig5_wx_canonical_circuit_and_active_fixation.png",
    ]
    for fn in glo_figs:
        p = GLO_DIR / "figures" / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing {p}"


def test_p3_tex_locks_and_receipt_parity() -> None:
    lansa_tex = (LANSA_DIR / "main.tex").read_text(encoding="utf-8")
    glo_tex = (GLO_DIR / "main.tex").read_text(encoding="utf-8")

    # No undefined references or forbidden omission-data paths
    for tex in (lansa_tex, glo_tex):
        assert "Anonymous Author(s)" in tex
        assert "??" not in tex
        for forbidden in ("/mnt/f/nwb-omission", "/mnt/f/passiveGLO_new", "STIMULUS_OMITTED"):
            assert forbidden not in tex

    assert "2026" in glo_tex and "k_v = 0.0" in glo_tex

    # Fixation GLO v2 receipt parity (LANSA v4 P4 receipt parity is tested in test_p4_lansa_natural_motif.py)
    gp2 = json.loads((ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json").read_text(encoding="utf-8"))

    assert f"{gp2['dual_protocol_3area_hierarchy']['westerberg_xiong_500ms']['areas']['PFC']['E_GO']['mean']:.2f}" in glo_tex
    assert f"{gp2['stepwise_hierarchical_ablations']['M2_3area_plastic']['V1']['late_120_500ms_go_hz']['mean']:.2f}" in glo_tex
