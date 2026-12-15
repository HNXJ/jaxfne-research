"""Contract and receipt-parity tests for P3 reference-driven manuscripts (LANSA v4 & Fixation GLO v2)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANSA_DIR = ROOT / "paper" / "jomission_lansa_v4_herrera"
GLO_DIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx"


def test_p3_pdfs_and_figures_exist() -> None:
    lansa_pdf = LANSA_DIR / "main.pdf"
    glo_pdf = GLO_DIR / "main.pdf"
    assert lansa_pdf.exists() and lansa_pdf.stat().st_size > 100_000
    assert glo_pdf.exists() and glo_pdf.stat().st_size > 100_000

    lansa_figs = [
        "fig1_herrera_baseline_and_emd.png",
        "fig2_herrera_stimulus_invariance.png",
        "fig3_herrera_interneuron_silencing.png",
        "fig4_herrera_layer_silencing_and_isolation.png",
        "fig5_herrera_l4_parameter_swaps.png",
        "fig6_lansa_dipole_referencing_and_ephaptic.png",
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

    # Exact receipt parity spot-checks against sealed P1-B & P2 JSONs (Tables 1, 2, 3)
    lp1b = json.loads((ROOT / "results" / "lansa_divergence" / "lansa_p1b_lfp_dipole_resolution_v1.json").read_text(encoding="utf-8"))
    lp2 = json.loads((ROOT / "results" / "lansa_divergence" / "lansa_p2_herrera_full_battery_v1.json").read_text(encoding="utf-8"))
    gp2 = json.loads((ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json").read_text(encoding="utf-8"))

    # LANSA Table 1
    for st in ("grating_0deg", "grating_45deg", "natural_scene_static", "natural_movie_dynamic"):
        c = lp2["battery1_fig1_fig2_stimuli"][st]
        lf = c["lfp_summary"]["ft_0.80"]["pia_m0.50"]
        assert f"{lf['r_ab']['mean']:+.3f}" in lansa_tex
        assert f"{lf['r_gm40']['mean']:+.3f}" in lansa_tex

    # LANSA Table 2
    g0 = lp2["battery1_fig1_fig2_stimuli"]["grating_0deg"]
    b2 = lp2["battery2_fig3_interneuron_silencing"]
    b4 = lp2["battery4_fig5_isolated_m_to_d_swaps"]
    assert f"{g0['ab_pow']['M']['mean']:.4f}" in lansa_tex
    assert f"{b2['silence_all_PV']['ab_pow']['M']['mean']:.4f}" in lansa_tex
    assert f"{b4['swap_M_with_D_tau_PV']['gm_pow']['M']['mean']:.4f}" in lansa_tex
    assert f"{b4['swap_M_with_D_both']['ab_pow']['M']['mean']:.4f}" in lansa_tex

    # LANSA Table 3 (SSIM on ft_0.20 & ft_0.80)
    u4_sw = lp1b["part_a_2x2_circuit_x_rm_x_ref"]["U4_LaminarSeparated_Macaque"]["lfp_ftuft_sweep"]
    assert f"{u4_sw['ft_0.20']['rm_invitro_20']['unipolar']['ssim']['mean']:+.3f}" in lansa_tex
    assert f"{u4_sw['ft_0.20']['rm_invivo_Ih_5_10']['pia_m0.50']['ssim']['mean']:+.3f}" in lansa_tex
    assert f"{u4_sw['ft_0.80']['rm_invivo_Ih_5_10']['pia_m0.50']['ssim']['mean']:.3f}" in lansa_tex

    assert f"{gp2['dual_protocol_3area_hierarchy']['westerberg_xiong_500ms']['areas']['PFC']['E_GO']['mean']:.2f}" in glo_tex
    assert f"{gp2['stepwise_hierarchical_ablations']['M2_3area_plastic']['V1']['late_120_500ms_go_hz']['mean']:.2f}" in glo_tex
