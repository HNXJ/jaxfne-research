"""Mechanical verification tests for P4 natural emergent spectrolaminar motif & LANSA v4 upgrade."""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
P4_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p4_natural_emergent_motif_v1.json"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_p4"
PAPER_DIR = ROOT / "paper" / "jomission_lansa_v4_herrera"


def test_p4_json_contracts_and_offprobe_maps() -> None:
    assert P4_JSON.exists(), f"Missing {P4_JSON}"
    d = json.loads(P4_JSON.read_text(encoding="utf-8"))
    assert float(d["kirchhoff_max_err"]) < 1e-12
    assert int(d["n_total"]) == 5000
    assert d["seeds"] == [1001, 1002, 1003, 1004, 1005]

    for key in (
        "part1_natural_emergence_arms",
        "part2_herrera_stimuli",
        "part2_stimulus_invariance_r",
        "part3_herrera_silencing",
        "part4_herrera_m_to_d_swaps",
        "part5_ephaptic_and_decoding",
    ):
        assert key in d, f"Missing {key}"

    arms = d["part1_natural_emergence_arms"]
    for aname in (
        "N0_Macaque_Natural_UnifTau",
        "N1_Macaque_VIP_Ablated",
        "N2_Macaque_CampagnolaTau",
        "N3_ShuffledDensity_Null",
        "N4_T1_RhoBridge_N5000",
    ):
        assert aname in arms
        for map_key in ("rws_sl_map_mean", "lfp_gt_sl_map_mean", "lfp_pia_sl_map_mean"):
            arr = np.asarray(arms[aname][map_key], dtype=np.float64)
            assert arr.shape == (21, 150), f"{aname}.{map_key} shape={arr.shape}"
            # No zeroed interior contact row!
            assert float(np.min(np.max(arr, axis=1))) > 0.0, f"{aname}.{map_key} has zeroed contact row!"
        assert float(arms[aname]["lfp_summary"]["pia_m0.70"]["row_max_min"]["mean"]) > 0.0


def test_p4_figures_and_manuscript_receipt_parity() -> None:
    for fn in (
        "V0_macaque_natural_architecture.png",
        "V1_macaque_natural_block.png",
        "V3_emergence_controls_atlas.png",
    ):
        p = VIZ_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty {p}"

    for fn in (
        "fig1_herrera_baseline_and_emd.png",
        "fig2_herrera_stimulus_invariance.png",
        "fig3_herrera_interneuron_silencing.png",
        "fig4_herrera_pv_graded_suppression.png",
        "fig5_herrera_l4_to_l56_swaps.png",
        "fig6_herrera_ephaptic_and_decoding.png",
    ):
        p = PAPER_DIR / "figures" / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty {p}"

    pdf = PAPER_DIR / "main.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000

    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    for token in ("1.18", "0.755", "0.407", "0.227", "0.015", "0.402", "N2\\_Macaque\\_CampagnolaTau", "N3\\_ShuffledDensity\\_Null"):
        assert token in tex, f"Missing expected P4 receipt token {token!r} in main.tex"
