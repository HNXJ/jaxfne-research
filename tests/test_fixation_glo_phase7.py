"""Read-only Phase 7 verification tests for G-FIXATION-GLO Fable P0 controls and manuscript."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P7_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase7_fable_p0_v1.json"
PAPER_DIR = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1"


def test_fixation_phase7_firewall_and_seed_2026_lock() -> None:
    assert P7_JSON.exists(), f"Missing {P7_JSON}"
    d = json.loads(P7_JSON.read_text(encoding="utf-8"))
    assert d["seed_2026_locked"] is True
    assert d["omissions_excluded"] is True
    assert d["k_v_neural_arms"] == 0.0


def test_fixation_phase7_confounds_and_symmetrization() -> None:
    d = json.loads(P7_JSON.read_text(encoding="utf-8"))
    p4_22 = d["part1_causal_pulse4_dose_response"]["dose_response"]["p4_22"]["arms"]
    assert p4_22["U3c_Constant_Carrier_SameReadout"]["valid_rate"]["mean"] > (
        p4_22["U2_Plastic_RNN_PostDecoder"]["valid_rate"]["mean"]
    )

    df = d["part2_measured_describing_function"]
    assert abs(df["C4_Symmetrized_Spiking_ON_OFF"]["f_2.0Hz"]["A_1.0"]["dc_bias"]) < 1e-3
    assert df["C4_Symmetrized_Spiking_ON_OFF"]["f_2.0Hz"]["A_1.0"]["gain_mag"] > (
        df["C4_Frozen_Spiking_ON_OFF"]["f_2.0Hz"]["A_1.0"]["gain_mag"]
    )

    cons = d["part3_ladder_and_consolidation_8x200"]["consolidation_8x200"]["beta0.10_m2.0_d0ms"]
    assert cons["A4_PerformanceGated_Consolidation"]["valid_rate"]["mean"] > (
        cons["A1_Unconstrained_Online"]["valid_rate"]["mean"] + 0.15
    )

    p4a = d["part4_deconfounded_rnn_8x8"]
    assert p4a["M2"]["matched_history_hz"]["exact_sign_flip_p_two_sided"] > 0.05

    p4b = d["part4_unified_plastic_960r_session"]
    assert p4b["Block_A"]["rewards"] == 480
    assert p4b["Block_B"]["rewards"] == 480


def test_fixation_manuscript_zero_qmark_and_no_codenames() -> None:
    pdf = PAPER_DIR / "main.pdf"
    tex = PAPER_DIR / "main.tex"
    assert pdf.exists() and tex.exists()
    out = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
    assert "[?]" not in out
    abstract = tex.read_text(encoding="utf-8").split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert not re.search(r"\b(H[0-3]|P[0-5]|F[01]{2}|T[12]|A[0-4]|M[1-3]|D[01])\b", abstract)
