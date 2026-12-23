"""Read-only Phase 7 verification tests for G-LANSA Fable P0 controls and manuscript."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P7_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase7_fable_p0_v1.json"
PAPER_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera"


def test_lansa_phase7_surrogates_and_conductance() -> None:
    assert P7_JSON.exists(), f"Missing {P7_JSON}"
    d = json.loads(P7_JSON.read_text(encoding="utf-8"))
    arms = d["part1_surrogates_8seed"]["arms"]

    h3_g = arms["H3_Grating_C0p8"]["summary"]
    assert abs(h3_g["raw_D_over_S_ab"]["mean"] - 1.133) < 0.02
    assert abs(h3_g["rate_norm_D_over_S_ab"]["mean"] - 0.773) < 0.02
    assert h3_g["excess_gm_vs_poisson_M"]["mean"] > 1.20

    a10 = arms["A10_ConductanceOnly_tau2_w2p903"]["summary"]
    assert a10["excess_ab_vs_poisson_S"]["mean"] > 2.0
    assert a10["excess_ab_vs_poisson_D"]["mean"] > 2.0
    assert a10["band_specificity_crossover_poisson"]["mean"] > 1.3

    paired = d["part1_surrogates_8seed"]["contrasts_8seed"]["H3_Grating_minus_H0_CalRatesOnly_rate_norm_DS"]
    assert paired["exact_sign_flip_p_two_sided"] > 0.05


def test_lansa_phase7_ephaptic_heldout_null_and_vr() -> None:
    d = json.loads(P7_JSON.read_text(encoding="utf-8"))
    p2 = d["part2_ephaptic_utility_n50"]
    for key in (
        "acute_alpha_0.0",
        "acute_alpha_1.0",
        "acute_alpha_phys",
        "active_surrogate_alpha_1.0",
        "active_surrogate_alpha_phys",
        "weak_synaptic_alt_alpha_0.0",
    ):
        assert abs(p2[key]["d_prime"]) < 1.5

    p3 = d["part3_scaling_and_unified_vr"]
    assert p3["fixed_in_degree_scaling_5seed"]["N_1350"]["excess_gm_M"]["mean"] > (
        p3["fixed_in_degree_scaling_5seed"]["N_2700"]["excess_gm_M"]["mean"]
    )
    vr = p3["unified_van_rossum_3seed"]
    assert vr["endogenous_alpha1"]["vr_unified"]["mean"] > vr["kick_1e4pA"]["vr_unified"]["mean"]


def test_lansa_manuscript_zero_qmark_and_no_codenames() -> None:
    pdf = PAPER_DIR / "main.pdf"
    tex = PAPER_DIR / "main.tex"
    assert pdf.exists() and tex.exists()
    out = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
    assert "[?]" not in out
    abstract = tex.read_text(encoding="utf-8").split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert not re.search(r"\b(H[0-3]|P[0-5]|F[01]{2}|T[12]|A[0-4]|M[1-3]|D[01])\b", abstract)
