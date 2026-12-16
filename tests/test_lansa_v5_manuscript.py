"""Parity and structural verification tests for LANSA v5 manuscript."""

from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
V5_DIR = ROOT / "paper/jomission_lansa_v5"
V4_DIR = ROOT / "paper/jomission_lansa_v4_herrera"


def test_lansa_v5_assets_and_parity() -> None:
    pdf = V5_DIR / "main.pdf"
    tex_path = V5_DIR / "main.tex"
    bib_path = V5_DIR / "refs.bib"
    assert pdf.exists() and pdf.stat().st_size > 100_000
    assert tex_path.exists()
    assert bib_path.exists()

    figs = [
        "fig1_architecture_overview.png",
        "fig2_rate_matched_spiking_to_lfp.png",
        "fig3_angular_probe_and_2x2x2_celltypes.png",
        "fig4_lyapunov_dynamics_celltype_2x2x2.png",
        "fig5_poisson_drive_2x2x2_sweeps.png",
        "fig6_lyapunov_dynamics_drive_2x2x2.png",
        "fig7_spatial_point_process_toy_model.png",
        "fig8_v5_p8_synthesis.png",
    ]
    for fn in figs:
        p = V5_DIR / "figures" / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty {p}"

    tex = tex_path.read_text(encoding="utf-8")
    assert "Emergence of Cortical Spectrolaminar Organization from Cortical Architecture and Collective Dynamics" in tex
    assert r"\nu_i \left|K_i(z,\omega)\right|^2" in tex
    assert r"\lambda_m(\omega)\left|\mathbf{k}^\dagger(\mathbf{r},\omega)\,\mathbf{u}_m(\omega)\right|^2" in tex
    assert r"\mathbf{R}(\omega) = [i\omega\mathbf{I} - \mathbf{A}(\omega)]^{-1}" in tex

    for m_idx in range(1, 13):
        assert f"\\paragraph{{{m_idx}." in tex, f"Missing Methods item {m_idx}"

    for tok in ("0.425", "0.384", "0.310", "0.246", "0.434", "3.899", "1.378", "10.92", "1.47", "0.728", "-0.179", "-0.081", "+0.074"):
        assert tok in tex, f"Missing receipt token {tok!r} in v5 main.tex"

    bib = bib_path.read_text(encoding="utf-8")
    assert "HoltKoch1999" in bib
    assert "OKusky1982" in bib
    assert (V4_DIR / "main.pdf").exists()
