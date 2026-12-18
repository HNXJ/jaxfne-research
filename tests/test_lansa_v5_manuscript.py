"""Parity and structural verification tests for LANSA v5 manuscript."""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
V5_DIR = ROOT / "paper/_archive/jomission_lansa_v5"
V4_DIR = ROOT / "paper/_archive/jomission_lansa_v4_herrera"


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
        "fig9_v5_campbell_anatomy_robustness.png",
    ]
    for fn in figs:
        p = V5_DIR / "figures" / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty {p}"

    tex = tex_path.read_text(encoding="utf-8")
    assert "Emergence of Cortical Spectrolaminar Organization from Cortical Architecture and Collective Dynamics" in tex
    assert r"\nu_i \left|K_i(z,\omega)\right|^2" in tex
    assert r"\lambda_m(\omega)\left|\mathbf{k}^\dagger(\mathbf{r},\omega)\,\mathbf{u}_m(\omega)\right|^2" in tex
    assert r"\mathbf{R}(\omega) = [i\omega\mathbb{I} - \mathbf{A}(\omega)]^{-1}" in tex

    for m_idx in range(1, 13):
        assert f"\\paragraph{{{m_idx}." in tex, f"Missing Methods item {m_idx}"

    for tok in ("0.425", "0.384", "0.310", "0.246", "0.434", "3.899", "1.378", "10.92", "1.47", "0.728", "-0.179", "-0.081", "+0.074"):
        assert tok in tex, f"Missing receipt token {tok!r} in v5 main.tex"

    bib = bib_path.read_text(encoding="utf-8")
    assert "HoltKoch1999" in bib
    assert "OKusky1982" in bib

    bib_keys = set(re.findall(r"^@[a-zA-Z]+\{([^,]+),", bib, flags=re.MULTILINE))
    cited_keys = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    assert bib_keys == cited_keys, f"BibTeX/citation mismatch: extra_bib={bib_keys - cited_keys}, missing_bib={cited_keys - bib_keys}"

    for key in (
        "Ness2025",
        "Meneghetti2025",
        "Herreras2016",
        "Rall1959",
        "Thomson1982",
        "Buffalo2011",
        "Haegens2015",
        "Mejias2016",
        "Brunel2000",
        "Ito2026",
        "Hagen2018",
    ):
        assert key in bib_keys and key in cited_keys, f"Missing komposer-synced citation {key!r}"

    assert "Causal spatiotemporal kernels linking spiking network activity" not in bib
    assert "Data-driven modeling of mouse primary visual cortex with homeostatic" not in bib
    assert (V4_DIR / "main.pdf").exists()
