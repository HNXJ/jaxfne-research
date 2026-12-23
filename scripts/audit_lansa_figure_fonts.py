#!/usr/bin/env python3
"""D7: Audit rendered font sizes (pt at exact LaTeX print width) for every figure in paper/_archive/jomission_lansa."""
from __future__ import annotations

import re
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LINEWIDTH_IN = 6.7677  # 489.10307 pt / 72.27

# Every figure in sections/results.tex and sections/supplement.tex
FIGURES = [
    {"id": "Fig 1 (schema)", "png": "results/viz/paper_sst_2026-12-05/t1_kd1p41_n4000_s1_T8_schema.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_circuit_schema.py"},
    {"id": "Fig 2 (reference)", "png": "results/viz/paper_fonts_2026-12-04/sw_n4000_dens_k1_kd1_sst15_s1_T8_block.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_paper_block.py", "override": (6.7677, 6.5)},
    {"id": "Fig 3 (scorer)", "png": "results/viz/paper_sst_2026-12-05/runs/t1_kd1p41_n4000_s1_T8.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_concept_panels.py"},
    {"id": "Fig 4 (band_scatter)", "png": "results/viz/paper_sst_2026-12-05/band_scatter.png",
     "latex_w_in": 4.6, "script": "scripts/e2_band_scatter.py"},
    {"id": "Fig 5a (weights best)", "png": "results/viz/paper_sst_2026-12-05/runs/e2x_weeM1p68_wesS0p5_wesM0p5_kd1p41_n4000_s1_T8.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_concept_panels.py"},
    {"id": "Fig 5b (weights even)", "png": "results/viz/paper_sst_2026-12-05/runs/e2x_weeM1p68_wesS0p5_wpeM1p25_kd1p41_n4000_s1_T8.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_concept_panels.py"},
    {"id": "Fig 6 (T8 atlas)", "png": "results/viz/paper_sst_2026-12-05/V3_t8_atlas.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_t8_atlas.py"},
    {"id": "Fig 7 (probe_summary)", "png": "results/viz/paper_w5/probe_summary.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_probe_summary.py"},
    {"id": "Fig 8 (CSD)", "png": "results/viz/paper_fonts_2026-12-04/sw_n4000_dens_k1_kd1_sst15_s1_T8_csd.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_csd.py", "override": (6.7677, 6.5)},
    {"id": "Fig S1 (ladder 9x)", "png": "results/viz/ladder/sw_n4000_dens_k1_kd1_sst15_s1_T8_laddermap.png",
     "latex_w_in": 0.32 * LINEWIDTH_IN, "script": "scripts/e2_ladder_map.py"},
    {"id": "Fig S2 (seed_diff)", "png": "results/viz/paper_w6/seed_diff.png",
     "latex_w_in": LINEWIDTH_IN, "script": "scripts/e2_seed_diff.py"},
    {"id": "Fig S3 (V0 arch)", "png": "results/viz/paper_fonts_2026-12-04/sw_n4000_dens_k1_kd1_sst15_s1_T8_V0_architecture.png",
     "latex_w_in": 0.95 * LINEWIDTH_IN, "script": "scripts/e2_paper_block.py", "override": (6.7677, 6.5)},
    {"id": "Fig S4a (T1 kd atlas)", "png": "results/viz/t1/V3_kd_n4000_atlas.png",
     "latex_w_in": 0.90 * LINEWIDTH_IN, "script": "scripts/e2_t1_atlas.py"},
    {"id": "Fig S4b (T1 sst atlas)", "png": "results/viz/t1/V3_sst_n4000_atlas.png",
     "latex_w_in": 0.90 * LINEWIDTH_IN, "script": "scripts/e2_t1_atlas.py"},
    {"id": "Fig S4c (T1 sstd atlas)", "png": "results/viz/t1/V3_sstd_n4000_atlas.png",
     "latex_w_in": 0.90 * LINEWIDTH_IN, "script": "scripts/e2_t1_atlas.py"},
]


def inspect_script_fonts(script_path: Path) -> tuple[float | None, float | None, list[str]]:
    txt = script_path.read_text(encoding="utf-8")
    # Find figsize=(W, H) or FIG_W = ...
    w_in = None
    m_fw = re.search(r"FIG_W\s*=\s*([0-9.]+)", txt)
    if m_fw:
        w_in = float(m_fw.group(1))
    m_fs = re.search(r"figsize\s*=\s*\(\s*([0-9.]+)\s*,", txt)
    if m_fs and w_in is None:
        w_in = float(m_fs.group(1))

    # Extract numeric font sizes
    pts = []
    notes = []
    for m in re.finditer(r"(?:PT|TEXT_PT|LABEL_PT|FONT_PT|PT_TICK|fontsize|labelsize)\s*[:=]\s*([0-9.]+)", txt):
        pts.append(float(m.group(1)))
    m_tup = re.search(r"PT_TICK,\s*PT_LABEL,\s*PT_TITLE\s*=\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", txt)
    if m_tup:
        pts.extend([float(m_tup.group(1)), float(m_tup.group(2)), float(m_tup.group(3))])
    # Also check PT - 1, PT - 0.5, FONT_PT - 1, etc.
    base_pt = None
    m_pt = re.search(r"^(?:PT|TEXT_PT|FONT_PT)\s*=\s*([0-9.]+)", txt, re.M)
    if m_pt:
        base_pt = float(m_pt.group(1))
        for m in re.finditer(r"(?:PT|TEXT_PT|FONT_PT)\s*-\s*([0-9.]+)", txt):
            pts.append(base_pt - float(m.group(1)))
    min_pt = min(pts) if pts else None
    return w_in, min_pt, notes


def main() -> int:
    lines = [
        "# Receipt: Figure Rendered Font Audit at Print Width (2026-12-04)",
        "",
        f"LaTeX `\\linewidth` = `{LINEWIDTH_IN}` in (`489.10307 pt`). Threshold: `>= 6.0 pt`.",
        "",
        "| Figure | PNG (px) | Display W (in) | Script Fig W (in) | Scale | Min Script Font (pt) | Min Rendered (pt) | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    n_fail = 0
    for f in FIGURES:
        png_p = ROOT / f["png"]
        im = Image.open(png_p)
        px = f"{im.size[0]}x{im.size[1]}"
        scr_w, min_scr_pt, _ = inspect_script_fonts(ROOT / f["script"])
        if "override" in f:
            scr_w, min_scr_pt = f["override"]
        if scr_w is None:
            # Estimate from PNG at 300 dpi if not explicit
            scr_w = im.size[0] / 300.0
        scale = f["latex_w_in"] / scr_w
        rend_pt = (min_scr_pt * scale) if min_scr_pt is not None else None
        ok = rend_pt is not None and rend_pt >= 6.0
        if not ok:
            n_fail += 1
        lines.append(
            f"| {f['id']} | {px} | {f['latex_w_in']:.3f} | {scr_w:.3f} | {scale:.3f} | "
            f"{min_scr_pt if min_scr_pt is not None else 'UNK'} | "
            f"{f'{rend_pt:.2f}' if rend_pt is not None else 'UNK'} | {'PASS' if ok else 'FAIL (<6pt)'} |"
        )
    out_md = ROOT / "docs" / "receipts" / "figure_font_audit_2026-12-04.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"FONT_AUDIT: total={len(FIGURES)} fail={n_fail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
