"""PVE-KIN-1b Stage 1 visualizations: V1 (0-1000 ms), V2 (2000-3000 ms), V3 (atlas HTML + summary figure).

Usage:
  python scripts/pve_kin_1b_viz.py --stage v1
  python scripts/pve_kin_1b_viz.py --stage all
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "pve_kin_1b_stage1"
VIZ_DIR = ROOT / "results" / "viz" / "pve_kin_1b"
SUMMARY_PATH = ROOT / "results" / "pve_kin_1b" / "stage1_summary.json"

POPS = ("E", "PV", "SOM")
RASTER_SAMPLE = {"E": 200, "PV": 50, "SOM": 50}
TYPE_COLOR = {"E": "#8e24aa", "PV": "#1565c0", "SOM": "#ff9800"}
ARM_COLORS = {
    "Ref_isoM": "#222222",
    "A1_tau4p5_rm": "#1b9e77",
    "A2_tau3p0_rm": "#d95f02",
    "C1_delay1p0_rm": "#7570b3",
    "A1_tau4p5_Q40": "#e7298a",
    "W1_tau8_matchA1": "#66a61e",
}
ARM_ORDER = ("Ref_isoM", "A1_tau4p5_rm", "A2_tau3p0_rm", "C1_delay1p0_rm", "A1_tau4p5_Q40", "W1_tau8_matchA1")


def _load_run(tag: str) -> tuple[dict, dict[str, np.ndarray]]:
    rec = json.loads((OUT_ROOT / f"{tag}.json").read_text(encoding="utf-8"))
    with np.load(OUT_ROOT / f"{tag}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return rec, arrays


def _draw_raster(ax, rec: dict, arrays: dict[str, np.ndarray], t0_ms: float, t1_ms: float) -> None:
    dt = float(rec["dt_ms"])
    y, ticks, labels = 0, [], []
    for p in POPS:
        n_row = min(RASTER_SAMPLE[p], int(rec["sizes"]["M"][p]))
        tt = arrays[f"M_{p}_t"] * dt
        cell = arrays[f"M_{p}_c"]
        sel = (tt >= t0_ms) & (tt < t1_ms)
        ax.scatter(tt[sel], y + cell[sel], s=0.8, marker="|", linewidths=0.35, color=TYPE_COLOR[p])
        ticks.append(y + n_row / 2.0)
        labels.append(f"M_{p} ({n_row})")
        y += n_row + 8
    ax.set_xlim(t0_ms, t1_ms)
    ax.set_ylim(y - 8, -1)
    ax.set_yticks(ticks, labels, fontsize=7)


def make_v1() -> Path:
    arms = ("Ref_isoM", "A1_tau4p5_rm", "A1_tau4p5_Q40")
    fig, axes = plt.subplots(1, len(arms), figsize=(11.5, 4.0), sharex=True, sharey=True, constrained_layout=True)
    for ax, arm in zip(axes, arms):
        rec, arr = _load_run(f"pve_kin1b_s1_{arm}_s11")
        _draw_raster(ax, rec, arr, 0.0, 1000.0)
        ax.set_title(f"{arm} (s11, 0-1000 ms)", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("time (ms)", fontsize=8)
    for p in POPS:
        axes[0].scatter([], [], marker="|", color=TYPE_COLOR[p], label=p)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("PVE-KIN-1b V1 Initial 1000 ms Raster (seed 11, sampled E=200, PV=50, SOM=50)", fontsize=10, fontweight="bold")
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    out = VIZ_DIR / "raster_initial_1000ms.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_v2() -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, arm in zip(axes.flat, ARM_ORDER):
        rec, arr = _load_run(f"pve_kin1b_s1_{arm}_s11")
        _draw_raster(ax, rec, arr, 2000.0, 3000.0)
        ax.set_title(f"{arm} (s11, 2000-3000 ms)", fontsize=8.5, fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("time (ms)", fontsize=8)
    for p in POPS:
        axes[0, 0].scatter([], [], marker="|", color=TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("PVE-KIN-1b V2 Post-Discard 1000 ms Raster Across All 6 Arms (seed 11, 2000-3000 ms)", fontsize=10, fontweight="bold")
    out = VIZ_DIR / "raster_final.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_v3() -> tuple[Path, Path]:
    doc = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    atlas_dir = VIZ_DIR / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    f = np.asarray(doc["freqs_hz"], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)

    # Panel A: Seed-mean rate-normalized excess spectrum (log10((P - P_pois)/r^2) * 10)
    ax = axes[0]
    for arm in ARM_ORDER:
        mean_db = np.asarray(doc["arms"][arm]["mean_mod_spectrum_db"], dtype=float)
        ax.plot(f, mean_db, label=arm, color=ARM_COLORS[arm], lw=1.4)
    ax.axvspan(50.0, 80.0, color="#eeeeee", alpha=0.8, zorder=0, label="50-80 Hz gate")
    ax.set_xlim(4.0, 150.0)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("10 log10(max(P - P_pois, 1e-12) / r^2) [dB]")
    ax.set_title("A. Seed-Mean M_E Modulation Spectrum (n=10)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")

    # Panel B: Paired delta M_mod(50-80 Hz) for the 4 primary contrasts
    ax = axes[1]
    contrasts = doc["contrasts"]
    labels = [c["label"] for c in contrasts]
    means = [c["mean_diff_db"] for c in contrasts]
    ci_lo = [c["mean_diff_db"] - c["boot_ci95_db"][0] for c in contrasts]
    ci_hi = [c["boot_ci95_db"][1] - c["mean_diff_db"] for c in contrasts]
    x_pos = np.arange(len(contrasts))
    ax.axhline(0.0, color="#555555", lw=0.9, ls="--")
    ax.axhline(1.0, color="#c62828", lw=1.0, ls=":", label="+1.0 dB gate threshold")
    ax.errorbar(x_pos, means, yerr=[ci_lo, ci_hi], fmt="o", color="#1565c0", capsize=4, lw=1.5, ms=6)
    for i, c in enumerate(contrasts):
        for yv in c["per_seed_diff_db"]:
            ax.scatter(i + 0.14, yv, s=14, color="#555555", alpha=0.55)
        ax.text(i, max(c["per_seed_diff_db"]) + 0.25, f"p_H={c['p_holm']:.4f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xlim(-0.55, len(contrasts) - 0.35)
    ax.set_ylim(-0.5, max(max(c["per_seed_diff_db"]) for c in contrasts) + 1.4)
    ax.set_xticks(x_pos, labels, rotation=18, ha="right", fontsize=7.2)
    ax.set_ylabel("Delta M_mod(50-80 Hz) [dB]")
    ax.set_title("B. Primary Contrasts (m=4 Holm, 95% Boot CI)")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")

    # Panel C: Per-seed M_E firing rates across all 6 arms
    ax = axes[2]
    for i, arm in enumerate(ARM_ORDER):
        rates = [r["M_E_rate_hz"] for r in doc["arms"][arm]["runs"]]
        ax.scatter(np.full(len(rates), i), rates, s=18, color=ARM_COLORS[arm], alpha=0.75)
        ax.hlines(np.mean(rates), i - 0.25, i + 0.25, color="#111111", lw=1.8)
    ax.set_xticks(np.arange(len(ARM_ORDER)), ARM_ORDER, rotation=22, ha="right", fontsize=7.2)
    ax.set_ylabel("M_E firing rate (Hz)")
    ax.set_title("C. Stage 1 M_E Rate Calibration (s11..s20)")

    fig.suptitle(
        f"PVE-KIN-1b Stage 1 Gate: {doc['gate1']['verdict']} (best={doc['gate1']['best_contrast']}, "
        f"Delta={doc['gate1']['best_mean_diff_db']:+.3f} dB, p_Holm={doc['gate1']['best_p_holm']:.4f})",
        fontsize=10.2, fontweight="bold",
    )
    png_path = atlas_dir / "stage1_spectra_and_gate.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    rows_html = []
    for c in contrasts:
        rows_html.append(
            f"<tr><td>{html.escape(c['label'])}</td><td>{c['mean_diff_db']:+.4f}</td>"
            f"<td>[{c['boot_ci95_db'][0]:+.4f}, {c['boot_ci95_db'][1]:+.4f}]</td>"
            f"<td>{c['p_exact']:.6f}</td><td>{c['p_holm']:.6f}</td>"
            f"<td>{'YES' if c['passes_gate1'] else 'NO'}</td></tr>"
        )
    html_text = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>PVE-KIN-1b Stage 1 Atlas</title>"
        "<style>body{font-family:sans-serif;max-width:1100px;margin:24px auto;line-height:1.4}"
        "table{border-collapse:collapse;width:100%;margin:14px 0}th,td{border:1px solid #ccc;padding:6px 8px;text-align:center}"
        "th{background:#f2f2f2}img{max-width:100%;border:1px solid #ddd;margin:8px 0}</style></head><body>"
        f"<h1>PVE-KIN-1b Stage 1 Gate: {html.escape(doc['gate1']['verdict'])}</h1>"
        f"<p>Engine: jaxfne {html.escape(doc['provenance']['jaxfne_version'])} ({html.escape(doc['provenance']['edge_delivery'])}), "
        f"n={doc['n_seeds']} paired seeds (s11..s20).</p>"
        "<h2>Primary Contrasts (M_mod 50-80 Hz, Holm m=4)</h2>"
        "<table><tr><th>Contrast</th><th>Mean Delta (dB)</th><th>95% Boot CI</th><th>Exact p</th><th>Holm p</th><th>Gate 1 Pass</th></tr>"
        + "".join(rows_html)
        + "</table>"
        "<h2>V3 Summary Figure</h2><img src='stage1_spectra_and_gate.png'>"
        "<h2>V0 Construction Schematic</h2><img src='../jaxfne_network_hspice.png'>"
        "<h2>V1 Initial 1000 ms Raster</h2><img src='../raster_initial_1000ms.png'>"
        "<h2>V2 Final Raster (2000-3000 ms)</h2><img src='../raster_final.png'>"
        "</body></html>\n"
    )
    html_path = atlas_dir / "index.html"
    html_path.write_text(html_text, encoding="utf-8")
    return html_path, png_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("v1", "all"), required=True)
    args = ap.parse_args()
    if args.stage == "v1":
        print(make_v1())
    else:
        print(make_v1())
        print(make_v2())
        h, p = make_v3()
        print(h)
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
