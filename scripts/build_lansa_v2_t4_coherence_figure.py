"""Build Figure 5 for LANSA v2: Hierarchy KKT ceiling, coherence envelope, and distributed apical return."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jomission.anatomy.lansa_t4_analytical import distributed_return_dipole_potential, two_point_dipole_potential
from jomission.anatomy.prospective_analysis import DEFAULT_LFP_Y

ROOT = Path(__file__).resolve().parents[1]
HIER_JSON = ROOT / "results/anatomy/lansa_hierarchy_and_t4_bounds.json"
COH_JSON = ROOT / "results/anatomy/lansa_t4_coherence_and_asymmetry.json"
OUT_PNG = ROOT / "paper/_archive/jomission_lansa_v2/figures/fig_v2_t4_coherence_and_asymmetry.png"


def main() -> None:
    hier = json.loads(HIER_JSON.read_text(encoding="utf-8"))["hierarchy_cone_audit"]
    coh = json.loads(COH_JSON.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=300)
    plt.subplots_adjust(wspace=0.33, bottom=0.22, top=0.86, left=0.06, right=0.98)

    # Panel A: 12-target hierarchy KKT ceiling vs unconstrained signed subspace
    ax = axes[0]
    areas = ["PROTO", "V3", "7A", "V4", "PFC", "MT", "LIP", "MST", "V1", "8A", "TEO", "PMD"]
    x = np.arange(len(areas))
    kkt = [hier["per_area"][a]["global_max_r_ab_kkt"] for a in areas]
    signed = [hier["per_area"][a]["global_max_r_ab_signed"] for a in areas]
    ax.bar(x - 0.18, kkt, width=0.35, color="#2563eb", label=r"KKT cone ($w \geq 0$)")
    ax.bar(x + 0.18, signed, width=0.35, color="#94a3b8", label="Signed subspace")
    ax.axhline(0.60, color="#dc2626", ls="--", lw=1.1, label=r"Criterion $r=0.60$")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel(r"Max $r_{\alpha\beta}$", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("A. 12-Target Hierarchy KKT Ceiling", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", frameon=False)

    # Panel B: Exact Analytical Coherence Envelope [r_min, r_max] vs gamma_S/D
    ax = axes[1]
    curves = coh["exact_coherence_curves_vs_gamma"]
    gams = [c["gamma_S_over_D"] for c in curves]
    sym_in = [c["symmetric_2pt"]["r_incoherent"] for c in curves]
    sym_lo = [c["symmetric_2pt"]["r_min"] for c in curves]
    sym_hi = [c["symmetric_2pt"]["r_max"] for c in curves]
    dist_in = [c["distributed_apical"]["r_incoherent"] for c in curves]
    dist_lo = [c["distributed_apical"]["r_min"] for c in curves]
    dist_hi = [c["distributed_apical"]["r_max"] for c in curves]

    ax.fill_between(gams, sym_lo, sym_hi, color="#2563eb", alpha=0.18)
    ax.plot(gams, sym_in, "o-", color="#2563eb", lw=1.6, ms=3.5, label=r"2-pt sym ($L=0.30$)")
    ax.fill_between(gams, dist_lo, dist_hi, color="#0d9488", alpha=0.18)
    ax.plot(gams, dist_in, "s--", color="#0d9488", lw=1.6, ms=3.5, label=r"Dist. return ($L_{\mathrm{ap}}=0.65$)")
    ax.axhline(0.60, color="#dc2626", ls=":", lw=1.0)
    ax.set_xlabel(r"Superficial/deep power ratio $\gamma_{S/D}$", fontsize=9)
    ax.set_ylabel(r"Envelope $[r_{\min}, r_{\max}]$ vs. $\mathrm{PROTO}_{\alpha\beta}$", fontsize=9)
    ax.set_ylim(-0.40, 0.72)
    ax.set_title("B. Exact Coherence Envelope", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="lower left", frameon=False)

    # Panel C: Symmetric 2-point vs Distributed Apical Return Profiles vs PROTO_ab
    ax = axes[2]
    y_data = json.loads(DEFAULT_LFP_Y.read_text(encoding="utf-8"))
    z = np.asarray(y_data["axes"]["bin_center_rel_L4"], dtype=np.float64)
    freqs = np.asarray(y_data["axes"]["freq_hz"], dtype=np.float64)
    Y = np.asarray(y_data["Y"], dtype=np.float64)
    y_ab = np.median(Y, axis=2)[:, (freqs >= 10.0) & (freqs <= 30.0)].mean(axis=1)
    y_ab_n = y_ab / np.max(y_ab)

    v_sym, _ = two_point_dipole_potential(z, -0.35, 0.30)
    p_sym = (v_sym ** 2) / np.max(v_sym ** 2)
    v_d03, _ = distributed_return_dipole_potential(z, 0.30, -0.05, 0.25)
    p_d03 = (v_d03 ** 2) / np.max(v_d03 ** 2)
    v_d08, _ = distributed_return_dipole_potential(z, 0.30, -0.55, 0.25)
    p_d08 = (v_d08 ** 2) / np.max(v_d08 ** 2)

    ax.plot(z, y_ab_n, "k-", lw=2.0, label=r"Empirical $\mathrm{PROTO}_{\alpha\beta}$")
    ax.plot(z, p_sym, "--", color="#dc2626", lw=1.4, label=r"2-pt sym ($-0.35, +0.30$)")
    ax.plot(z, p_d03, "-", color="#2563eb", lw=1.6, label=r"Dist. ($L_{\mathrm{ap}}=0.30$ mm)")
    ax.plot(z, p_d08, "-.", color="#0d9488", lw=1.5, label=r"Dist. ($L_{\mathrm{ap}}=0.80$ mm)")
    ax.set_xlabel(r"Cortical depth $z$ rel. L4 (mm)", fontsize=9)
    ax.set_ylabel("Normalized power (a.u.)", fontsize=9)
    ax.set_ylim(-0.04, 1.35)
    ax.set_title("C. Distributed Return Asymmetry", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", ncol=2, frameon=False)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
