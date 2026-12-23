"""Programmatically generate paper/_archive/jomission_lansa_v2/supplement.tex from sealed JSON receipts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def build_supplement_tex() -> str:
    ns = _load("results/anatomy/lansa_noise_and_identifiability.json")
    hier = _load("results/anatomy/lansa_hierarchy_and_t4_bounds.json")
    het = _load("results/anatomy/lansa_heterogeneity_and_coherence.json")
    idc = _load("results/anatomy/lansa_identifiability_and_constraints.json")
    node0c = _load("results/lansa_nulls/node0c_factorial/summary.json")
    sealed = _load("manifests/sealed_artifacts.json")

    ev = ns["exact_vs_illconditioned"]
    pn = ns["propagated_lfp_noise"]
    tax = ns["constraint_epistemic_taxonomy"]

    # Table S1 rows: noise sweep
    s1_rows = []
    for row in pn["noise_sweep"]:
        s1_rows.append(
            f"    {row['corr_length_mm']:.2f} & {row['snr_lfp_raw']:.4f} & {row['snr_csd_raw']:.4f} & "
            f"{row['raw_ratio_csd_over_lfp']:.4f} & {row['snr_lfp_whitened']:.4f} & "
            f"{row['snr_csd_whitened']:.4f} & {row['dpi_ratio_csd_over_lfp_whitened']:.6f} \\\\"
        )

    # Table S2 rows: 12 empirical targets
    h_areas = hier["hierarchy_cone_audit"]["per_area"]
    coh_areas = het["coherence_attainability_gamma_0p20"]["per_area"]
    coh_proto = het["coherence_attainability_gamma_0p20"]["proto"]
    sink_areas = het["finite_sweep_1dof_area_adapted_sink"]["per_area"]

    s2_rows = []
    ordered_targets = ["PROTO", "V1", "V3", "V4", "MT", "MST", "TEO", "7A", "LIP", "8A", "PMD", "PFC"]
    for tname in ordered_targets:
        ha = h_areas[tname]
        ca = coh_proto if tname == "PROTO" else coh_areas[tname]
        xi_str = "--" if ca["xi_req_abs"] is None else f"{ca['xi_req_abs']:.4f}"
        tier_tex = ca["tier"].replace("_", r"\_")
        if tname == "PROTO":
            sink_str = "--"
        else:
            sa = sink_areas[tname]
            sink_str = f"{sa['r_incoherent_adapted']:.4f} ($z={sa['best_z_snk_mm']:.2f}$)"
        s2_rows.append(
            f"    \\texttt{{{tname}}} & {ha['global_max_r_ab_kkt']:.4f} & {ha['global_max_r_ab_signed']:.4f} & "
            f"{ca['r_incoherent']:.4f} & {ca['r_max']:.4f} & {xi_str} & \\texttt{{{tier_tex}}} & {sink_str} \\\\"
        )

    # Table S4 rows: key sealed LANSA artifacts
    wanted_paths = {
        "results/pve_kin_1b/stage2_summary.json",
        "results/lansa_nulls/forward_lfp_route_a/summary.json",
        "results/lansa_nulls/node0_replay/summary.json",
        "results/lansa_nulls/node0c_factorial/summary.json",
        "results/lansa_nulls/cl1_tier2_2comp/summary.json",
        "results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json",
        "results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json",
        "results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json",
        "results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json",
        "results/anatomy/chen2023_summary.json",
        "results/anatomy/discrepancy_and_prospective_analysis.json",
        "results/anatomy/lansa_hierarchy_and_t4_bounds.json",
        "results/anatomy/lansa_t4_coherence_and_asymmetry.json",
        "results/anatomy/lansa_heterogeneity_and_coherence.json",
        "results/anatomy/lansa_identifiability_and_constraints.json",
        "results/anatomy/lansa_noise_and_identifiability.json",
    }
    sealed_map = {e["path"]: e for e in sealed["artifacts"] if e["path"] in wanted_paths}
    s4_rows = []
    for p in sorted(wanted_paths):
        if p in sealed_map:
            e = sealed_map[p]
            p_tex = p.replace("_", r"\_")
            s4_rows.append(f"    \\texttt{{{p_tex}}} & \\texttt{{{e['blob'][:12]}}} & \\texttt{{{e['sealed_in']}}} \\\\")

    eta2 = node0c["primary_groups"]["Stage2:Ref"]["anova_r_ab"]["main_eta2"]
    het_reg = het["heterogeneity_regression_8_unambiguous_areas"]
    funnel = idc["joint_constraint_funnel"]
    stages = {s["stage"]: s["count"] for s in funnel["stages"]}

    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=2.0cm]{{geometry}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{longtable}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[hidelinks]{{hyperref}}
\setlength{{\emergencystretch}}{{3em}}

\title{{Supplementary Material: Forward-Field Closure Falsifies Point-Neuron Spectrolaminar Motifs and Isolates Compartment-Specific Routing}}
\author{{HN, \#001, \#002, \#003, AB\\
\small [OWNER\_METADATA\_PENDING: affiliations, ORCIDs, and corresponding author]}}
\date{{Final pre-submission supplement (v2), 2026-12-09}}

\begin{{document}}
\maketitle
\renewcommand{{\thesection}}{{S\arabic{{section}}}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\renewcommand{{\theequation}}{{S\arabic{{equation}}}}

\section{{Supplementary Note S1: Kirchhoff Non-Identifiability vs.\ Ill-Conditioning and Covariance-Aware LFP--CSD Bounds}}

\subsection{{Matched Full-Rank Ill-Conditioning vs.\ Exact Sub-Grid Nullspace}}
Let $\mathcal{{H}}_0 = \{{ I \in \mathbb{{R}}^N : \mathbf{{1}}^\top I = 0 \}}$ be the $(N-1)$-dimensional zero-sum transmembrane current hyperplane enforced by Kirchhoff's law at every instant, and let $Q \in \mathbb{{R}}^{{N \times (N-1)}}$ denote an orthonormal basis for $\mathcal{{H}}_0$ ($\|\mathbf{{1}}^\top Q\|_\infty = 6.66 \times 10^{{-16}}$). Given $M = 21$ laminar contacts ($0.05$~mm spacing) and quasi-static volume-conduction operator $K_{{\mathrm{{LFP}}}} \in \mathbb{{R}}^{{M \times N}}$ ($r_0 = 0.10$~mm, $\sigma = 0.30$~S/m):
\begin{{enumerate}}
  \item \textbf{{Matched source--contact grid ($M=21, N=21$):}} $A_{{\mathrm{{LFP}}}} = K_{{\mathrm{{LFP}}}} Q \in \mathbb{{R}}^{{21 \times 20}}$ has full column rank ${ev['A_LFP_matched']['numerical_rank']}$ ($\dim\ker = {ev['A_LFP_matched']['nullspace_dim']}$), so inversion is algebraically unique on $\mathcal{{H}}_0$, yet severe spatial low-pass attenuation yields condition number $\kappa(A_{{\mathrm{{LFP}}}}) = {ev['A_LFP_matched']['kappa']:.2f}$ ($\sigma_{{\min}}/\sigma_{{\max}} = {ev['A_LFP_matched']['sigma_min_over_sigma_max']:.6f}$). Applying the discrete $1$D second-difference operator $D_2 \in \mathbb{{R}}^{{19 \times 21}}$ yields $A_{{\mathrm{{CSD}}}} = (-D_2 K_{{\mathrm{{LFP}}}}) Q \in \mathbb{{R}}^{{19 \times 20}}$, which annihilates a $1$-D boundary-linear null mode ($\|A_{{\mathrm{{CSD}}}} v_{{\mathrm{{null}}}}\|_2 = {ev['A_CSD_interior']['boundary_linear_null_norm']:.3e}$) while improving conditioning $36.06\times$ on its $19$-D interior range ($\kappa = {ev['A_CSD_interior']['kappa_19d_range']:.2f}$).
  \item \textbf{{Sub-grid overcomplete sources ($M=21, N=41$):}} $A_{{\mathrm{{LFP,under}}}} = K_{{\mathrm{{LFP}}}} Q \in \mathbb{{R}}^{{21 \times 40}}$ has rank ${ev['A_LFP_underdetermined']['numerical_rank']}$ and an exact algebraic nullspace of dimension $\dim\ker(A_{{\mathrm{{LFP,under}}}}) = {ev['A_LFP_underdetermined']['nullspace_dim']}$, admitting unit-norm silent currents ($\|I\|_2 = {ev['A_LFP_underdetermined']['silent_current_norm']:.4f}$, $|\mathbf{{1}}^\top I| = {ev['A_LFP_underdetermined']['silent_kirchhoff_err']:.3e}$, $\|K_{{\mathrm{{LFP}}}} I\|_2 = {ev['A_LFP_underdetermined']['silent_lfp_norm']:.3e}$).
\end{{enumerate}}

\subsection{{Covariance-Aware LFP--CSD Data Processing Inequality}}
Let $\Delta\phi = \phi_B - \phi_A \in \mathbb{{R}}^M$ denote the extracellular potential difference between a monopolar deep-sink / distributed-apical-return profile ($A$) and a split quadrupolar mimic ($B$, $\Delta z = {pn['split_half_width_mm']:.2f}$~mm), and let $\Delta c = D_2 \Delta\phi \in \mathbb{{R}}^{{M-2}}$ be its $1$D CSD difference. Under additive zero-mean LFP noise $\epsilon \sim \mathcal{{N}}(0, \Sigma_\Phi)$ with $\Sigma_{{\Phi,ij}} = \sigma_n^2 e^{{-|z_i - z_j|/\ell_c}}$, linear propagation gives $\Sigma_{{\mathrm{{CSD}}}} = D_2 \Sigma_\Phi D_2^\top$. The squared optimal whitened discrimination SNRs satisfy
\begin{{equation}}
  \mathrm{{SNR}}_{{\mathrm{{CSD,w}}}}^2 = \Delta\phi^\top D_2^\top (D_2 \Sigma_\Phi D_2^\top)^{{-1}} D_2 \Delta\phi \;\le\; \Delta\phi^\top \Sigma_\Phi^{{-1}} \Delta\phi = \mathrm{{SNR}}_{{\mathrm{{LFP,w}}}}^2,
\end{{equation}}
because $P = \Sigma_\Phi^{{1/2}} D_2^\top (D_2 \Sigma_\Phi D_2^\top)^{{-1}} D_2 \Sigma_\Phi^{{1/2}}$ is an orthogonal projector ($P^2 = P = P^\top \preceq I$), enforcing the Data Processing Inequality ($\mathrm{{SNR}}_{{\mathrm{{CSD,w}}}}/\mathrm{{SNR}}_{{\mathrm{{LFP,w}}}} \le 1$) at every $\ell_c \ge 0$. By contrast, standard unwhitened estimators ($\|\Delta c\|_2 / \sqrt{{\mathrm{{tr}}(\Sigma_{{\mathrm{{CSD}}}})}}$ vs.\ $\|\Delta\phi\|_2 / \sqrt{{\mathrm{{tr}}(\Sigma_\Phi)}}$) cross $1.0$ at $\ell_c^* = {pn['crossover_corr_length_mm']:.4f}$~mm (Table~\ref{{tab:s1}}).

\begin{{table}}[h]
  \centering
  \caption{{Propagated LFP-noise covariance sweep ($\Sigma_{{\mathrm{{CSD}}}} = D_2 \Sigma_\Phi D_2^\top$, split half-width $\Delta z = {pn['split_half_width_mm']:.2f}$~mm).}}
  \label{{tab:s1}}
  \scriptsize
  \begin{{tabular}}{{rrrrrrr}}
    \toprule
    $\ell_c$ (mm) & $\mathrm{{SNR}}_{{\mathrm{{LFP,raw}}}}$ & $\mathrm{{SNR}}_{{\mathrm{{CSD,raw}}}}$ & Raw Ratio & $\mathrm{{SNR}}_{{\mathrm{{LFP,w}}}}$ & $\mathrm{{SNR}}_{{\mathrm{{CSD,w}}}}$ & DPI Ratio ($\le 1$) \\
    \midrule
{chr(10).join(s1_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\section{{Supplementary Note S2: KKT Cone Bounds, Coherence Envelope, and Distributed Apical-Return Derivation}}
For fixed Stage~2B population profiles $\{{\phi_S, \phi_M, \phi_D\}}$ and target $\tau$, maximizing Pearson $r(w_S\phi_S + w_M\phi_M + w_D\phi_D, \tau)$ over the non-negative cone $w \in \mathbb{{R}}_{{\ge 0}}^3 \setminus \{{0\}}$ reduces to enumerating the $7$ active-face subsets ($1$--$3$ positive coordinates) and selecting the feasible KKT stationary point; across all $12$ empirical targets, $\max r_{{\alpha\beta}} = {hier['hierarchy_cone_audit']['max_r_ab_kkt_across_all_areas']:.4f} < 0.60$ (Table~\ref{{tab:s2}}). In the two-source ($S, D$) model with power ratio $\gamma_{{S/D}} = P_S/P_D$ and cross-source coherence $\xi = |\rho_{{SD}}|\cos\phi \in [-1, 1]$, writing $r(\xi) = (a + b\xi)/\sqrt{{c + d\xi}}$ and solving $\frac{{d}}{{d\xi}}r(\xi) = 0$ yields the exact grid-free extremum $\xi^* = (ad - 2bc)/(bd)$ (clamped to $[-1, 1]$). For a point sink $-I_0$ at $z_{{\mathrm{{snk}}}}$ paired with uniform apical return $+I_0/L_{{\mathrm{{ap}}}}$ over $[z_{{\mathrm{{snk}}}}-L_{{\mathrm{{ap}}}}, z_{{\mathrm{{snk}}}}]$, quasi-static integration gives the Kirchhoff-exact ($0.0$~pA residual) potential:
\begin{{equation}}
  \phi(z) = \frac{{1}}{{4\pi\sigma}}\!\left[ \frac{{-I_0}}{{\sqrt{{(z - z_{{\mathrm{{snk}}}})^2 + r_0^2}}}} + \frac{{I_0}}{{L_{{\mathrm{{ap}}}}}}\!\left(\mathrm{{arsinh}}\frac{{z_{{\mathrm{{snk}}}} - z}}{{r_0}} - \mathrm{{arsinh}}\frac{{z_{{\mathrm{{snk}}}} - L_{{\mathrm{{ap}}}} - z}}{{r_0}}\right)\right].
\end{{equation}}

\begin{{table}}[h]
  \centering
  \caption{{Complete $12$-target KKT cone bounds (\texttt{{T4-A}}), coherence attainability ($\gamma_{{S/D}} = 0.20$), and $1$-DOF sink-only sweep.}}
  \label{{tab:s2}}
  \scriptsize
  \begin{{tabular}}{{lrrrrrll}}
    \toprule
    Target & KKT $r_{{\alpha\beta}}$ & Signed $r_{{\alpha\beta}}$ & $r_{{\mathrm{{incoh}}}}$ & $r_{{\max}}$ & $|\xi|_{{\mathrm{{req}}}}$ & Tier & $1$-DOF Adapted Sink \\
    \midrule
{chr(10).join(s2_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\section{{Supplementary Tables S3--S4: Negative-Result Register, Epistemic Taxonomy, and Sealed Provenance}}

\begin{{table}}[h]
  \centering
  \caption{{Negative-result register and \texttt{{C0--C4}} constraint-funnel summary (\texttt{{C0}}: {stages['C0_all_kirchhoff']}, \texttt{{C1}}: {stages['C1_lfp_match_only']}, \texttt{{C2}}: {stages['C2_plus_unimodal_csd']}, \texttt{{C3}}: {stages['C3_plus_morphology_prior']}, \texttt{{C4}}: {stages['C4_plus_phys_coherence']}).}}
  \label{{tab:s3}}
  \scriptsize
  \begin{{tabular}}{{llp{{8.2cm}}}}
    \toprule
    Layer / Test & Outcome & Quantitative Basis \\
    \midrule
    Layer 2 (\texttt{{Node 0c}}) & Falsified ($0/324$) & Reference $\eta^2 = {eta2['R_reference']:.4f}$ vs.\ kinetics $\eta^2 = {eta2['K_kinetics']:.4f}$; $0/324$ joint pass ($r_{{\alpha\beta}}, r_\gamma \ge 0.60$) \\
    Layer 3 (\texttt{{CL1 Tier 2}}) & Null ($0/64$) & \texttt{{CL1\_T2\_NULL\_OR\_UNREPLICATED}}; non-separable conductance dynamics ($55.7\%/44.3\%$) \\
    Layer 4b (\texttt{{Stage 2A}}) & Null ($p=1.0$) & Dendritic SST $\Delta g_{{\mathrm{{SST}}}} = +12.822$~nS $\ll \omega C_d = 50.27$~nS at $80$~Hz \\
    Layer 4c (\texttt{{Stage 2B}}) & No dipole flip & $\Delta G_{{\mathrm{{FB}},\alpha\beta}} = -0.2159$ ($p = 0.0234$), $\cos = +0.3034 > 0$ \\
    Layer 5b ($1$-DOF sink) & Null ($4/11$ flat) & Area-adapted $z_{{\mathrm{{snk}}}}$ leaves $n_{{\mathrm{{pass}}}} = 4/11$ unchanged \\
    Layer 5b ($8$-area OLS) & Null ($\alpha = 0.05$) & \texttt{{SST/PV}} $r = {het_reg['measured_chen2023_SST_over_PV']['pearson_r']:.4f}$ ($p = {het_reg['measured_chen2023_SST_over_PV']['pearson_p']:.4f}$); $E$ fraction $r = {het_reg['measured_chen2023_E_fraction']['pearson_r']:.4f}$ ($p = {het_reg['measured_chen2023_E_fraction']['pearson_p']:.4f}$) \\
    \bottomrule
  \end{{tabular}}
\end{{table}}

\begin{{longtable}}{{@{{}}lll@{{}}}}
  \caption{{Sealed LANSA artifact provenance (\texttt{{manifests/sealed\_artifacts.json}}). Frozen legacy \texttt{{paper/jomission\_lansa/main.pdf}} SHA-256: \texttt{{abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4}}.}}
  \label{{tab:s4}} \\
  \toprule
  Artifact Path & Blob Prefix & Sealed In \\
  \midrule
  \endfirsthead
  \toprule
  Artifact Path & Blob Prefix & Sealed In \\
  \midrule
  \endhead
  \bottomrule
  \endlastfoot
{chr(10).join(s4_rows)}
\end{{longtable}}

\end{{document}}
"""
    return tex


def main() -> None:
    out_path = ROOT / "paper/_archive/jomission_lansa_v2/supplement.tex"
    out_path.write_text(build_supplement_tex(), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
