#!/usr/bin/env python3
"""Mechanically verify paper/_archive/jomission_lansa_v2/main.tex against hashed JSON summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PDF = (
    ROOT / "paper/_archive/jomission_lansa/main.pdf"
    if (ROOT / "paper/_archive/jomission_lansa/main.pdf").exists()
    else ROOT / "paper/_archive/jomission_lansa/main.pdf"
)
FROZEN_SHA256 = "abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4"


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def _tex_plain(tex: str) -> str:
    """Normalize TeX escapes for token matching while preserving numbers."""
    return tex.replace(r"\_", "_").replace(r"\%", "%")


def _extract_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"^@\w+\{([^,\s]+),", bib_text, flags=re.MULTILINE))


def _extract_cited_keys(tex: str) -> set[str]:
    keys: set[str] = set()
    for match in re.finditer(r"\\cite[pt]?\{([^}]+)\}", tex):
        for k in match.group(1).split(","):
            k = k.strip()
            if k:
                keys.add(k)
    return keys


def verify(tex_path: Path, bib_path: Path) -> list[str]:
    errors: list[str] = []
    tex = tex_path.read_text(encoding="utf-8")
    plain = _tex_plain(tex)
    bib_text = bib_path.read_text(encoding="utf-8")

    # 1. Frozen paper integrity
    if not FROZEN_PDF.exists():
        errors.append(f"Missing frozen PDF: {FROZEN_PDF}")
    else:
        actual_sha = hashlib.sha256(FROZEN_PDF.read_bytes()).hexdigest()
        if actual_sha != FROZEN_SHA256:
            errors.append(f"Frozen PDF sha256 mismatch: {actual_sha} != {FROZEN_SHA256}")

    # 2. Artifacts existence
    v2_dir = (
        ROOT / "paper/_archive/jomission_lansa_v2"
        if (ROOT / "paper/_archive/jomission_lansa_v2").exists()
        else ROOT / "paper/_archive/jomission_lansa_v2"
    )
    for rel in [
        "main.pdf",
        "supplement.pdf",
        "supplement.tex",
        "figures/fig_v2_architecture_and_field_equations.png",
        "figures/fig_v2_forward_lfp_closure.png",
        "figures/fig_v2_cl1_t3_communication_and_residuals.png",
        "figures/fig_v2_chen2023_anatomy_audit.png",
        "figures/fig_v2_t4_coherence_and_asymmetry.png",
        "figures/fig_v2_t4_attainability_and_heterogeneity.png",
        "figures/fig_v2_identifiability_and_joint_constraints.png",
    ]:
        if not (v2_dir / rel).exists():
            errors.append(f"Missing v2 artifact: {v2_dir / rel}")

    # 3. Forbidden tokens
    if re.search(r"\bSOM\b", tex):
        errors.append("Forbidden token 'SOM' found in main.tex (use SST).")
    if re.search(r"agent\s+choice", tex, flags=re.IGNORECASE):
        errors.append("Forbidden placeholder 'agent choice' found in main.tex.")

    # 4. Required markers
    for marker in ["OPEN-80", "OWNER_METADATA_PENDING"]:
        if marker not in plain:
            errors.append(f"Missing required marker '{marker}' in main.tex.")

    # 5. 1:1 bibliography check
    bib_keys = _extract_bib_keys(bib_text)
    cited_keys = _extract_cited_keys(tex)
    missing_from_bib = sorted(cited_keys - bib_keys)
    uncited_in_bib = sorted(bib_keys - cited_keys)
    if missing_from_bib:
        errors.append(f"Cited keys missing from refs.bib: {missing_from_bib}")
    if uncited_in_bib:
        errors.append(f"Uncited keys in refs.bib: {uncited_in_bib}")

    # 6. Numeric / verdict checks against hashed JSONs
    pve = _load_json("results/pve_kin_1b/stage2_summary.json")
    ref = pve["arms"]["Ref"]["tier3_Lminus_s015"]
    route_a = _load_json("results/lansa_nulls/forward_lfp_route_a/summary.json")
    ra_can = route_a["groups"]["Stage2:Ref"]["configs"]["canonical"]
    node0 = _load_json("results/lansa_nulls/node0_replay/summary.json")
    n0_prim = node0["primary_groups"]["Stage2:Ref"]["kernels"]["primary"]
    node0c = _load_json("results/lansa_nulls/node0c_factorial/summary.json")
    cf = node0c["central_falsifier"]["admissible_dendritic_324"]
    eta2 = node0c["primary_groups"]["Stage2:Ref"]["anova_r_ab"]["main_eta2"]
    cl1_t2 = _load_json("results/lansa_nulls/cl1_tier2_2comp/summary.json")
    s1 = _load_json("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2a = _load_json("results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json")
    s2b = _load_json("results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json")
    res = _load_json("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")
    chen = _load_json("results/anatomy/chen2023_summary.json")
    e_stats = chen["global_143_region_stats"]["E_fraction_of_neurons_min_median_max"]
    r_stats = chen["global_143_region_stats"]["SST_to_PV_min_median_max"]
    c_mmc5 = chen["target_areas_mmc5"]
    c_f001 = chen["target_areas_portal_f001"]["areas"]
    disc = _load_json("results/anatomy/discrepancy_and_prospective_analysis.json")
    d_can = disc["discrepancies"]["jaxfne_canonical_vs_V1"]
    d_s2 = disc["discrepancies"]["jaxfne_suite2_v1_vs_V1"]
    t4a = disc["h_cl1_t4_spatial_currents"]["theorem_t4_a_population_ratio_invariance"]
    t4b = disc["h_cl1_t4_spatial_currents"]["theorem_t4_b_spatial_current_shift"]
    t4_scope = disc["h_cl1_t4_spatial_currents"]["scope_audit"]
    unc = disc["tensor_uncertainty_and_missingness"]
    sst_cap = disc["sst_capacitive_admittance"]
    hier = _load_json("results/anatomy/lansa_hierarchy_and_t4_bounds.json")["hierarchy_cone_audit"]
    t4c = _load_json("results/anatomy/lansa_t4_coherence_and_asymmetry.json")
    het_coh = _load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")
    if not het_coh.get("zero_spiking_simulations"):
        errors.append("LANSA heterogeneity JSON violates zero_spiking_simulations.")
    coh_areas = het_coh["coherence_attainability_gamma_0p20"]["per_area"]
    het_reg = het_coh["heterogeneity_regression_8_unambiguous_areas"]
    knu = het_coh["kirchhoff_non_uniqueness"]
    sweep_1dof = het_coh["finite_sweep_1dof_area_adapted_sink"]
    if sweep_1dof.get("n_passing_060_area_adapted") != 4:
        errors.append(
            f"Expected 1-DOF area-adapted sink sweep n_passing_060_area_adapted == 4, got {sweep_1dof.get('n_passing_060_area_adapted')}"
        )
    falsifiers = het_coh.get("minimal_H_CL1_T4_spec", {}).get("falsifiers", [])
    if not falsifiers or "4/11" not in falsifiers[0]:
        errors.append("Expected F-T4-1 to record 4/11 1-DOF sink-only baseline.")
    id_con = _load_json("results/anatomy/lansa_identifiability_and_constraints.json")
    if not id_con.get("zero_spiking_simulations"):
        errors.append("LANSA identifiability JSON violates zero_spiking_simulations.")
    ni = id_con["kirchhoff_lfp_nonidentifiability"]
    sw06 = [r for r in ni["quadrupolar_perturbation_sweep"] if abs(r["split_half_width_mm"] - 0.06) < 1e-6][0]
    ns_con = _load_json("results/anatomy/lansa_noise_and_identifiability.json")
    if not ns_con.get("zero_spiking_simulations"):
        errors.append("LANSA noise/identifiability JSON violates zero_spiking_simulations.")
    pn = ns_con["propagated_lfp_noise"]
    sw_n = {round(row["corr_length_mm"], 2): row for row in pn["noise_sweep"]}

    expected_tokens: list[tuple[str, str]] = [
        ("ns_crossover", f"{pn['crossover_corr_length_mm']:.4f}"),
        ("ns_raw_00", f"{sw_n[0.0]['raw_ratio_csd_over_lfp']:.4f}"),
        ("ns_raw_04", f"{sw_n[0.40]['raw_ratio_csd_over_lfp']:.4f}"),
        ("id_kappa_lfp", f"{ni['kappa_lfp']:.2f}"),
        ("id_kappa_csd", f"{ni['kappa_csd']:.2f}"),
        ("id_kappa_ratio", f"{ni['condition_number_ratio_lfp_over_csd']:.2f}"),
        ("id_gain_06", f"{sw06['csd_to_lfp_discrimination_gain']:.2f}"),
        ("het_pfc_xi", f"{coh_areas['PFC']['xi_req_abs']:.4f}"),
        ("het_8a_xi", f"{coh_areas['8A']['xi_req_abs']:.4f}"),
        ("het_sst_pv_r", f"{het_reg['measured_chen2023_SST_over_PV']['pearson_r']:.4f}"),
        ("het_knu_v_corr", f"{knu['lfp_potential_corr']:.4f}"),
        ("het_knu_csd_corr", f"{knu['csd_second_diff_corr']:.4f}"),
        ("hier_med", f"{hier['median_r_ab_kkt_across_areas']:.4f}"),
        ("hier_max", f"{hier['max_r_ab_kkt_across_all_areas']:.4f}"),
        ("asym_max", f"{t4c['exact_asymmetry_law'][-1]['deep_to_return_power_ratio']:.3f}"),
        ("dist_best", f"{t4c['finite_sweep_summary']['best_distributed_apical_gamma_0p20']['r_incoherent']:.4f}"),
        ("pve_r_ab", f"{ref['mean_r_ab_150']:.4f}"),
        ("pve_r_gm", f"{ref['mean_r_gm_150']:.4f}"),
        ("route_a_r_ab", f"{ra_can['mean_r_ab']:.4f}"),
        ("route_a_r_gm", f"{ra_can['mean_r_gm']:.4f}"),
        ("node0_r_ab", f"{n0_prim['r_ab']['mean']:.4f}"),
        ("node0_r_gm", f"{n0_prim['r_gm']['mean']:.4f}"),
        ("node0c_n_cells", str(cf["n_cells"])),
        ("node0c_n_pass_ab", str(cf["n_pass_ab_060"])),
        ("node0c_n_pass_joint", str(cf["n_pass_ab_gm060_ord"])),
        ("node0c_max_unipolar", f"{cf['max_r_ab_by_reference']['unipolar_inf']:.4f}"),
        ("node0c_max_gt200", f"{cf['max_r_ab_by_reference']['ref_guide_tube_200um']:.4f}"),
        ("node0c_max_pia", f"{cf['max_r_ab_by_reference']['ref_pia_0um']:.4f}"),
        ("eta2_R", f"{eta2['R_reference']:.4f}"),
        ("eta2_K", f"{eta2['K_kinetics']:.4f}"),
        ("eta2_T", f"{eta2['T_targeting']:.4f}"),
        ("eta2_G", f"{eta2['G_axial']:.4f}"),
        ("eta2_M", f"{eta2['M_morphology']:.4f}"),
        ("cl1_t2_verdict", cl1_t2["outcome"] if isinstance(cl1_t2.get("outcome"), str) else "CL1_T2_NULL_OR_UNREPLICATED"),
        ("s1_verdict", s1["outcome"]["classification"]),
        ("s1_dG", f"+{s1['outcome']['primary_holm']['Delta_G_FF_gm']['mean']:.4f}"),
        ("s1_dDAI", f"+{s1['outcome']['primary_holm']['Delta_DAI_MS_gm']['mean']:.4f}"),
        ("s1_p_holm", f"{s1['outcome']['primary_holm']['Delta_G_FF_gm']['p_holm']:.6f}"),
        ("s2a_verdict", s2a["outcome"]["classification"]),
        ("s2a_i_som", f"{s2a['chosen_i_som_s_pA']:.1f}"),
        ("s2a_I_logG", f"{s2a['outcome']['primary_holm']['I_log_G_FF']['mean']:.4f}"),
        ("s2a_I_DAI", f"+{s2a['outcome']['primary_holm']['I_DAI_MS']['mean']:.4f}"),
        ("s2a_p_holm", f"{s2a['outcome']['primary_holm']['I_log_G_FF']['p_holm']:.1f}"),
        ("s2a_sst_dg", f"+{s2a['outcome']['sst_dend_check']['A0_C1_minus_C0']['mean']:.3f}"),
        ("s2b_verdict", s2b["outcome"]["classification"]),
        ("s2b_dG", f"{s2b['outcome']['primary_holm']['Delta_G_FB_ab']['mean']:.4f}"),
        ("s2b_dDAI", f"{s2b['outcome']['primary_holm']['Delta_DAI_SM_ab']['mean']:.4f}"),
        ("s2b_cos", f"+{s2b['outcome']['primary_holm']['Cos_Dipole_Flip_ab']['mean']:.4f}"),
        ("s2b_p_holm", f"{s2b['outcome']['primary_holm']['Delta_G_FB_ab']['p_holm']:.7f}"),
        ("res_ampa_dend", f"+{res['part_a_m_layer_dipole_decomposition']['by_arm']['A0_Bsoma_C0']['proj_pA_per_Hz']['AMPA_dend']['mean']:.2f}"),
        ("res_ampa_soma", f"{res['part_a_m_layer_dipole_decomposition']['by_arm']['A0_Bsoma_C0']['proj_pA_per_Hz']['AMPA_soma']['mean']:.2f}"),
        ("res_closure_err", f"{res['gates']['max_lfp_closure_rel_err']:.3e}".replace("e-16", r"\times 10^{-16}")),
        ("chen_n_regions", str(chen["taxonomy_reconciliation"]["n_regions"])),
        ("chen_e_min", f"{100.0 * e_stats[0]:.2f}%"),
        ("chen_e_med", f"{100.0 * e_stats[1]:.2f}%"),
        ("chen_e_max", f"{100.0 * e_stats[2]:.2f}%"),
        ("chen_sst_pv_med", f"{r_stats[1]:.3f}"),
        ("chen_v1_sst_pv", f"{c_mmc5['V1']['ratios']['SST_to_PV']:.3f}"),
        ("chen_8ad_chc", f"{100.0 * c_mmc5['8Ad']['neuronal_composition']['CHC']:.3f}%"),
        ("chen_crosscheck_r", f"{chen['monkey_f001_vs_mmc5_crosscheck']['pearson_r']:.4f}"),
        ("chen_v1_s_r", f"{c_f001['V1']['modules']['S']['R_sst_pvalb']:.3f}"),
        ("chen_v1_m_r", f"{c_f001['V1']['modules']['M']['R_sst_pvalb']:.3f}"),
        ("chen_v1_d_r", f"{c_f001['V1']['modules']['D']['R_sst_pvalb']:.3f}"),
        ("disc_can_js", f"{d_can['mean_js_divergence_bits']:.4f}"),
        ("disc_can_l1", f"{d_can['mean_l1_distance']:.4f}"),
        ("disc_s2_js", f"{d_s2['mean_js_divergence_bits']:.4f}"),
        ("disc_s2_l1", f"{d_s2['mean_l1_distance']:.4f}"),
        ("t4a_max_r", f"{t4a['global_max_r_ab_across_all_arms_and_refs']:.4f}"),
        ("t4b_n_pass", str(t4b["n_passing_dipole_configs"])),
        ("t4b_min_depth", f"{t4b['min_deep_sink_depth_mm']:.2f}"),
        ("t4b_max_gamma", f"{t4b['max_allowable_gamma_S_to_D']:.2f}"),
        ("psst1_20hz", f"{100.0 * sst_cap['shunting_reduction_20Hz_at_g0_10nS']:.2f}%"),
        ("psst1_80hz", f"{100.0 * sst_cap['shunting_reduction_80Hz_at_g0_10nS']:.2f}%"),
        ("psst1_ratio", f"{sst_cap['selectivity_ratio_20Hz_over_80Hz']:.2f}"),
        ("t4a_signed", f"{t4_scope['T4-A_fixed_profile_cone']['unconstrained_signed_subspace_max_r']:.4f}"),
        ("t4b_coh_pi", f"{t4_scope['T4-B_1d_dipole_grid']['coherent_cross_term_sensitivity']['pi']['r_ab']:.4f}"),
        ("unc_ci_med", f"{unc['counting_ci95_half_width_6l']['median_half_width']:.4f}"),
        ("unc_n1_n3_r", f"{unc['empirical_n1_vs_n3_area_sst_pv']['pearson_r']:.4f}"),
        ("unc_sens_can", f"{unc['v1_inhibitory_plus_minus_20pct_sensitivity']['canonical_js_bits_min']:.4f}"),
        ("unc_sens_s2", f"{unc['v1_inhibitory_plus_minus_20pct_sensitivity']['suite2_v1_js_bits_min']:.4f}"),
    ]

    for label, token in expected_tokens:
        if token not in plain:
            errors.append(f"Missing/mismatched token for {label}: expected '{token}' in {tex_path.name}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LANSA v2 manuscript against hashed JSON summaries.")
    parser.add_argument(
        "--tex-path",
        type=Path,
        default=ROOT / "paper/_archive/jomission_lansa_v2/main.tex",
        help="Path to main.tex to verify.",
    )
    parser.add_argument(
        "--bib-path",
        type=Path,
        default=ROOT / "paper/_archive/jomission_lansa_v2/refs.bib",
        help="Path to refs.bib to verify.",
    )
    args = parser.parse_args()
    errors = verify(args.tex_path, args.bib_path)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print("VERIFY_LANSA_V2_M3_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
