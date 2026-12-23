#!/usr/bin/env python3
"""Mechanically verify paper/_archive/jomission_fixation_v1/main.tex against hashed/observed JSON receipts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def _tex_plain(tex: str) -> str:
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

    # 1. Artifacts existence
    v1_dir = (
        ROOT / "paper/_archive/jomission_fixation_v1"
        if (ROOT / "paper/_archive/jomission_fixation_v1").exists()
        else ROOT / "paper/_archive/jomission_fixation_v1"
    )
    for rel in [
        "main.pdf",
        "figures/fig_fixation_v1_foundations.png",
        "figures/fig_fixation_v1_closed_loop_theory.png",
        "figures/fig_fixation_v1_inference_and_escape.png",
        "figures/fig_fixation_v1_plasticity_and_survival.png",
        "figures/fig_fixation_v1_readiness_and_phase.png",
        "figures/fig_fixation_v1_dev_calibration_v0_v1.png",
        "figures/fig_fixation_v1_stage1_qualification.png",
        "figures/fig_fixation_v1_stage1_dissection.png",
        "figures/fig_fixation_v1_autonomous_damping.png",
        "figures/fig_fixation_v1_timescale_factorial.png",
        "figures/fig_fixation_v1_learning_dynamics.png",
        "figures/fig_fixation_v1_learning_stability.png",
        "figures/fig_fixation_v1_projection_and_reserve.png",
        "figures/fig_fixation_v1_l2_deficit_and_rawvar.png",
        "figures/fig_fixation_v1_gain_noise_and_hmin.png",
    ]:
        if not (v1_dir / rel).exists():
            errors.append(f"Missing Fixation v1 artifact: {v1_dir / rel}")

    # 2. Forbidden tokens & placeholder bib check
    if re.search(r"\bSOM\b", tex):
        errors.append("Forbidden token 'SOM' found in main.tex (use SST).")
    if re.search(r"agent\s+choice", tex, flags=re.IGNORECASE):
        errors.append("Forbidden placeholder 'agent choice' found in main.tex.")
    if "In preparation" in bib_text:
        errors.append("Placeholder 'In preparation' found in refs.bib.")

    # 3. Required markers
    for marker in [
        "OWNER_METADATA_PENDING",
        "CONFIRMATORY_RESULTS_PENDING_OPEN83_AND_SEED2026_LOCK",
        "OPEN-83",
        "seed 2026",
        "dev_starts_2025",
    ]:
        if marker not in plain:
            errors.append(f"Missing required marker '{marker}' in main.tex.")

    # 4. 1:1 bibliography check
    bib_keys = _extract_bib_keys(bib_text)
    cited_keys = _extract_cited_keys(tex)
    missing_from_bib = sorted(cited_keys - bib_keys)
    uncited_in_bib = sorted(bib_keys - cited_keys)
    if missing_from_bib:
        errors.append(f"Cited keys missing from refs.bib: {missing_from_bib}")
    if uncited_in_bib:
        errors.append(f"Uncited keys in refs.bib: {uncited_in_bib}")

    # 5. Numeric & verdict cross-checks
    audit = _load_json("results/fixation_boat/receipt_integrity_audit.json")
    if not audit.get("zero_new_simulations") or audit.get("held_out_seed_2026_touched"):
        errors.append("Receipt integrity audit violates zero_new_simulations or held_out_seed_2026_touched.")
    v1_chk = audit["dev100_v1_checks"]
    v2_rest = audit["dev100_v2_resting_audit"]
    tensor = _load_json("results/anatomy/macaque_population_tensor.json")
    disc = _load_json("results/anatomy/discrepancy_and_prospective_analysis.json")
    theory = _load_json("results/fixation_boat/closed_loop_theory_and_qualification.json")
    if not theory.get("zero_new_simulations") or theory.get("held_out_seed_2026_touched"):
        errors.append("Closed-loop theory JSON violates zero_new_simulations or held_out_seed_2026_touched.")
    stab = theory["stability"]
    elig = theory["eligibility_credit_assignment"]
    stat = theory["statistical_qualification"]
    conf = _load_json("results/fixation_boat/confirmatory_inference_and_escape.json")
    if not conf.get("zero_spiking_simulations") or conf.get("held_out_seed_2026_touched"):
        errors.append("Confirmatory inference JSON violates zero_spiking_simulations or held_out_seed_2026_touched.")
    iq = conf["inference_qualification"]["regimes"]
    sr = conf["stochastic_escape_and_regimes"]
    r3_nl = sr["three_regime_separation"]["regime_III_linear_unstable_nonlinear_bounded_behavioral_failure"]
    r1_nl = sr["three_regime_separation"]["regime_I_stable_bounded_success"]["metrics"]
    lsi = _load_json("results/fixation_boat/learning_survival_and_inference.json")
    if not lsi.get("zero_spiking_simulations") or lsi.get("held_out_seed_2026_touched"):
        errors.append("Learning/survival JSON violates zero_spiking_simulations or held_out_seed_2026_touched.")
    elig2 = lsi["eligibility_two_sided_window"]
    tfl = lsi["three_factor_learning_mechanisms"]["conditions"]
    inf_alt = lsi["inference_alternatives"]["regimes"]
    bnd = lsi["survival_and_boundedness"]["boundedness_separation"]
    erp = _load_json("results/fixation_boat/experimental_readiness_and_plasticity_phase.json")
    if not erp.get("zero_spiking_simulations") or erp.get("held_out_seed_2026_touched"):
        errors.append("Experimental readiness JSON violates zero_spiking_simulations or held_out_seed_2026_touched.")
    erp_gain = max(r["kp_eff_restoring"] for r in erp["trace_vs_behavior"]["behavioral_sweep"])
    erp_occ = max(r["mean_occupancy"] for r in erp["trace_vs_behavior"]["behavioral_sweep"])
    erp_hc = erp["engaged_homeostasis"]["conditions"]
    erp_fhb = erp["fhb_uub_gas_separation"]["regimes"]["FHB_only_weak_exp_instability"]["horizons"]["T_200s"]["max_r"]
    dev_cal = _load_json("results/fixation_boat/dev_calibration_r1_r4_and_v1.json")
    if dev_cal.get("seed_used") != 2025 or dev_cal.get("held_out_seed_2026_touched"):
        errors.append("Dev calibration JSON violates seed_used==2025 or held_out_seed_2026_touched.")
    if not dev_cal.get("full_calibrated_r1_r4", {}).get("all_pass"):
        errors.append("Dev calibration JSON full_calibrated_r1_r4.all_pass is not True.")

    expected_tokens: list[tuple[str, str]] = [
        ("cal_r2_e", f"{dev_cal['full_calibrated_r1_r4']['R2']['E_rate_Hz']:.2f}"),
        ("cal_r4_max", f"{dev_cal['full_calibrated_r1_r4']['R4']['max_neuron_rate_Hz']:.2f}"),
        ("cal_p1_min_r", f"{dev_cal['closed_loop_dev_2025']['P1']['mean_min_r']:.4f}"),
        ("erp_gain_peak", f"{erp_gain:.4f}"),
        ("erp_occ_peak", f"{erp_occ:.4f}"),
        ("erp_h0_row", f"{erp_hc['H0_unconstrained_high_eta']['final_max_row_norm']:.4f}"),
        ("erp_h2_row", f"{erp_hc['H2_engaged_stabilizing_cap']['final_max_row_norm']:.4f}"),
        ("erp_fhb_200", f"{erp_fhb:.2f}"),
        ("lsi_tau_ds", f"{elig2['tau_e_double_star_exact_s']:.4f}"),
        ("lsi_j_clean", f"{elig2['j_clean_at_exact_opt']:.4f}"),
        ("lsi_s4_kp", f"{tfl['S4_rpe_homeostatic']['final']['kp_eff_restoring']:.4f}"),
        ("lsi_s5_kp", f"{tfl['S5_fast_stdp_20ms']['final']['kp_eff_restoring']:.4f}"),
        ("lsi_s2_kp", f"{tfl['S2_uncentered_hebbian']['final']['kp_eff_restoring']:.4f}"),
        ("lsi_sf_exch", f"{inf_alt['design_exchangeable_skewed']['methods']['sign_flip_holm']['fwer']:.4f}"),
        ("lsi_boot_t_n40", f"{inf_alt['asymmetric_weak_null_n40']['methods']['studentized_boot_t_holm']['fwer']:.4f}"),
        ("lsi_unboxed_drift", f"{bnd['constraint_enforced_bias_drift_unboxed']['max_r']:.4f}"),
        ("sf_gauss", f"{iq['symmetric_gaussian']['methods']['sign_flip_holm']['fwer']:.4f}"),
        ("sf_t3", f"{iq['symmetric_heavy_tail_t3']['methods']['sign_flip_holm']['fwer']:.4f}"),
        ("sf_beta", f"{iq['exchangeable_bounded_occupancy']['methods']['sign_flip_holm']['fwer']:.4f}"),
        ("r1_rms", f"{r1_nl['rms_r_sim']:.4f}"),
        ("r3_lin_max", f"{r3_nl['linear_unconstrained_max_r']:.2f}"),
        ("r2_e_mean", f"{v1_chk['R2_E_mean_hz']:.1f}"),
        ("r4_max", f"{v1_chk['R4_max_hz']:.1f}"),
        ("p1_count", f"{v1_chk['P1_pass_count']}/20"),
        ("n1_count", f"{v1_chk['N1_pass_count']}/20"),
        ("n_resting_files", str(v2_rest["n_files"])),
        ("js_canon", f"{disc['discrepancies']['jaxfne_canonical_vs_V1']['mean_js_divergence_bits']:.4f}"),
        ("js_suite2", f"{disc['discrepancies']['jaxfne_suite2_v1_vs_V1']['mean_js_divergence_bits']:.4f}"),
        ("tau_max", f"{stab['nominal_critical_delay_s']:.4f}"),
        ("spec_rad", f"{stab['nominal_spectral_radius']:.4f}"),
        ("tau_e_opt", f"{elig['optimal_tau_e_s']:.3f}"),
        ("lag_20ms", f"{100.0 * elig['lag_survival_at_20ms']:.2f}%"),
        ("lag_500ms", f"{100.0 * elig['lag_survival_at_500ms']:.2f}%"),
        ("mde_80", f"{stat['mde_80pct_power']:.3f}"),
        ("fwer_null", f"{stat['empirical_fwer_under_global_null']:.3f}"),
        ("dfix1", "D-FIX-1"),
        ("dfix2", "D-FIX-2"),
        ("dfix3", "D-FIX-3"),
        ("dfix4", "D-FIX-4"),
    ]
    for area in ("V1", "V4", "LIPd", "8Ad", "46d", "F2", "F7"):
        comp = tensor["areas"][area]["mmc5_area_neuronal_composition"]
        smd = tensor["areas"][area]["modules_4"]
        expected_tokens.append((f"{area}_E", f"{100.0 * comp['E']:.2f}%"))
        expected_tokens.append((f"{area}_CHC", f"{100.0 * comp['CHC']:.3f}%"))
        expected_tokens.append((f"{area}_S", f"{smd['S']['sst_over_pv_n1']:.3f}"))
        expected_tokens.append((f"{area}_D", f"{smd['D']['sst_over_pv_n1']:.3f}"))
        if smd["M"] is not None:
            expected_tokens.append((f"{area}_M", f"{smd['M']['sst_over_pv_n1']:.3f}"))

    autodamp = _load_json("results/fixation_boat/stage1_autonomous_damping_study_2025.json")
    if autodamp.get("seed_used") != 2025 or autodamp.get("held_out_seed_2026_touched"):
        errors.append("Autonomous damping JSON violates seed 2025 / held_out_seed_2026_touched.")
    if autodamp["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Autonomous damping JSON failed JIT bit-equivalence.")

    tsf = _load_json("results/fixation_boat/stage1_timescale_factorial_2025.json")
    if tsf.get("seed_used") != 2025 or tsf.get("held_out_seed_2026_touched"):
        errors.append("Timescale factorial JSON violates seed 2025 / held_out_seed_2026_touched.")
    if tsf["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Timescale factorial JSON failed JIT bit-equivalence.")

    ld = _load_json("results/fixation_boat/stage1_learning_dynamics_forensics_2025.json")
    if ld.get("seed_used") != 2025 or ld.get("held_out_seed_2026_touched"):
        errors.append("Learning dynamics JSON violates seed 2025 / held_out_seed_2026_touched.")
    if ld["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Learning dynamics JSON failed JIT bit-equivalence.")

    ls = _load_json("results/fixation_boat/stage1_learning_stability_study_2025.json")
    if ls.get("seed_used") != 2025 or ls.get("held_out_seed_2026_touched"):
        errors.append("Learning stability JSON violates seed 2025 / held_out_seed_2026_touched.")
    if ls["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Learning stability JSON failed JIT bit-equivalence.")

    pr = _load_json("results/fixation_boat/stage1_projection_and_reserve_audit_2025.json")
    if pr.get("seed_used") != 2025 or pr.get("held_out_seed_2026_touched"):
        errors.append("Projection/reserve JSON violates seed 2025 / held_out_seed_2026_touched.")
    if pr["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Projection/reserve JSON failed JIT bit-equivalence.")

    lr = _load_json("results/fixation_boat/stage1_lagged_reserve_audit_2025.json")
    if lr.get("seed_used") != 2025 or lr.get("held_out_seed_2026_touched"):
        errors.append("Lagged reserve JSON violates seed 2025 / held_out_seed_2026_touched.")

    dr = _load_json("results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json")
    if dr.get("seed_used") != 2025 or dr.get("held_out_seed_2026_touched"):
        errors.append("L2 deficit/rawvar JSON violates seed 2025 / held_out_seed_2026_touched.")
    if dr["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("L2 deficit/rawvar JSON failed JIT bit-equivalence.")

    gn = _load_json("results/fixation_boat/stage1_gain_noise_mechanism_2025.json")
    if gn.get("seed_used") != 2025 or gn.get("held_out_seed_2026_touched"):
        errors.append("Gain-noise JSON violates seed 2025 / held_out_seed_2026_touched.")
    if gn["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Gain-noise JSON failed JIT bit-equivalence.")

    hb = _load_json("results/fixation_boat/stage1_hmin_vs_bpred_and_normalizers_2025.json")
    if hb.get("seed_used") != 2025 or hb.get("held_out_seed_2026_touched"):
        errors.append("h_min vs B_pred JSON violates seed 2025 / held_out_seed_2026_touched.")

    tp = _load_json("results/fixation_boat/stage1_three_part_learning_study_2025.json")
    if tp.get("seed_used") != 2025 or tp.get("held_out_seed_2026_touched"):
        errors.append("Three-part learning JSON violates seed 2025 / held_out_seed_2026_touched.")
    if tp["jit_equivalence_check"]["max_spike_diff"] != 0:
        errors.append("Three-part learning JSON failed JIT bit-equivalence.")

    for label, token in expected_tokens:
        if token not in plain:
            errors.append(f"Missing/mismatched token for {label}: expected '{token}' in {tex_path.name}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Fixation v1 pre-execution manuscript candidate.")
    parser.add_argument(
        "--tex-path",
        type=Path,
        default=ROOT / "paper/_archive/jomission_fixation_v1/main.tex",
    )
    parser.add_argument(
        "--bib-path",
        type=Path,
        default=ROOT / "paper/_archive/jomission_fixation_v1/refs.bib",
    )
    args = parser.parse_args()
    errors = verify(args.tex_path, args.bib_path)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print("VERIFY_FIXATION_V1_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
