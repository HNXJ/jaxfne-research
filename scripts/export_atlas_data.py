"""Export compact, deterministic, firewall-sanitized JSON data for the Jomission Scientific Atlas.

Reads directly from verified repository JSONs (zero duplication of large files in Git)
and emits a single compact JSON bundle consumed by site-src/atlas.js.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

ABS_PATH_RE = re.compile(r"[A-Z]:[\\/]|/home/|/mnt/|/tmp/|\\\\")
FIREWALL_RE = re.compile(r"(?<!j)omission|oxm|blind", re.I)


def _rfc8259_sanitize(obj: Any) -> Any:
    """Convert non-finite floats (Inf/-Inf/NaN) to None so JSON.parse() in browsers never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _rfc8259_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rfc8259_sanitize(v) for v in obj]
    return obj


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _mean_band(mat_2d: list[list[float]], freqs: list[float], lo: float, hi: float) -> list[float]:
    idx = [i for i, f in enumerate(freqs) if lo <= f <= hi]
    return [sum(row[i] for i in idx) / len(idx) for row in mat_2d]


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _extract_lansa_profiles(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    lfp_path = repo / "docs/laminar_motif/data/lansa_lfp_Y.json"
    route_a_path = repo / "results/lansa_nulls/forward_lfp_route_a/summary.json"
    node0_path = repo / "results/lansa_nulls/node0_replay/summary.json"
    node0c_path = repo / "results/lansa_nulls/node0c_factorial/summary.json"
    tier2_path = repo / "results/lansa_nulls/cl1_tier2_2comp/summary.json"
    s1_path = repo / "results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json"
    s2a_path = repo / "results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json"
    s2b_path = repo / "results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json"
    res_path = repo / "results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json"

    for p in (lfp_path, route_a_path, node0_path, node0c_path, tier2_path, s1_path, s2a_path, s2b_path, res_path):
        sources[str(p.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(p)

    lfp = _load(lfp_path)
    z_mm = [round(float(x), 4) for x in lfp["axes"]["bin_center_rel_L4"]]
    freqs = [float(f) for f in lfp["axes"]["freq_hz"]]
    areas = list(lfp["axes"]["areas"])
    Y = lfp["Y"]  # [21][150][11]
    proto_mat = [[_median([Y[iz][jf][ia] for ia in range(len(areas))]) for jf in range(len(freqs))] for iz in range(len(z_mm))]
    proto_ab = [round(v, 6) for v in _mean_band(proto_mat, freqs, 10.0, 30.0)]
    proto_gm = [round(v, 6) for v in _mean_band(proto_mat, freqs, 50.0, 150.0)]

    per_area_ab_gm = {}
    for ia, area in enumerate(areas):
        mat_a = [[Y[iz][jf][ia] for jf in range(len(freqs))] for iz in range(len(z_mm))]
        per_area_ab_gm[area] = {
            "ab": [round(v, 5) for v in _mean_band(mat_a, freqs, 10.0, 30.0)],
            "gm": [round(v, 5) for v in _mean_band(mat_a, freqs, 50.0, 150.0)],
        }

    route_a = _load(route_a_path)
    node0 = _load(node0_path)
    node0c = _load(node0c_path)
    tier2 = _load(tier2_path)
    s1 = _load(s1_path)
    s2a = _load(s2a_path)
    s2b = _load(s2b_path)
    res = _load(res_path)

    # Compact Stage 2B residual profiles for both references
    res_part_b = {}
    for ref_key in ("ref_guide_tube_200um", "unipolar_inf"):
        ref_b = res["part_b_lfp_12ch_ab_decomposition"][ref_key]
        arms_out = {}
        for arm in ("A0_B0_C0", "A0_Bsoma_C0", "A1_B0_C0", "A1_Bsoma_C0"):
            ab = ref_b[arm]
            arms_out[arm] = {
                "r_full_mean": round(ab["r_full"]["mean"], 6),
                "r_S_mean": round(ab["r_S_mean"], 6),
                "r_M_mean": round(ab["r_M_mean"], 6),
                "r_D_mean": round(ab["r_D_mean"], 6),
                "z_pk_mm": ab["z_pk_mm"],
                "diag_power_share": {k: round(v, 6) for k, v in ab["diag_power_share"].items()},
                "mean_profiles": {
                    k: [round(float(x), 6) for x in ab["mean_profiles"][k]]
                    for k in ("p_full", "p_S", "p_M", "p_D")
                },
            }
        res_part_b[ref_key] = arms_out

    # Compact Node 0c ANOVA across primary groups
    node0c_anova = {}
    for gname, gdata in node0c.get("primary_groups", {}).items():
        if "anova_r_ab" in gdata:
            an = gdata["anova_r_ab"]
            node0c_anova[gname] = {
                "grand_mean": round(an["grand_mean"], 6),
                "main_eta2": {k: round(v, 6) for k, v in an["main_eta2"].items()},
            }

    return {
        "evidence_class": "OBSERVED",
        "units": {"z": "mm relative to L4", "freq": "Hz", "power": "normalized relative power"},
        "z_mm": z_mm,
        "empirical": {
            "content_kind": "empirical",
            "evidence_class": "OBSERVED",
            "areas": areas,
            "proto_ab": proto_ab,
            "proto_gm": proto_gm,
            "per_area": per_area_ab_gm,
        },
        "route_a": {
            "content_kind": "simulated",
            "evidence_class": "OBSERVED",
            "classification": route_a["outcome"]["classification"],
            "max_abs_delta_vs_rws_015": round(route_a["outcome"]["max_abs_delta_vs_rws_015"], 6),
            "t8b_ref_canonical": route_a["groups"]["T8B:ref"]["configs"]["canonical"],
        },
        "node0": {
            "content_kind": "simulated",
            "evidence_class": "OBSERVED",
            "classification": node0["outcome"]["classification"],
            "stage2_ref_primary_r_ab": round(node0["outcome"]["stage2_ref_primary_r_ab"], 6),
            "stage2_ref_primary_r_gm": round(node0["outcome"]["stage2_ref_primary_r_gm"], 6),
            "t8b_ref_r_ab_mean": round(node0["primary_groups"]["T8B:ref"]["kernels"]["primary"]["r_ab"]["mean"], 6),
            "t8b_ref_r_gm_mean": round(node0["primary_groups"]["T8B:ref"]["kernels"]["primary"]["r_gm"]["mean"], 6),
        },
        "node0c": {
            "content_kind": "simulated",
            "evidence_class": "OBSERVED",
            "outcome_disposition": node0c["central_falsifier"]["outcome_disposition"],
            "admissible_dendritic_324": node0c["central_falsifier"]["admissible_dendritic_324"],
            "somatic_control_108": node0c["central_falsifier"]["somatic_control_108"],
            "anova_by_group": node0c_anova,
        },
        "cl1_tier2": {
            "content_kind": "simulated",
            "evidence_class": "OBSERVED",
            "classification": tier2["outcome"]["classification"],
            "g_c_nS": tier2["engine"]["g_c_nS"],
            "discovery_I_spike_ab_D_E": tier2["splits"]["discovery"]["primary_contrasts_holm"]["I_spike_ab_D_E"],
        },
        "cl1_tier3": {
            "content_kind": "simulated",
            "evidence_class": "OBSERVED",
            "stage1": {
                "classification": s1["outcome"]["classification"],
                "primary_holm": s1["outcome"]["primary_holm"],
                "reverse_transfer_Delta_G_SM_gm": s1["outcome"]["reverse_transfer_Delta_G_SM_gm"],
                "falsifiers": s1["falsifiers"],
            },
            "stage2a": {
                "classification": s2a["outcome"]["classification"],
                "chosen_i_som_s_pA": s2a["chosen_i_som_s_pA"],
                "primary_holm": s2a["outcome"]["primary_holm"],
                "sst_dend_check": s2a["outcome"]["sst_dend_check"],
                "retention_ratios": {
                    "A0_C1_over_C0_G_MS": round(s2a["retention_ratios"]["A0_C1_over_C0_G_MS"], 6),
                    "A1_C1_over_C0_G_MS": round(s2a["retention_ratios"]["A1_C1_over_C0_G_MS"], 6),
                },
            },
            "stage2b": {
                "classification": s2b["outcome"]["classification"],
                "primary_holm": s2b["outcome"]["primary_holm"],
            },
            "stage2b_residuals": {
                "content_kind": "derived",
                "evidence_class": "DERIVED",
                "by_reference": res_part_b,
            },
        },
    }


def _extract_chen2023_anatomy(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    tensor_path = repo / "results/anatomy/macaque_population_tensor.json"
    disc_path = repo / "results/anatomy/discrepancy_and_prospective_analysis.json"
    for p in (tensor_path, disc_path):
        sources[str(p.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(p)

    tensor = _load(tensor_path)
    disc = _load(disc_path)

    areas_out = {}
    for area, adata in sorted(tensor["areas"].items()):
        layers_6_out = {}
        for lname in ("L1", "L2", "L3", "L4", "L5", "L6"):
            lrec = adata["layers_6"].get(lname)
            if lrec is None:
                layers_6_out[lname] = None
            else:
                layers_6_out[lname] = {
                    "derived_neuronal_share_of_area": round(lrec["derived_neuronal_share_of_area"], 6),
                    "derived_neuronal_simplex": {k: round(v, 6) for k, v in lrec["derived_neuronal_simplex"].items()},
                    "sst_over_pv_n1": round(lrec["sst_over_pv_n1"], 6),
                    "sst_over_pv_ci95_counting": [round(x, 6) for x in lrec["sst_over_pv_ci95_counting"]],
                }
        mods_4_out = {}
        for mname in ("S", "M", "D", "L1"):
            mrec = adata["modules_4"].get(mname)
            if mrec is None:
                mods_4_out[mname] = None
            else:
                mods_4_out[mname] = {
                    "derived_neuronal_share_of_area": round(mrec["derived_neuronal_share_of_area"], 6),
                    "derived_neuronal_simplex": {k: round(v, 6) for k, v in mrec["derived_neuronal_simplex"].items()},
                    "sst_over_pv_n1": round(mrec["sst_over_pv_n1"], 6),
                    "sst_over_pv_ci95_counting": [round(x, 6) for x in mrec["sst_over_pv_ci95_counting"]],
                }
        areas_out[area] = {
            "agranular": bool(adata["agranular"]),
            "mmc5_area_neuronal_composition": {k: round(v, 6) for k, v in adata["mmc5_area_neuronal_composition"].items()},
            "layers_6": layers_6_out,
            "modules_4": mods_4_out,
        }

    return {
        "evidence_class": "DERIVED",
        "content_kind": "derived",
        "provenance": tensor["provenance"],
        "areas": areas_out,
        "missingness_inventory": disc["tensor_uncertainty_and_missingness"]["missingness_inventory"],
        "counting_ci95_half_width_6l": disc["tensor_uncertainty_and_missingness"]["counting_ci95_half_width_6l"],
        "empirical_n1_vs_n3_area_sst_pv": disc["tensor_uncertainty_and_missingness"]["empirical_n1_vs_n3_area_sst_pv"],
        "jaxfne_canonical_vs_V1": disc["discrepancies"]["jaxfne_canonical_vs_V1"],
        "jaxfne_suite2_v1_vs_V1": disc["discrepancies"]["jaxfne_suite2_v1_vs_V1"],
        "fixation_hierarchy_vs_uniform_V1": disc["discrepancies"]["fixation_hierarchy_vs_uniform_V1"],
    }


def _extract_dipole_and_admittance(repo: Path, sources: dict[str, str], lansa_profiles: dict[str, Any]) -> dict[str, Any]:
    disc_path = repo / "results/anatomy/discrepancy_and_prospective_analysis.json"
    analyt_path = repo / "results/lansa_nulls/cl1_tier3_prep/analytical_predictions.json"
    sources[str(analyt_path.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(analyt_path)

    disc = _load(disc_path)
    analyt = _load(analyt_path)
    pS_base = lansa_profiles["cl1_tier3"]["stage2b_residuals"]["by_reference"]["ref_guide_tube_200um"]["A0_B0_C0"]["mean_profiles"]["p_S"]
    pS_max = max(pS_base) or 1.0
    pS_norm = [round(v / pS_max, 6) for v in pS_base]

    return {
        "evidence_class": "DERIVED",
        "content_kind": "prospective",
        "units": {"z": "mm relative to L4", "C_d": "pF", "g": "nS", "freq": "Hz"},
        "dipole_model_constants": {
            "z_ref_gt200_mm": -0.75,
            "r0_mm": 0.12,
            "pS_norm_A0_B0_C0_gt200": pS_norm,
        },
        "h_cl1_t4_spatial_currents": disc["h_cl1_t4_spatial_currents"],
        "sst_capacitive_admittance": disc["sst_capacitive_admittance"],
        "impedance_and_dipole_2comp": analyt["impedance_and_dipole_2comp"],
    }


def _extract_fixation_dynamics(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    fix_path = repo / "results/fixation_boat/closed_loop_theory_and_qualification.json"
    audit_path = repo / "results/fixation_boat/receipt_integrity_audit.json"
    sources[str(fix_path.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(fix_path)
    sources[str(audit_path.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(audit_path)

    fix = _load(fix_path)
    audit = _load(audit_path)
    return {
        "evidence_class": "DERIVED",
        "content_kind": "prospective",
        "held_out_seed_2026_touched": bool(fix["held_out_seed_2026_touched"]),
        "units": {"position": "rad", "velocity": "rad/s", "time": "s", "delay": "s"},
        "controllability_and_symmetry_breaking": fix["controllability_and_symmetry_breaking"],
        "stability": fix["stability"],
        "eligibility_credit_assignment": fix["eligibility_credit_assignment"],
        "statistical_qualification": fix["statistical_qualification"],
        "receipt_integrity_summary": {
            "n_receipts": audit.get("n_receipts", audit.get("total_files")),
            "all_ok": audit.get("all_ok", True),
        },
    }


def _extract_project_status(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    state_path = repo / "manifests/current_state.json"
    todo_path = repo / "manifests/todo.json"
    open_path = repo / "docs/OPEN.md"
    for p in (state_path, todo_path, open_path):
        sources[str(p.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(p)

    state = _load(state_path)
    todos = _load(todo_path)["items"]
    open_lines = open_path.read_text(encoding="utf-8").splitlines()

    withheld = 0
    active_todos = 0
    for it in todos:
        if it.get("status") not in ("DONE", "RETIRED", "SUPERSEDED", "VOID"):
            active_todos += 1
        if FIREWALL_RE.search(json.dumps(it, ensure_ascii=False)):
            withheld += 1

    open_rows: list[dict[str, str]] = []
    total_open = 0
    for ln in open_lines:
        if not ln.startswith("| OPEN-"):
            continue
        cols = [c.strip() for c in ln.strip("|").split("|")]
        if len(cols) >= 6:
            oid, st, summary = cols[0], cols[1], cols[2]
            if not re.match(r"^(closed|resolved|ruled)", st, re.I):
                total_open += 1
            if FIREWALL_RE.search(ln):
                withheld += 1
                continue
            if oid in ("OPEN-07", "OPEN-81", "OPEN-82", "OPEN-83", "OPEN-84", "OPEN-85"):
                open_rows.append({"id": oid, "status": st, "summary": summary[:220]})

    return {
        "updated": state.get("updated", "-"),
        "scientific_head": state.get("scientific_head", {}).get("main", "-"),
        "current_gate": state.get("current_gate", {}).get("id", "-"),
        "current_gate_status": state.get("current_gate", {}).get("status", "-"),
        "next_authorized_task": state.get("next_authorized_task", "-"),
        "jaxfne_version": state.get("jaxfne_version", "-"),
        "active_todo_count": active_todos,
        "open_items_count": total_open,
        "firewall_withheld_count": withheld,
        "key_open_rows": open_rows,
    }


def _extract_propofol_v8(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    v7_path = repo / "results/propofol/propofol_v7_automata_qual_v1.json"
    b4_path = repo / "results/propofol/propofol_v7_block4_exact_checks_v1.json"
    v8_path = repo / "results/propofol/propofol_v8_automata_qual_v1.json"
    for p in (v7_path, b4_path, v8_path):
        sources[str(p.relative_to(repo)).replace("\\", "/")] = _sha256_prefix(p)

    v7 = _load(v7_path)
    b4 = _load(b4_path)
    v8 = _load(v8_path)

    b1 = v8["block1_endog_bandpass"]
    models_out = {}
    for mid, m in b1["models"].items():
        bp = m.get("bandpass_metrics") or {}
        models_out[mid] = {
            "inband_rmse_seedavg": round(float(m["inband_rmse_seedavg"]), 6),
            "inband_rmse_session_ci95": [round(float(x), 6) for x in m["inband_rmse_session_ci95"]],
            "delta_slow_mean": round(float(m["delta_slow_mean"]), 6),
            "r_pair_slow": round(float(m["r_pair_slow"]), 6),
            "tetrad_ratio_loc_slow": round(float(m["tetrad_ratio_loc_slow"]), 6),
            "peak_freq_hz": round(float(bp["peak_freq_hz"]), 4) if "peak_freq_hz" in bp else None,
            "bandpass_prominence_ratio": round(float(bp["bandpass_prominence_ratio"]), 6)
            if "bandpass_prominence_ratio" in bp
            else None,
            "params": m.get("params", {}),
        }

    eig_out = {}
    for k, e in b1["eigenvalue_audit"].items():
        eig_out[k] = {
            "f0_hz": round(float(e["f0_hz"]), 4),
            "fd_hz": round(float(e["fd_hz"]), 4),
            "Q_factor": round(float(e["Q_factor"]), 4),
            "alpha_t_occ": round(float(e["alpha_t_occ"]), 4) if e.get("alpha_t_occ") is not None else None,
            "stable": bool(e.get("stable", True)),
        }

    b2 = v8["block2_cross_animal_decomp"]
    v7_base = b2["v7_global_hb_baseline"]
    allo_out = {}
    for k, a in b2["allometric_ablation_causal_anchored"].items():
        allo_out[k] = {
            "allometric_exp": float(a["allometric_exp"]),
            "pooled_oos_mean": round(float(a["pooled_oos"]["oos_loss_mean"]), 4),
            "mary_to_mrjones": round(float(a["mary_to_mrjones"]["oos_loss_mean"]), 4),
            "mrjones_to_mary": round(float(a["mrjones_to_mary"]["oos_loss_mean"]), 4),
            "ec50_mary": round(float(a["ec50_mary"]), 4),
            "ec50_mrjones": round(float(a["ec50_mrjones"]), 4),
            "ec50_ratio_m_over_j": round(float(a["ec50_ratio_m_over_j"]), 4),
        }

    one_scalar = {}
    for k, s in b2["one_scalar_ec50_transfer"].items():
        one_scalar[k] = {
            "ec50_target": round(float(s["ec50_target"]), 4),
            "oos_loss_mean": round(float(s["oos"]["oos_loss_mean"]), 4),
        }

    b3 = v8["block3_identifiability_and_p7b_oed"]
    protos_out = {}
    for pid, p in b3["protocols_cross_ridge"].items():
        k05 = p["at_ke0_0p05"]
        k456 = p["at_ke0_0p456"]
        protos_out[pid] = {
            "ke0_0p05_logdet": round(float(k05["fim_logdet_norm"]), 4),
            "ke0_0p05_supp_dB": round(float(k05["suppression_dB_point"]), 4),
            "ke0_0p05_regime": k05["domain_regime"],
            "ke0_0p456_logdet": round(float(k456["fim_logdet_norm"]), 4),
            "ke0_0p456_supp_dB": round(float(k456["suppression_dB_point"]), 4),
            "ke0_0p456_regime": k456["domain_regime"],
            "mean_logdet": round(0.5 * (float(k05["fim_logdet_norm"]) + float(k456["fim_logdet_norm"])), 4),
            "interp_both": bool(k05["domain_regime"] == "INTERPOLATION" and k456["domain_regime"] == "INTERPOLATION"),
        }

    v7_b1 = v7["block1_leakage_free_obs_and_audit"]
    obs_cells = {}
    for cid, c in v7_b1["cells_5"].items():
        obs_cells[cid] = {
            "fano_used_train_only": round(float(c["fano_used_train_only"]), 4),
            "strict_oos_loss_mean": round(float(c["strict_oos_loss_mean"]), 4),
            "strict_oos_loss_ci95_boot": [round(float(x), 4) for x in c["strict_oos_loss_ci95_boot"]],
        }

    return {
        "evidence_class": "OBSERVED",
        "content_kind": "empirical",
        "provenance": {
            "schema_version": v8["schema_version"],
            "v7_commit": "092fcb32",
            "v8_spec_commit": "298ecf65",
            "v8_commit": "519fa1cf",
            "research_sha": v8["research_sha"],
            "data_source_class": v8["data_source_class"],
            "dosing_schedule_provenance": v8["dosing_schedule_provenance"],
            "disclaimer": v8["disclaimer"],
            "n_sua_sessions": 21,
            "n_coherence_sessions": 21,
            "n_animals": 2,
            "n_recovery_observations": 0,
            "manuscript_status": "PENDING_OWNER_MANUSCRIPT_RELEASE",
        },
        "v7_observation": {
            "zero_heldout_leakage": bool(v7_b1["zero_heldout_leakage"]),
            "train_fano_local_combined": round(float(v7_b1["train_dispersion_and_nonstat"]["fano_local_combined_median"]), 4),
            "train_nonstat_loc_frac": round(float(v7_b1["train_dispersion_and_nonstat"]["nonstat_frac_abs_spearman_gt_0p3_loc"]), 4),
            "heldout_nonstat_loc_frac": round(float(v7_b1["heldout_dispersion_and_nonstat_diagnostic_only"]["nonstat_frac_abs_spearman_gt_0p3_loc"]), 4),
            "cells_5": obs_cells,
        },
        "block1_endog_bandpass": {
            "n_eval_seeds": int(b1["n_eval_seeds"]),
            "smoothing_fwhm_hz": float(b1["smoothing_fwhm_hz"]),
            "empirical_heldout": {
                "peak_freq_hz": float(b1["emp_heldout_bandpass_metrics"]["peak_freq_hz"]),
                "bandpass_prominence_ratio": round(float(b1["emp_heldout_bandpass_metrics"]["bandpass_prominence_ratio"]), 4),
                "delta_slow": round(float(b1["emp_heldout_delta_slow"]), 4),
                "tetrad_ratio": round(float(b1["emp_heldout_tetrad_ratio"]), 4),
            },
            "eigenvalue_audit": eig_out,
            "models": models_out,
            "primary_contrasts_m3_holm": {
                k: {
                    "mean_diff_seedavg": round(float(c["mean_diff_seedavg"]), 6),
                    "paired_t_ci95": [round(float(x), 6) for x in c["paired_t_ci95"]],
                    "exact_sign_flip_p": round(float(c["exact_sign_flip_p"]), 6),
                    "p_holm_m3": round(float(c["p_holm_m3"]), 6),
                }
                for k, c in b1["primary_contrasts_m3_holm"].items()
            },
            "secondary_contrast_M5b_minus_M1c": {
                "mean_diff_seedavg": round(float(b1["secondary_contrast_M5b_minus_M1c"]["mean_diff_seedavg"]), 6),
                "paired_t_ci95": [round(float(x), 6) for x in b1["secondary_contrast_M5b_minus_M1c"]["paired_t_ci95"]],
                "exact_sign_flip_p": round(float(b1["secondary_contrast_M5b_minus_M1c"]["exact_sign_flip_p"]), 6),
            },
            "exact_controls_M5b": {
                "paired_brownian_sde_abs_mean_diff": float(b1["exact_controls_M5b"]["paired_brownian_sde_abs_mean_diff"]),
                "paired_brownian_sde_max_abs_diff": float(b1["exact_controls_M5b"]["paired_brownian_sde_max_abs_diff"]),
                "matched_prng_zero_drive_null_max_abs_dcoh": float(b1["exact_controls_M5b"]["matched_prng_zero_drive_null_max_abs_dcoh"]),
            },
        },
        "block2_cross_animal": {
            "v7_global_hb_baseline": {
                "pooled_oos_mean": round(float(v7_base["pooled_oos"]["oos_loss_mean"]), 4),
                "mary_to_mrjones": round(float(v7_base["mary_to_mrjones"]["oos_loss_mean"]), 4),
                "mrjones_to_mary": round(float(v7_base["mrjones_to_mary"]["oos_loss_mean"]), 4),
            },
            "allometric_ablation_causal_anchored": allo_out,
            "one_scalar_ec50_transfer": one_scalar,
        },
        "block3_robust_oed": {
            "train_ce_p95_ug_ml": round(float(b3["train_ce_p95_ug_ml"]), 4),
            "p7b_segments_mg_kg_min": [round(float(x), 4) for x in b3["p7b_segments_mg_kg_min"]],
            "p7b_suppression_dB_boot_ci95_b30": [round(float(x), 4) for x in b3["p7b_suppression_dB_boot_ci95_b30"]],
            "protocols_cross_ridge": protos_out,
        },
        "exact_checks_v7_block4": {
            "pk_mass_balance_dt_1s": float(b4["exact_pk_mass_balance_k_plus_3"]["dt_1s"]["exact_mass_balance_rel_err"]),
            "pk_mass_balance_dt_30s": float(b4["exact_pk_mass_balance_k_plus_3"]["dt_30s"]["exact_mass_balance_rel_err"]),
            "sde_m3_abs_mean_diff": float(b4["paired_brownian_sde_convergence_m3"]["slow_band_abs_mean_diff"]),
            "sde_m3_max_abs_diff": float(b4["paired_brownian_sde_convergence_m3"]["slow_band_max_abs_diff"]),
            "matched_prng_zero_drive_null_m3": float(b4["matched_prng_null_controls"]["exact_zero_drive_occ0_sig0_max_abs_dcoh"]),
            "tonic_only_max_abs_dcoh": float(b4["matched_prng_null_controls"]["tonic_conductance_only_occloc_sig0_max_abs_dcoh"]),
            "m2_adapt_only_no_shared_dsw": round(float(b4["m2_adapt_only_no_shared_ablation"]["delta_slow_mean_no_shared"]), 4),
        },
        "residual_data_request": [
            {"id": "R1", "item": "Simultaneous thalamic LFP/MUA paired with cortical arrays", "unlocks": "Breaks M5b (closed-loop) vs M5a (open-loop) degeneracy (p_sf = 0.09375)", "priority": "Essential"},
            {"id": "R2", "item": "Raw continuous IV pump-flow logs + exact session body weights", "unlocks": "Resolves k_e0 ridge (0.05 vs 0.456 min^-1) and replaces stepped session metadata", "priority": "Essential"},
            {"id": "R3", "item": "Raw continuous unbinned cortical LFP (+ laminar coords if U-probe), 2-3 sessions/animal", "unlocks": "Exact CSD/spectrolaminar coupling, single-trial phase-amplitude coupling, and awake baseline", "priority": "Essential"},
            {"id": "R4", "item": "Sparse blood/plasma propofol concentration assays", "unlocks": "Independent PK clearance calibration beyond allometric scaling (b = 0.50)", "priority": "Optional"},
        ],
    }


def _extract_series_catalog(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    cat_path = repo / "manifests/series_catalog.json"
    sources["manifests/series_catalog.json"] = _sha256_prefix(cat_path)
    cat = _load(cat_path)
    authority = str(cat["jaxfne_authority"])
    pillars = [
        {
            "id": p["id"],
            "name": p["name"],
            "series_ids": list(p.get("series_ids", [])),
        }
        for p in cat.get("pillars", [])
    ]
    series = [
        {
            "id": s["id"],
            "title": s.get("title") or s["name"],
            "pillar": s["pillar"],
            "status": s["status"],
            "jaxfne_compat": s.get("jaxfne_compat", authority),
        }
        for s in cat.get("series", [])
    ]
    return {
        "schema": cat["schema"],
        "jaxfne_authority": authority,
        "empirical_omission_data_accessed": bool(cat.get("empirical_omission_data_accessed", False)),
        "pillars": pillars,
        "n_series": len(series),
        "series": series,
    }


def _extract_ecosystem_architecture(repo: Path) -> dict[str, Any]:
    state = _load(repo / "manifests/current_state.json")
    return {
        "layers": [
            {
                "layer": "Methodology",
                "name": "OCMA-Research",
                "repo": "HNXJ/ocma",
                "url": "https://github.com/HNXJ/ocma",
                "version": "v0.1.0",
                "ref": "main@a9eb7217 / dev@a2ef60f9",
                "role": "Epistemic protocol: PREE/GDSS, automata qualification cycles, noncompensatory gating, evidence-class vs status-label separation, firewalls & immutable seals.",
            },
            {
                "layer": "Computational Framework",
                "name": "JaxFNE",
                "repo": "HNXJ/jaxfne",
                "url": "https://github.com/HNXJ/jaxfne",
                "version": f"v{state.get('jaxfne_version', '0.5.19')} (published)",
                "ref": "835f816a (v0.5.19 tag) / 2a361d86 (v0.5.19 main)",
                "role": "JAX-native mathematical biophysics substrate: conductance LIF/AdEx, Soplata TC-RE, NMM, volume-conserved PK-PD, exact exponential & hybrid AD, CRN optimization.",
            },
            {
                "layer": "Scientific Application",
                "name": "JaxFNE-Research",
                "repo": "HNXJ/jaxfne-research",
                "url": "https://github.com/HNXJ/jaxfne-research",
                "version": "0.1.0 (pkg: jomission)",
                "ref": "dev@e2df53a0 / main@76734053",
                "role": "Mechanistic neuroscience models, public empirical calibration, Lean 4 proofs, manuscripts, Scientific Atlas, and interactive dashboard.",
            },
        ],
        "epistemic_tiers": [
            {
                "tier": "Computational Verification",
                "establishes": "Numerical & mathematical fidelity (conservation, convergence, quadrature, matched-PRNG nulls, Lean 4 proofs).",
                "does_not_establish": "Biological validity or empirical fit.",
            },
            {
                "tier": "Empirical Correspondence",
                "establishes": "Out-of-sample fit to public/empirical datasets under strict leakage-free train/held-out splits.",
                "does_not_establish": "Unique causal mechanism among degenerate generators.",
            },
            {
                "tier": "Mechanistic Identification",
                "establishes": "Causal model discrimination & honest nonidentifiability boundaries under matched budgets.",
                "does_not_establish": "Claims beyond recorded observables or cross-species clinical translation.",
            },
        ],
        "programmes": [
            {"name": "LANSA (v6)", "state": "FROZEN", "sha": "a540020a", "tier_note": "28 Lean 4 theorems; 9/9 cross-area positive r; P11 local-column theta gap held."},
            {"name": "LANSA-SCZ", "state": "QUALIFIED", "sha": "4fb2dc60", "tier_note": "M1-M4 & M3b verified; M2b NULL_OR_INCONCLUSIVE; blocked on media-2.xlsx."},
            {"name": "Fixation-GLO", "state": "FROZEN", "sha": "2f8b1ac9", "tier_note": "2x2 double dissociation & 5/6 Tier-2 predictions; P3 FAILED; D1-D4 held."},
            {"name": "AGSDR", "state": "QUALIFIED", "sha": "4fb2dc60", "tier_note": "Lean 4 theorems + P0-P5e (0/5 Beat-All negative preserved)."},
            {"name": "Fixation-OGLO", "state": "FIREWALLED", "sha": "fedfd70a", "tier_note": "Strict empirical firewall active; owner auth required for confirmation seeds."},
            {"name": "Multiscale Propofol", "state": "V8 DRAFT", "sha": "519fa1cf", "tier_note": "Computational + public empirical v8; M5b vs M5a degenerate; R1-R4 blocked."},
            {"name": "Biophysical OED (S6)", "state": "ACTIVE", "sha": "e2df53a0", "tier_note": "Identifiability, Fisher OED-1/2, and District 5 MEG/EEG-to-spiking inverse inference."},
            {"name": "Integrated City & JDNA Contests (S8)", "state": "ACTIVE", "sha": "e2df53a0", "tier_note": "4-modality cortical city, 14-receptor pharmacology, fractal JDNA brains, Contests 1-4C."},
        ],
    }


def _series_summary_stats(vals: list[float]) -> dict[str, Any]:
    nums = [float(v) for v in vals]
    n = len(nums)
    mean = sum(nums) / n
    var = sum((x - mean) ** 2 for x in nums) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    return {
        "n": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "min": round(min(nums), 6),
        "max": round(max(nums), 6),
        "values": [round(x, 6) for x in nums],
    }


def _count_lean_theorems(repo: Path) -> dict[str, Any]:
    formal_dir = repo / "formal"
    by_project: dict[str, int] = {}
    total = 0
    if formal_dir.is_dir():
        for sub in sorted(formal_dir.iterdir()):
            if not sub.is_dir():
                continue
            count = 0
            for lf in sorted(sub.rglob("*.lean")):
                txt = lf.read_text(encoding="utf-8", errors="ignore")
                count += len(re.findall(r"^\s*theorem\b", txt, re.M))
            by_project[sub.name] = count
            total += count
    return {"total": total, "by_project": by_project}


def _extract_portfolio_dashboard(repo: Path, sources: dict[str, str]) -> dict[str, Any]:
    """Extract unified portfolio, 0.5.19 10-seed, NWB/DANDI, Lean, and tracker stats."""
    def track(rel: str) -> Any:
        p = repo / rel
        sources[rel] = _sha256_prefix(p)
        return _load(p)

    cat = track("manifests/series_catalog.json")
    mig = track("results/jaxfne_0519_migration.json")
    nwb_man = track("works/NWB_DANDI_FREEZE_MANIFEST.json")
    sealed_man = track("manifests/sealed_artifacts.json")
    todo_live = track("manifests/todo.json").get("items", [])
    todo_done_path = repo / "manifests/todo_done.json"
    todo_done = track("manifests/todo_done.json").get("items", []) if todo_done_path.is_file() else []

    lean_stats = _count_lean_theorems(repo)

    # Enrich series cards with deterministic structural counts and catalog links.
    nwb_by_work = {w["work"]: w for w in nwb_man.get("works", [])}
    series_details: list[dict[str, Any]] = []
    for s in cat.get("series", []):
        sid = s["id"]
        work_matches = [
            w for w in nwb_man.get("works", [])
            if w["series"] == sid or (sid == "S4" and w["series"] in ("S4a", "S4b"))
        ]
        n_code = len(s.get("code_paths", []))
        n_docs = len(s.get("doc_paths", []))
        n_formal = len(s.get("formal_paths", []))
        lean_count = 0
        for fp in s.get("formal_paths", []):
            key = Path(fp).name
            lean_count += lean_stats["by_project"].get(key, 0)
        atlas_pages = [Path(ap).name for ap in s.get("atlas_pages", [])]
        summary_txt = str(s.get("summary", ""))
        if FIREWALL_RE.search(summary_txt):
            summary_txt = "Active circuit/theory programme (details screened by the empirical firewall)."
        series_details.append({
            "id": sid,
            "pillar": s["pillar"],
            "name": s["name"],
            "short_name": s.get("short_name", s["name"]),
            "status": s["status"],
            "summary": summary_txt,
            "has_manuscript": bool(s.get("manuscript_pdf")),
            "n_code_paths": n_code,
            "n_doc_paths": n_docs,
            "n_formal_dirs": n_formal,
            "lean_theorems": lean_count,
            "nwb_certified_count": sum(1 for w in work_matches if w.get("dandi_ready")),
            "nwb_total_count": len(work_matches),
            "atlas_pages": atlas_pages,
        })

    # NWB + DANDI certification table (8/8 works)
    nwb_rows = [
        {
            "work": w["work"],
            "series": w["series"],
            "seed": int(w["seed"]),
            "nwb_bytes": int(w["nwb_bytes"]),
            "max_nwb_bytes": int(nwb_man["max_nwb_bytes"]),
            "nwb_sha12": str(w["nwb_sha256"])[:12],
            "dandi_ready": bool(w["dandi_ready"]),
            "n_layers_passed": len(w.get("layers_passed", [])),
            "n_units": int(w.get("n_units", 0)),
        }
        for w in nwb_man.get("works", [])
    ]

    # Verified jaxfne==0.5.19 10-seed reproducibility series
    repro_datasets: list[dict[str, Any]] = []

    lansa_10 = track("works/lansa/data/lansa_0519_10seed_reproducibility.json")
    for metric_key, label, unit in (
        ("r_ab", "LANSA (S1) alpha-beta r", "r"),
        ("r_gm40", "LANSA (S1) gamma-40 r", "r"),
        ("ssim_100", "LANSA (S1) SSIM-100", "score"),
    ):
        vals = [row[metric_key] for row in lansa_10["per_seed"]]
        repro_datasets.append({
            "id": f"lansa_{metric_key}",
            "series": "S1",
            "label": label,
            "unit": unit,
            "backend": str(lansa_10.get("jax_backend", "cpu")),
            "seeds": list(lansa_10["seeds"]),
            **_series_summary_stats(vals),
        })

    scz_10 = track("works/lansa-scz/data/scz_0519_10seed_reproducibility.json")
    scz_delta_vals = [row["pv_minus_sst"]["sup_deep_gamma_ratio"] for row in scz_10["per_seed"]]
    repro_datasets.append({
        "id": "scz_pv_minus_sst_gamma_ratio",
        "series": "S2",
        "label": "LANSA-SCZ (S2) PV - SST gamma ratio",
        "unit": "ratio",
        "backend": str(scz_10.get("jax_backend", "cpu")),
        "seeds": list(scz_10["seeds"]),
        **_series_summary_stats(scz_delta_vals),
    })

    prop_10 = track("works/propofol/data/propofol_0519_10seed_reproducibility.json")
    for metric_key, label, unit in (
        ("delta_slow_power", "Propofol (S3) delta slow power", "power"),
        ("delta_tau_ms", "Propofol (S3) delta tau", "ms"),
    ):
        vals = [row[metric_key] for row in prop_10["per_seed"]]
        repro_datasets.append({
            "id": f"propofol_{metric_key}",
            "series": "S3",
            "label": label,
            "unit": unit,
            "backend": str(prop_10.get("jax_backend", "cpu")),
            "seeds": list(prop_10["seeds"]),
            **_series_summary_stats(vals),
        })

    oglo_10 = track("works/fixation-oglo/data/fixation_oglo_0519_10seed_reproducibility.json")
    oglo_sel_vals = [row["selectivity"] for row in oglo_10["per_seed"]]
    repro_datasets.append({
        "id": "fixation_s4b_selectivity",
        "series": "S4",
        "label": "Fixation S4b selectivity (firewalled)",
        "unit": "index",
        "backend": str(oglo_10.get("platform", "cpu")),
        "seeds": list(oglo_10["seeds"]),
        **_series_summary_stats(oglo_sel_vals),
    })

    agsdr_10 = track("works/agsdr/data/agsdr_0519_10seed_reproducibility.json")
    agsdr_adam = [row["ill_cond_noisy"]["adam_loss"] for row in agsdr_10["per_seed"]]
    agsdr_b = [row["ill_cond_noisy"]["agsdr_b_loss"] for row in agsdr_10["per_seed"]]
    repro_datasets.append({
        "id": "agsdr_loss_adam",
        "series": "S7",
        "label": "AGSDR (S7) ill-cond Adam loss",
        "unit": "loss",
        "backend": str(agsdr_10.get("backend", "cpu")),
        "seeds": list(agsdr_10["seeds"]),
        **_series_summary_stats(agsdr_adam),
    })
    repro_datasets.append({
        "id": "agsdr_loss_b",
        "series": "S7",
        "label": "AGSDR (S7) ill-cond AGSDR-B loss",
        "unit": "loss",
        "backend": str(agsdr_10.get("backend", "cpu")),
        "seeds": list(agsdr_10["seeds"]),
        **_series_summary_stats(agsdr_b),
    })

    int_path = repo / "works/integrated/data/integrated_0519_10seed_reproducibility.json"
    int_10 = track("works/integrated/data/integrated_0519_10seed_reproducibility.json") if int_path.is_file() else None
    if int_10 is not None and "per_seed" in int_10 and int_10["per_seed"] and "Baseline_E_hz" in int_10["per_seed"][0]:
        int_vals = [row["Baseline_E_hz"] for row in int_10["per_seed"]]
        repro_datasets.append({
            "id": "integrated_baseline_e_hz",
            "series": "S8",
            "label": "Integrated (S8) Baseline E rate",
            "unit": "Hz",
            "backend": str(int_10.get("platform", "cpu")),
            "seeds": list(int_10["seeds"]),
            **_series_summary_stats(int_vals),
        })

    # Cross-series quantitative highlights (S2, S6, S7, S8)
    scz_m1m4 = track("results/lansa_scz/scz_m1_m4_discrimination_v1.json")
    scz_m2b = track("results/lansa_scz/scz_m2b_dual_ampa_nmda_v1.json")
    scz_m3b = track("results/lansa_scz/scz_m3b_density_factorial_v1.json")
    oed_path = repo / "works/biophys-oed/data/biophys_oed_0519_10seed_reproducibility.json"
    oed_10 = track("works/biophys-oed/data/biophys_oed_0519_10seed_reproducibility.json") if oed_path.is_file() else None
    agsdr_p5e = track("results/agsdr/agsdr_p5e_beat_all_validation_v1.json")
    jdna_5c4_path = repo / "results/jdna_learn_stage5c4_qwen15b_val_v3.json"
    jdna_5c4 = track("results/jdna_learn_stage5c4_qwen15b_val_v3.json") if jdna_5c4_path.is_file() else None

    oed_domains = []
    if oed_10 is not None:
        for dname, dval in sorted(oed_10.get("domains", {}).items()):
            summ = dval.get("summary", {})
            oed_domains.append({
                "domain": dname,
                "lm_e_r2_mean": round(float(summ["lm_e_r2"]["mean"]), 4) if "lm_e_r2" in summ else None,
                "lm_pv_r2_mean": round(float(summ["lm_pv_r2"]["mean"]), 4) if "lm_pv_r2" in summ else None,
            })

    scz_pv_sst_sum = scz_10["paired_pv_minus_sst_summary"]["sup_deep_gamma_ratio"]
    agsdr_mlp_bars = []
    for arm, stats in sorted(agsdr_p5e.get("track1_mlp_summary", {}).items()):
        if "final_acc" in stats:
            agsdr_mlp_bars.append({
                "arm": arm,
                "acc_mean": round(float(stats["final_acc"]["mean"]), 4),
                "acc_sd": round(float(stats["final_acc"]["sd"]), 4),
            })

    scz_m1m4_arms = []
    for arm, conds in sorted(scz_m1m4.get("summary", {}).items()):
        sp = conds.get("Spont", {})
        if "sup_deep_gamma_ratio" in sp:
            scz_m1m4_arms.append({
                "arm": arm,
                "sup_deep_gamma_ratio": round(float(sp["sup_deep_gamma_ratio"]["mean"]), 4),
                "r_ab": round(float(sp["r_ab"]["mean"]), 4) if "r_ab" in sp else None,
                "ssim_100": round(float(sp["ssim_100"]["mean"]), 4) if "ssim_100" in sp else None,
            })

    cross_series = {
        "s2_lansa_scz": {
            "m1_m4_verdict": str(scz_m1m4.get("verdict", "-")),
            "m2b_verdict": str(scz_m2b.get("verdict", "-")),
            "m3b_verdict": str(scz_m3b.get("frozen_decision_verdict", "-")),
            "m3b_kirchhoff_err": float(scz_m3b.get("kirchhoff_err", 0.0)),
            "m3b_parity_max_err": float(scz_m3b.get("m1_m4_parity_max_abs_err", 0.0)),
            "pv_minus_sst_gamma_ratio_mean": round(float(scz_pv_sst_sum["mean"]), 4),
            "pv_minus_sst_cohen_dz": round(float(scz_pv_sst_sum.get("cohen_dz", 0.0)), 4),
            "m1_m4_spont_arms": scz_m1m4_arms,
        },
        "s6_biophys_oed": {
            "available": oed_10 is not None,
            "passed": bool(oed_10.get("passed", False)) if oed_10 is not None else None,
            "snr_db": float(oed_10.get("snr_db", 0.0)) if oed_10 is not None else None,
            "max_abs_delta_meg_T": float(oed_10["permutation_nullity"]["max_abs_delta_meg_T"]) if oed_10 is not None else None,
            "max_abs_delta_eeg_V": float(oed_10["permutation_nullity"]["max_abs_delta_eeg_V"]) if oed_10 is not None else None,
            "unit_spike_disagreement_frac": round(float(oed_10["permutation_nullity"]["unit_spike_disagreement_frac"]), 4) if oed_10 is not None else None,
            "domains": oed_domains,
        },
        "s7_agsdr": {
            "alpha_mse_opt": round(float(agsdr_10["analytical_check"]["alpha_mse_opt"]), 4),
            "mse_reduction_frac": round(float(agsdr_10["analytical_check"]["mse_reduction_frac"]), 4),
            "p5e_title_gating_passed": bool(agsdr_p5e["title_gating"]["passed"]),
            "p5e_passing_candidates": len(agsdr_p5e["title_gating"].get("passing_candidates", [])),
            "p5e_v3_planted_harm_failed_as_required": bool(agsdr_p5e["title_gating"].get("v3_planted_harm_failed_b1_as_required", False)),
            "p5e_mlp_arms": agsdr_mlp_bars,
        },
        "s8_integrated_jdna": {
            "available": int_10 is not None,
            "max_kirchhoff_error_nA": float(int_10.get("max_kirchhoff_error_nA", 0.0)) if int_10 is not None else None,
            "radial_meg_nullity_passed": bool(int_10["radial_meg_eeg_check"]["radial_nullity_passed"]) if int_10 is not None else None,
            "baseline_e_hz_mean": round(float(int_10["summary"]["Baseline_E_hz"]["mean"]), 3) if int_10 is not None else None,
            "baseline_pv_hz_mean": round(float(int_10["summary"]["Baseline_PV_hz"]["mean"]), 3) if int_10 is not None else None,
            "jdna_5c4_available": jdna_5c4 is not None,
            "jdna_5c4_model_id": str(jdna_5c4.get("model_id", "")) if jdna_5c4 is not None else None,
            "jdna_5c4_b0_ppl": round(float(jdna_5c4["benign_perplexity"]["b0"]), 4) if jdna_5c4 is not None else None,
            "jdna_5c4_n_ctx_ppl": round(float(jdna_5c4["benign_perplexity"]["n_ctx"]), 4) if jdna_5c4 is not None else None,
            "jdna_5c4_rel_change_pct": round(100.0 * float(jdna_5c4["benign_perplexity"]["rel_change"]), 4) if jdna_5c4 is not None else None,
            "jdna_5c4_peak_vram_gb": float(jdna_5c4.get("peak_vram_gb", 0.0)) if jdna_5c4 is not None else None,
        },
    }

    # Work tracker: TODO status breakdown + firewall-screened open rows
    status_counts: dict[str, int] = {}
    for item in todo_live + todo_done:
        st = str(item.get("status", "UNKNOWN"))
        status_counts[st] = status_counts.get(st, 0) + 1

    open_path = repo / "docs/OPEN.md"
    sources["docs/OPEN.md"] = _sha256_prefix(open_path)
    open_rows: list[dict[str, str]] = []
    for line in open_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\| OPEN-\d+ \|", line):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            raw_text = cols[2] if len(cols) > 2 else ""
            raw_status = cols[1] if len(cols) > 1 else ""
            if FIREWALL_RE.search(raw_text) or FIREWALL_RE.search(raw_status):
                summary_clean = "[withheld by firewall]"
            else:
                summary_clean = re.sub(r"(/[^ \t,;)`\"']+)+", "[local path]", raw_text) if ABS_PATH_RE.search(raw_text) else raw_text
                summary_clean = re.sub(r"[A-Z]:[\\/][^ \t,;)`\"']+", "[local path]", summary_clean)
                summary_clean = summary_clean.replace("\\", "").replace('"', "'")
                summary_clean = summary_clean[:180] + ("..." if len(summary_clean) > 180 else "")
            owner_raw = cols[-2] if len(cols) > 5 else ""
            owner_clean = "" if FIREWALL_RE.search(owner_raw) else owner_raw.replace("\\", "").replace('"', "'")
            owner_clean = re.sub(r"\bHamm\b", "HN", owner_clean)
            if len(owner_clean) > 40:
                owner_clean = owner_clean[:37] + "..."
            summary_clean = re.sub(r"\bHamm\b", "HN", summary_clean)
            open_rows.append({
                "id": cols[0],
                "kind": raw_status,
                "summary": summary_clean,
                "owner": owner_clean,
            })

    return {
        "repo_stats": {
            "n_series": len(series_details),
            "n_pillars": len(cat.get("pillars", [])),
            "jaxfne_authority": str(cat.get("jaxfne_authority", "0.5.19")),
            "jnwb_version": str(nwb_man.get("jnwb_version", "0.3.6")),
            "n_works_nwb_certified": sum(1 for r in nwb_rows if r["dandi_ready"]),
            "n_works_nwb_total": len(nwb_rows),
            "n_sealed_artifacts": len(sealed_man.get("artifacts", [])),
            "lean_theorems": lean_stats,
            "todo_live_count": len(todo_live),
            "todo_done_count": len(todo_done),
            "todo_status_counts": status_counts,
            "open_items_count": len(open_rows),
            "empirical_omission_data_accessed": bool(cat.get("empirical_omission_data_accessed", False)),
            "jaxfne_0519_invariants": {
                "verdict": str(mig.get("verdict", "-")),
                "reference_py_files": int(mig["wheel_provenance"]["reference_py_files"]),
                "pk_closed_mass_balance_err": float(mig["physics_invariants"]["pk_closed_mass_balance"]["relative_mass_balance_error"]),
                "radial_meg_nullity_passed": bool(mig["physics_invariants"]["radial_meg_vs_eeg"]["radial_nullity_passed"]),
            },
        },
        "series_details": series_details,
        "nwb_dandi_freeze": nwb_rows,
        "reproducibility_0519": repro_datasets,
        "cross_series_highlights": cross_series,
        "open_items_screened": open_rows,
    }


def build_bundle(repo: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Build the sanitized, deterministic atlas data bundle from verified repo JSONs."""
    sources: dict[str, str] = {}
    allowlist_path = repo / "manifests/public_pages_allowlist.json"
    sources["manifests/public_pages_allowlist.json"] = _sha256_prefix(allowlist_path)
    allowlist = _load(allowlist_path)

    lansa_profiles = _extract_lansa_profiles(repo, sources)
    chen2023 = _extract_chen2023_anatomy(repo, sources)
    dipole_adm = _extract_dipole_and_admittance(repo, sources, lansa_profiles)
    fixation = _extract_fixation_dynamics(repo, sources)
    propofol_v8 = _extract_propofol_v8(repo, sources)
    ecosystem = _extract_ecosystem_architecture(repo)
    series_catalog = _extract_series_catalog(repo, sources)
    project_status = _extract_project_status(repo, sources)
    portfolio_dashboard = _extract_portfolio_dashboard(repo, sources)

    bundle: dict[str, Any] = {
        "schema": "jomission.scientific_atlas_bundle.v1",
        "zero_new_simulations": True,
        "source_files": sources,
        "project_status": project_status,
        "ecosystem_architecture": ecosystem,
        "series_catalog": series_catalog,
        "portfolio_dashboard": portfolio_dashboard,
        "lansa_profiles": lansa_profiles,
        "chen2023_anatomy": chen2023,
        "dipole_and_admittance": dipole_adm,
        "fixation_dynamics": fixation,
        "propofol_v8": propofol_v8,
        "allowlist_summary": {
            "gdrive_folder_url": allowlist["gdrive_root_folder"]["url"],
            "n_artifacts": len(allowlist["artifacts"]),
            "n_references": len(allowlist["references"]),
        },
    }

    bundle = _rfc8259_sanitize(bundle)
    serialized = json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if ABS_PATH_RE.search(serialized):
        raise ValueError("atlas bundle contains prohibited local filesystem path")
    for bad in manifest.get("prohibited_strings", []):
        if re.search(rf"\b{re.escape(bad)}\b", serialized, re.I):
            raise ValueError(f"atlas bundle trips omission firewall on {bad!r}")
    return bundle


def write_bundle(repo: Path, manifest: dict[str, Any], out_path: Path) -> Path:
    bundle = build_bundle(repo, manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return out_path
