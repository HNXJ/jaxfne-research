#!/usr/bin/env python3
"""GPU mechanistic package:
1. Population-pair signed cross-spectral decomposition & counterfactual ablations (L0..L5)
2. Targeted spectrum-blind recurrence combinations (C1..C6)
3. Actual macrocolumn scaling (fixed_K, fixed_p) vs. amplified small-column ephaptic coupling
4. Matched generic-noise adaptive HDP training control & full observable hierarchy
"""
from __future__ import annotations

import inspect
import json
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import eph1  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402

_YD = json.loads(em.PROTO_PATH.read_text(encoding="utf-8"))
CHANNELS = np.asarray(_YD["axes"]["bin_center_rel_L4"], dtype=np.float64)
FREQS = np.asarray(_YD["axes"]["freq_hz"], dtype=np.float64)
PROTO = np.asarray(_YD["Y"], dtype=np.float64).mean(axis=2)
CHANNEL_ORDER = (
    ("S", "AMPA"), ("S", "PV"), ("S", "SST"),
    ("M", "AMPA"), ("M", "PV"), ("M", "SST"),
    ("D", "AMPA"), ("D", "PV"), ("D", "SST"),
)

B_AB = (FREQS >= 10.0) & (FREQS <= 30.0)
B_GM40 = (FREQS >= 40.0) & (FREQS <= 100.0)
TGT_AB = PROTO[:, B_AB].mean(axis=1)
TGT_GM40 = PROTO[:, B_GM40].mean(axis=1)
IDX_S = int(np.argmin(np.abs(CHANNELS - (-0.40))))
IDX_D = int(np.argmin(np.abs(CHANNELS - 0.30)))

OUT_JSON = ROOT / "results" / "lansa_divergence" / "cross_spectral_and_scaling_dissection_v1.json"

PART1_ARMS: dict[str, dict[str, Any]] = {
    "L0_baseline": {"mode": "baseline", "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
    "L1_S_only": {"mode": "S_only", "ext_hz": {"S": 750.0, "M": 1200.0, "D": 1200.0}},
    "L2_M_only": {"mode": "M_only", "ext_hz": {"S": 1200.0, "M": 750.0, "D": 1200.0}},
    "L3_D_only": {"mode": "D_only", "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 750.0}},
    "L4_interlaminar_only": {"mode": "inter_only", "ext_hz": {"S": 1050.0, "M": 1050.0, "D": 1050.0}},
    "L5_global_R4": {"mode": "global", "ext_hz": {"S": 750.0, "M": 750.0, "D": 750.0}},
}

PART2_ARMS: dict[str, dict[str, Any]] = {
    "C1_M_plus_D": {"mode": "C1_M_plus_D", "ext_hz": {"S": 1200.0, "M": 750.0, "D": 750.0}},
    "C2_M_plus_D_plus_inter": {"mode": "C2_M_plus_D_plus_inter", "ext_hz": {"S": 1050.0, "M": 750.0, "D": 750.0}},
    "C3_D_plus_inter": {"mode": "C3_D_plus_inter", "ext_hz": {"S": 1050.0, "M": 1050.0, "D": 750.0}},
    "C4_S_plus_D_plus_inter": {"mode": "C4_S_plus_D_plus_inter", "ext_hz": {"S": 750.0, "M": 1050.0, "D": 750.0}},
    "C5_D_slow_SST_plus_S_fast_PV": {"mode": "C5_D_slow_SST_plus_S_fast_PV", "ext_hz": {"S": 1100.0, "M": 900.0, "D": 800.0}},
    "C6_M_all_plus_D_E_SST_feedback": {"mode": "C6_M_all_plus_D_E_SST_feedback", "ext_hz": {"S": 1100.0, "M": 750.0, "D": 800.0}},
}


def _assert_runtime_and_anti_leakage() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    src = inspect.getsource(ec.train_hdp_with_ephaptic)
    for forbidden in ("PROTO", "r_ab", "r_gm", "welch", "evaluate_blind_spectra"):
        if forbidden in src:
            raise RuntimeError(f"Anti-leakage violation: {forbidden!r} found in train_hdp_with_ephaptic")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.sqrt(np.sum(ac ** 2) * np.sum(bc ** 2)))
    return 0.0 if den < 1e-30 else float(np.sum(ac * bc) / den)


def _score_power_map(P_raw: np.ndarray) -> dict[str, float]:
    P = np.maximum(P_raw, 0.0)
    ds_ab = float(P[IDX_D, B_AB].mean() / max(P[IDX_S, B_AB].mean(), 1e-30))
    sd_gm40 = float(P[IDX_S, B_GM40].mean() / max(P[IDX_D, B_GM40].mean(), 1e-30))
    mu = P.mean(axis=0, keepdims=True)
    sd = np.maximum(P.std(axis=0, keepdims=True), 1e-12)
    R = (P - mu) / sd
    return {
        "r_ab": _pearson(R[:, B_AB].mean(axis=1), TGT_AB),
        "r_gm40": _pearson(R[:, B_GM40].mean(axis=1), TGT_GM40),
        "ds_ab": ds_ab,
        "sd_gm40": sd_gm40,
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def _e_layer_masks(spec: dict[str, Any]) -> np.ndarray:
    masks = np.zeros((3, spec["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        masks[li, spec["pop_slices"][f"{lay}_E"]] = 1.0
    return masks


def _ext_lambda_vec(spec: dict[str, Any], ext_hz: dict[str, float], dt_ms: float) -> np.ndarray:
    return np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)


def _scale_weights_by_arm(spec: dict[str, Any], mode: str) -> np.ndarray:
    w = spec["edge_weight_nS"].copy()
    is_inh = spec["block_is_inh"][spec["edge_block"]]
    nlay = spec["neuron_layer"]
    nct = spec["neuron_ctype"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    for ei in range(w.size):
        p_idx = int(pre[ei])
        q_idx = int(post[ei])
        lp, lq = nlay[p_idx], nlay[q_idx]
        cp, cq = nct[p_idx], nct[q_idx]
        mult = 1.0
        if mode == "global":
            mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "S_only":
            if lp == "S" and lq == "S":
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "M_only":
            if lp == "M" and lq == "M":
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "D_only":
            if lp == "D" and lq == "D":
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "inter_only":
            if lp != lq:
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "C1_M_plus_D":
            if (lp == "M" and lq == "M") or (lp == "D" and lq == "D"):
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "C2_M_plus_D_plus_inter":
            if (lp == "M" and lq == "M") or (lp == "D" and lq == "D") or (lp != lq):
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "C3_D_plus_inter":
            if (lp == "D" and lq == "D") or (lp != lq):
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "C4_S_plus_D_plus_inter":
            if (lp == "S" and lq == "S") or (lp == "D" and lq == "D") or (lp != lq):
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode == "C5_D_slow_SST_plus_S_fast_PV":
            if (lp == "D" and lq == "D" and cp in ("E", "SST") and cq in ("E", "SST")) or (
                lp == "D" and lq in ("S", "M")
            ):
                mult = 4.0 if is_inh[ei] else 8.0
            elif lp == "M" and lq == "M":
                mult = 2.0 if is_inh[ei] else 4.0
            elif lp == "S" and lq == "S" and ((cp == "E" and cq == "PV") or (cp == "PV" and cq == "E")):
                mult = 2.0
        elif mode == "C6_M_all_plus_D_E_SST_feedback":
            if (lp == "M" and lq == "M") or (
                lp == "D" and lq == "D" and cp in ("E", "SST") and cq in ("E", "SST")
            ) or (lp == "D" and lq in ("S", "M")):
                mult = 4.0 if is_inh[ei] else 8.0
        elif mode != "baseline":
            raise ValueError(f"Unknown mode={mode!r}")
        w[ei] *= mult
    return w


def _evaluate_run(
    spec: dict[str, Any],
    w_trained: np.ndarray,
    *,
    ext_hz: dict[str, float],
    alpha_eph: float,
    seed: int,
    pop_data: dict[str, dict[str, Any]],
    n_per_layer: int = 50,
    duration_s: float = 8.0,
    discard_ms: int = 2000,
    dt_ms: float = 0.2,
    generic_noise_rms_pA: np.ndarray | None = None,
    compute_pair_cross: bool = True,
    compute_signed_4comp: bool = True,
) -> dict[str, Any]:
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(
            spec["pop_slices"][f"{lay}_E"].start,
            spec["pop_slices"][f"{lay}_E"].start + n_per_layer,
            dtype=np.int32,
        )
        for lay in em.LAYERS
    ])
    eph_ops = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))
    lam_vec = _ext_lambda_vec(spec, ext_hz, dt_ms)

    sim = ec.simulate_adex_with_ephaptic_and_currents(
        spec["params"],
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=w_trained,
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=spec["receptor_tau_ms"],
        I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
        ext_targets=spec["ext_targets"],
        ext_lambda=lam_vec,
        ext_weight_nS=float(spec["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(9000 + seed),
        sample_e_idx=sample_e_idx,
        shared_ext_frac=0.0,
        R_eph=eph_ops["R_eph"],
        C_eph=eph_ops["C_eph"],
        e_op=eph_ops["e_op"],
        alpha_eph=float(alpha_eph),
        e_layer_masks=_e_layer_masks(spec),
        generic_noise_rms_pA=generic_noise_rms_pA,
        generic_noise_tau_ms=15.0,
        generic_noise_seed=777 + seed,
    )

    discard_steps = int(round(discard_ms / dt_ms))
    sp_eval = sim["spikes"][discard_steps:]
    eval_s = duration_s - (discard_ms / 1000.0)

    pop_rates = {}
    log_errs = []
    for pname, sl in spec["pop_slices"].items():
        lay, ct = pname.split("_")
        r_hz = float(sp_eval[:, sl].sum() / (eval_s * (sl.stop - sl.start)))
        pop_rates[pname] = r_hz
        tgt_hz = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
        log_errs.append(abs(float(np.log(max(r_hz, 0.05) / tgt_hz))))
    mean_abs_log_rate_err = float(np.mean(log_errs))

    isi_cv = ec.compute_isi_cv_by_layer(sp_eval, spec["neuron_layer"], dt_ms)

    tau_by_rec = np.asarray(spec["receptor_tau_ms"], dtype=np.float64) * 1e-3
    neuron_rates = sp_eval.sum(axis=0) / eval_s
    edge_g_mean = np.asarray(w_trained, dtype=np.float64) * neuron_rates[spec["edge_pre"]] * tau_by_rec[spec["edge_receptor"]]
    mask_ampa = spec["edge_receptor"] == 0
    g_post_ampa = np.bincount(spec["edge_post"][mask_ampa], weights=edge_g_mean[mask_ampa], minlength=spec["n_total"])
    g_rec_E_over_g_ext = {}
    for lay in em.LAYERS:
        g_ext_lay = float(ext_hz[lay] * float(spec["ext_weight_nS"]) * tau_by_rec[0])
        lmask = np.asarray([ln == lay for ln in spec["neuron_layer"]], dtype=bool)
        g_rec_E_over_g_ext[lay] = float(np.mean(g_post_ampa[lmask]) / max(g_ext_lay, 1e-12))

    e_rms = np.sqrt(np.mean(sim["E_axis_sq_1ms"][discard_ms:], axis=0))
    i_eph_rms = np.sqrt(np.mean(sim["I_eph_sq_1ms"][discard_ms:], axis=0))
    dv_eph_uV = np.sqrt(np.mean(sim["dV_eph_sq_1ms"][discard_ms:], axis=0)) * 1e3
    i_syn_rms = np.sqrt(np.mean(sim["I_syn_sq_1ms"][discard_ms:], axis=0))
    i_noise_rms = np.sqrt(np.mean(sim["I_noise_sq_1ms"][discard_ms:], axis=0))

    cov_tot = ec.compute_endogenous_covariance_metrics(
        sim["I_tot_1ms"], n_per_layer, FREQS, discard_ms=discard_ms, rng_seed=200 + seed
    )

    lfp_by_area: dict[str, Any] = {}
    max_endog_err = 0.0
    P_endog_v1 = None
    for area, pd in pop_data.items():
        lfp_res = ec.evaluate_endogenous_lfp_forward(
            sim["I_tot_1ms"],
            pd["K_pop"],
            CHANNEL_ORDER,
            n_per_layer,
            FREQS,
            discard_ms=discard_ms,
            m_eff_extrap=500,
        )
        max_endog_err = max(max_endog_err, lfp_res["max_endog_decomp_rel_err"])
        if area == "V1_macaque":
            P_endog_v1 = lfp_res["P_endog"]
        lfp_by_area[area] = {
            "endog": _score_power_map(lfp_res["P_endog"]),
            "cross_power_frac_ab": lfp_res["cross_power_frac_ab"],
            "cross_power_frac_gm40": lfp_res["cross_power_frac_gm40"],
        }

    sep_obs = ec.extract_separated_band_observables(
        sp_eval, P_endog_v1, spec["pop_slices"], spec["neuron_layer"], FREQS, CHANNELS, dt_ms=dt_ms
    )

    signed_4comp = None
    max_signed_err = 0.0
    if compute_signed_4comp:
        signed_4comp = ec.decompose_lfp_signed_4comp_power(
            sim["I_4comp_1ms"],
            pop_data["V1_macaque"]["K_pop"],
            CHANNEL_ORDER,
            n_per_layer,
            FREQS,
            CHANNELS,
            discard_ms=discard_ms,
        )
        max_signed_err = signed_4comp["max_signed_lfp_closure_err"]

    pair_cross = None
    ablation_scores = None
    max_pair_err = 0.0
    max_coh_disp_err = 0.0
    if compute_pair_cross:
        pair_cross = ec.decompose_lfp_population_pair_cross_spectra(
            sim["I_4comp_1ms"],
            pop_data["V1_macaque"]["K_pop"],
            CHANNEL_ORDER,
            n_per_layer,
            FREQS,
            CHANNELS,
            discard_ms=discard_ms,
        )
        max_pair_err = pair_cross["max_pair_closure_err"]
        max_coh_disp_err = pair_cross["max_coh_disp_closure_err"]
        ablation_scores = {
            k: _score_power_map(pmap) for k, pmap in pair_cross["ablation_maps"].items()
        }

    return {
        "all_finite": sim["all_finite"],
        "max_eph_kirchhoff_err": eph_ops["max_abs_colsum"],
        "max_pop_sum_rel_err": cov_tot["max_pop_sum_rel_err"],
        "max_endog_decomp_rel_err": max_endog_err,
        "max_signed_lfp_closure_err": max_signed_err,
        "max_pair_closure_err": max_pair_err,
        "max_coh_disp_closure_err": max_coh_disp_err,
        "mean_abs_log_rate_err": mean_abs_log_rate_err,
        "pop_rates": pop_rates,
        "isi_cv_by_layer": isi_cv,
        "g_rec_E_over_g_ext": g_rec_E_over_g_ext,
        "E_axis_rms_mV_mm": {lay: float(e_rms[i]) for i, lay in enumerate(em.LAYERS)},
        "I_eph_rms_pA": {lay: float(i_eph_rms[i]) for i, lay in enumerate(em.LAYERS)},
        "dV_eph_rms_uV": {lay: float(dv_eph_uV[i]) for i, lay in enumerate(em.LAYERS)},
        "I_syn_rms_pA": {lay: float(i_syn_rms[i]) for i, lay in enumerate(em.LAYERS)},
        "I_noise_rms_pA": {lay: float(i_noise_rms[i]) for i, lay in enumerate(em.LAYERS)},
        "cov_total_within": cov_tot["within"],
        "lfp": lfp_by_area,
        "separated_band_observables": sep_obs,
        "signed_lfp_4comp_v1": signed_4comp["depths"] if signed_4comp is not None else None,
        "pair_cross": pair_cross,
        "ablation_scores": ablation_scores,
    }


def _aggregate_pair_cross(runs: list[dict[str, Any]]) -> dict[str, Any]:
    prof_out: dict[str, Any] = {}
    for bname in ("ab", "gm40"):
        prof_out[bname] = {
            k: np.mean([r["pair_cross"]["layer_pair_profiles"][bname][k] for r in runs], axis=0).tolist()
            for k in ("S_S", "M_M", "D_D", "two_S_M", "two_S_D", "two_M_D")
        }

    depths_out: dict[str, Any] = {}
    for dname in ("S_z_neg0p40", "M_z_0p00", "D_z_pos0p30"):
        depths_out[dname] = {}
        for bname in ("ab", "gm40"):
            lp_3x3 = {
                k: _mean_sd([r["pair_cross"]["depths"][dname][bname]["layer_pair_3x3"][k] for r in runs])
                for k in ("S_S", "M_M", "D_D", "two_S_M", "two_S_D", "two_M_D")
            }
            # Seed-averaged top-8 off-diagonal pairs (union of pairs present in run 0's top8, plus any appearing in others)
            by_pair: dict[str, list[dict[str, Any]]] = {}
            for r in runs:
                for row in r["pair_cross"]["depths"][dname][bname]["top8_offdiag_pairs"]:
                    by_pair.setdefault(row["pair"], []).append(row)
            agg_pairs = []
            for pname, rows in by_pair.items():
                if len(rows) < len(runs):
                    continue
                p_tot = _mean_sd([x["P_pair_total"] for x in rows])
                agg_pairs.append({
                    "pair": pname,
                    "P_pair_total": p_tot,
                    "P_pair_coh": _mean_sd([x["P_pair_coh"] for x in rows]),
                    "P_pair_disp": _mean_sd([x["P_pair_disp"] for x in rows]),
                    "T_real": _mean_sd([x["T_real"] for x in rows]),
                    "T_quad": _mean_sd([x["T_quad"] for x in rows]),
                    "proj_cos_psi": float(np.mean([x["proj_cos_psi"] for x in rows])),
                    "proj_phase_deg": float(np.mean([x["proj_phase_deg"] for x in rows])),
                    "src_cos_phi_current": float(np.mean([x["src_cos_phi_current"] for x in rows])),
                    "src_cos_phi_cond_aligned": float(np.mean([x["src_cos_phi_cond_aligned"] for x in rows])),
                    "src_coherency": float(np.mean([x["src_coherency"] for x in rows])),
                    "negative_mechanism": rows[0]["negative_mechanism"],
                })
            agg_pairs.sort(key=lambda x: abs(x["P_pair_total"]["mean"]), reverse=True)
            depths_out[dname][bname] = {
                "P_LFP": _mean_sd([r["pair_cross"]["depths"][dname][bname]["P_LFP"] for r in runs]),
                "layer_pair_3x3": lp_3x3,
                "top_offdiag_pairs": agg_pairs[:8],
            }

    abl_out = {
        k: {m: _mean_sd([r["ablation_scores"][k][m] for r in runs]) for m in ("r_ab", "r_gm40", "ds_ab", "sd_gm40")}
        for k in ("P_full", "P_diag_layers_only", "P_no_D_layer", "P_no_S_layer", "P_no_S_D_cross")
    }
    return {
        "layer_pair_profiles": prof_out,
        "depths": depths_out,
        "ablation_scores": abl_out,
    }


def _aggregate_runs(runs: list[dict[str, Any]], ref_runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    out: dict[str, Any] = {
        "n_seeds": len(runs),
        "all_finite": all(r["all_finite"] for r in runs),
        "mean_abs_log_rate_err": _mean_sd([r["mean_abs_log_rate_err"] for r in runs]),
        "e_rates_hz": {lay: _mean_sd([r["pop_rates"][f"{lay}_E"] for r in runs]) for lay in em.LAYERS},
        "pv_rates_hz": {lay: _mean_sd([r["pop_rates"][f"{lay}_PV"] for r in runs]) for lay in em.LAYERS},
        "sst_rates_hz": {lay: _mean_sd([r["pop_rates"][f"{lay}_SST"] for r in runs]) for lay in em.LAYERS},
        "isi_cv": {lay: _mean_sd([r["isi_cv_by_layer"][lay]["mean_cv"] for r in runs]) for lay in em.LAYERS},
        "g_rec_E_over_g_ext": {lay: _mean_sd([r["g_rec_E_over_g_ext"][lay] for r in runs]) for lay in em.LAYERS},
        "E_axis_rms_mV_mm": {lay: _mean_sd([r["E_axis_rms_mV_mm"][lay] for r in runs]) for lay in em.LAYERS},
        "I_eph_rms_pA": {lay: _mean_sd([r["I_eph_rms_pA"][lay] for r in runs]) for lay in em.LAYERS},
        "dV_eph_rms_uV": {lay: _mean_sd([r["dV_eph_rms_uV"][lay] for r in runs]) for lay in em.LAYERS},
        "I_noise_rms_pA": {lay: _mean_sd([r["I_noise_rms_pA"][lay] for r in runs]) for lay in em.LAYERS},
        "cov_total_within": {
            lay: {m: _mean_sd([r["cov_total_within"][lay][m] for r in runs]) for m in ("rho_ab", "rho_gm40")}
            for lay in em.LAYERS
        },
        "separated_band_observables": {
            "lfp_laminar_ab_D_over_S": _mean_sd([r["separated_band_observables"]["lfp_laminar_ab"]["D_over_S"] for r in runs]),
            "lfp_laminar_gm40_S_over_D": _mean_sd([r["separated_band_observables"]["lfp_laminar_gm40"]["S_over_D"] for r in runs]),
            "S_peak_db_over_1f_gm40": _mean_sd([r["separated_band_observables"]["layers"]["S"]["peak_db_over_1f_gm40"] for r in runs]),
            "D_peak_db_over_1f_ab": _mean_sd([r["separated_band_observables"]["layers"]["D"]["peak_db_over_1f_ab"] for r in runs]),
        },
        "lfp": {
            area: {m: _mean_sd([r["lfp"][area]["endog"][m] for r in runs]) for m in ("r_ab", "r_gm40", "ds_ab", "sd_gm40")}
            for area in areas
        },
    }
    if runs[0]["signed_lfp_4comp_v1"] is not None:
        out["signed_lfp_4comp_v1"] = {
            dname: {
                bname: {
                    k: _mean_sd([r["signed_lfp_4comp_v1"][dname][bname][k] for r in runs])
                    for k in ("P_LFP", "P_within_cell_same_comp", "P_within_cell_cross_comp", "P_within_pop_coherence", "P_cross_pop_coherence", "frac_same_comp", "frac_within_pop", "frac_cross_pop")
                }
                for bname in ("ab", "gm40")
            }
            for dname in ("S_z_neg0p40", "D_z_pos0p30")
        }
    if runs[0]["pair_cross"] is not None:
        out["pair_cross_v1"] = _aggregate_pair_cross(runs)
    if ref_runs is not None:
        out["paired_delta_vs_ref"] = {
            "E_axis_rms_D": _mean_sd([r["E_axis_rms_mV_mm"]["D"] - ref["E_axis_rms_mV_mm"]["D"] for r, ref in zip(runs, ref_runs)]),
            "cov_rho_ab_D": _mean_sd([r["cov_total_within"]["D"]["rho_ab"] - ref["cov_total_within"]["D"]["rho_ab"] for r, ref in zip(runs, ref_runs)]),
            "cov_rho_gm40_S": _mean_sd([r["cov_total_within"]["S"]["rho_gm40"] - ref["cov_total_within"]["S"]["rho_gm40"] for r, ref in zip(runs, ref_runs)]),
            "lfp_v1_r_ab": _mean_sd([r["lfp"]["V1_macaque"]["endog"]["r_ab"] - ref["lfp"]["V1_macaque"]["endog"]["r_ab"] for r, ref in zip(runs, ref_runs)]),
            "lfp_v1_r_gm40": _mean_sd([r["lfp"]["V1_macaque"]["endog"]["r_gm40"] - ref["lfp"]["V1_macaque"]["endog"]["r_gm40"] for r, ref in zip(runs, ref_runs)]),
            "isi_cv_D": _mean_sd([r["isi_cv_by_layer"]["D"]["mean_cv"] - ref["isi_cv_by_layer"]["D"]["mean_cv"] for r, ref in zip(runs, ref_runs)]),
        }
    return out


def _col_dipole_field(spec: dict[str, Any]) -> float:
    ops = ec.build_eph1_operators_for_emergence_spec(spec, 1.0)
    e_op = ops["e_op"]
    idx_d = eph1.MODULES.index("D")
    idx_d_ap = idx_d * eph1.N_PLANES + eph1.PLANE_NAMES.index("apical")
    idx_d_so = idx_d * eph1.N_PLANES + eph1.PLANE_NAMES.index("soma")
    n_d_e = float(ops["sizes"]["D"]["E"])
    return float(n_d_e * abs(e_op[idx_d, idx_d_ap] - e_op[idx_d, idx_d_so]))


def run_all() -> dict[str, Any]:
    t0 = time.time()
    _assert_runtime_and_anti_leakage()

    n_per_layer = 50
    seeds = (1, 2, 3)
    dt_ms = 0.2
    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    pop_data = {
        area: sgf.draw_heterogeneous_macaque_population(
            area, CHANNELS, FREQS, CHANNEL_ORDER, n_cells=n_per_layer, seed=20261210
        )
        for area in areas
    }

    specs_by_seed = {s: em.build_independent_column_spec(include_vip=False, n_total=1200, seed=s) for s in seeds}
    eph_ops_by_seed = {s: ec.build_eph1_operators_for_emergence_spec(specs_by_seed[s], 1.0) for s in seeds}

    max_eph_kcl = max(eph_ops_by_seed[s]["max_abs_colsum"] for s in seeds)
    max_pop_sum = 0.0
    max_endog_dec = 0.0
    max_signed_lfp = 0.0
    max_pair_err = 0.0
    max_coh_disp_err = 0.0

    def _track_errs(ev: dict[str, Any]) -> None:
        nonlocal max_eph_kcl, max_pop_sum, max_endog_dec, max_signed_lfp, max_pair_err, max_coh_disp_err
        max_eph_kcl = max(max_eph_kcl, ev["max_eph_kirchhoff_err"])
        max_pop_sum = max(max_pop_sum, ev["max_pop_sum_rel_err"])
        max_endog_dec = max(max_endog_dec, ev["max_endog_decomp_rel_err"])
        max_signed_lfp = max(max_signed_lfp, ev["max_signed_lfp_closure_err"])
        max_pair_err = max(max_pair_err, ev["max_pair_closure_err"])
        max_coh_disp_err = max(max_coh_disp_err, ev["max_coh_disp_closure_err"])

    # Part 1: Population-Pair Signed Cross-Spectral Decomposition (L0..L5)
    part1: dict[str, Any] = {}
    w_l5_a0: dict[int, np.ndarray] = {}
    for aname, acfg in PART1_ARMS.items():
        runs: list[dict[str, Any]] = []
        for s in seeds:
            spec = specs_by_seed[s]
            w_init = _scale_weights_by_arm(spec, acfg["mode"])
            lam_vec = _ext_lambda_vec(spec, acfg["ext_hz"], dt_ms)
            w_tr = ec.train_hdp_with_ephaptic(
                spec,
                w_init,
                ext_lambda_per_target=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]),
                I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
                R_eph=eph_ops_by_seed[s]["R_eph"],
                C_eph=eph_ops_by_seed[s]["C_eph"],
                alpha_eph=0.0,
                train_seed=s,
            )
            if aname == "L5_global_R4":
                w_l5_a0[s] = w_tr.copy()
            ev = _evaluate_run(
                spec, w_tr, ext_hz=acfg["ext_hz"], alpha_eph=0.0, seed=s, pop_data=pop_data,
                n_per_layer=n_per_layer, duration_s=8.0, discard_ms=2000, dt_ms=dt_ms,
                compute_pair_cross=True, compute_signed_4comp=True,
            )
            _track_errs(ev)
            runs.append(ev)
        part1[aname] = {"config": acfg, **_aggregate_runs(runs)}

    # Part 2: Targeted Spectrum-Blind Recurrence Combinations (C1..C6)
    part2: dict[str, Any] = {}
    for aname, acfg in PART2_ARMS.items():
        runs = []
        for s in seeds:
            spec = specs_by_seed[s]
            w_init = _scale_weights_by_arm(spec, acfg["mode"])
            lam_vec = _ext_lambda_vec(spec, acfg["ext_hz"], dt_ms)
            w_tr = ec.train_hdp_with_ephaptic(
                spec,
                w_init,
                ext_lambda_per_target=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]),
                I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
                R_eph=eph_ops_by_seed[s]["R_eph"],
                C_eph=eph_ops_by_seed[s]["C_eph"],
                alpha_eph=0.0,
                train_seed=s,
            )
            ev = _evaluate_run(
                spec, w_tr, ext_hz=acfg["ext_hz"], alpha_eph=0.0, seed=s, pop_data=pop_data,
                n_per_layer=n_per_layer, duration_s=8.0, discard_ms=2000, dt_ms=dt_ms,
                compute_pair_cross=True, compute_signed_4comp=True,
            )
            _track_errs(ev)
            runs.append(ev)
        part2[aname] = {"config": acfg, **_aggregate_runs(runs)}

    # Part 3: Actual Macrocolumn Scaling vs. Amplified Small-Column Coupling
    l5_ext = PART1_ARMS["L5_global_R4"]["ext_hz"]
    e_col_1200 = _col_dipole_field(specs_by_seed[1])
    n_list_k = (1200, 2400, 3600, 4800)
    alpha_equiv: dict[int, float] = {}
    for n_tot in n_list_k:
        if n_tot == 1200:
            alpha_equiv[n_tot] = 1.0
        else:
            sp_n = ec.build_scaled_column_spec(n_tot, scaling_mode="fixed_K", seed=1)
            alpha_equiv[n_tot] = float(_col_dipole_field(sp_n) / max(e_col_1200, 1e-30))

    # Small column (N=1200) baseline at 6.0s for apples-to-apples comparison
    n1200_a0_6s = []
    for s in seeds:
        ev = _evaluate_run(
            specs_by_seed[s], w_l5_a0[s], ext_hz=l5_ext, alpha_eph=0.0, seed=s, pop_data=pop_data,
            n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
            compute_pair_cross=False, compute_signed_4comp=False,
        )
        _track_errs(ev)
        n1200_a0_6s.append(ev)

    e1200_d_mean = float(np.mean([r["E_axis_rms_mV_mm"]["D"] for r in n1200_a0_6s]))
    rho1200_d_mean = float(np.mean([r["cov_total_within"]["D"]["rho_ab"] for r in n1200_a0_6s]))

    small_col_amplified: dict[str, Any] = {"alpha_1p0": None}
    for label, a_val in [("alpha_1p0", 1.0)] + [(f"alpha_equiv_N{n}", alpha_equiv[n]) for n in (2400, 3600, 4800)]:
        runs = []
        for s in seeds:
            ev = _evaluate_run(
                specs_by_seed[s], w_l5_a0[s], ext_hz=l5_ext, alpha_eph=a_val, seed=s, pop_data=pop_data,
                n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
                compute_pair_cross=False, compute_signed_4comp=False,
            )
            _track_errs(ev)
            runs.append(ev)
        small_col_amplified[label] = {"alpha_eph": a_val, **_aggregate_runs(runs, ref_runs=n1200_a0_6s)}

    scaled_columns: dict[str, Any] = {"N1200_ref": _aggregate_runs(n1200_a0_6s)}
    for smode, n_vals in (("fixed_K", (2400, 3600, 4800)), ("fixed_p", (2400, 3600))):
        for n_tot in n_vals:
            runs_a0 = []
            runs_a1 = []
            for s in seeds:
                sp_n = ec.build_scaled_column_spec(n_tot, scaling_mode=smode, seed=s)
                ops_n = ec.build_eph1_operators_for_emergence_spec(sp_n, 1.0)
                w_init_n = _scale_weights_by_arm(sp_n, "global")
                lam_n = _ext_lambda_vec(sp_n, l5_ext, dt_ms)
                w_tr_n = ec.train_hdp_with_ephaptic(
                    sp_n, w_init_n, ext_lambda_per_target=lam_n, ext_weight_nS=float(sp_n["ext_weight_nS"]),
                    I_ext_pA=np.zeros(sp_n["n_total"], dtype=np.float32),
                    R_eph=ops_n["R_eph"], C_eph=ops_n["C_eph"], alpha_eph=0.0, train_seed=s,
                )
                ev0 = _evaluate_run(
                    sp_n, w_tr_n, ext_hz=l5_ext, alpha_eph=0.0, seed=s, pop_data=pop_data,
                    n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
                    compute_pair_cross=False, compute_signed_4comp=False,
                )
                ev1 = _evaluate_run(
                    sp_n, w_tr_n, ext_hz=l5_ext, alpha_eph=1.0, seed=s, pop_data=pop_data,
                    n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
                    compute_pair_cross=False, compute_signed_4comp=False,
                )
                _track_errs(ev0)
                _track_errs(ev1)
                runs_a0.append(ev0)
                runs_a1.append(ev1)

            e_n_d = float(np.mean([r["E_axis_rms_mV_mm"]["D"] for r in runs_a0]))
            rho_n_d = float(np.mean([r["cov_total_within"]["D"]["rho_ab"] for r in runs_a0]))
            aeq = alpha_equiv[n_tot]
            incoh_pred = aeq / float(np.sqrt(float(n_tot) / 1200.0))
            coh_factor = float(
                np.sqrt(
                    ((1.0 / n_tot) + (1.0 - 1.0 / n_tot) * max(rho_n_d, 0.0))
                    / max((1.0 / 1200.0) + (1.0 - 1.0 / 1200.0) * max(rho1200_d_mean, 0.0), 1e-12)
                )
            )
            coh_pred = aeq * coh_factor
            scaled_columns[f"{smode}_N{n_tot}"] = {
                "n_total": n_tot,
                "scaling_mode": smode,
                "alpha_equiv_geom": aeq,
                "empirical_E_ratio_D_vs_N1200": float(e_n_d / max(e1200_d_mean, 1e-30)),
                "pred_incoherent_ratio": incoh_pred,
                "pred_coherence_corrected_ratio": coh_pred,
                "alpha_0": _aggregate_runs(runs_a0),
                "alpha_1": _aggregate_runs(runs_a1, ref_runs=runs_a0),
            }

    # Part 4: Matched Generic-Noise Adaptive HDP Control & Observable Hierarchy
    # Calibrate layer-wise I_eph_rms at alpha=1 and alpha=10 on L5_global_R4
    runs_l5_a1 = []
    runs_l5_a10 = []
    for s in seeds:
        ev1 = _evaluate_run(
            specs_by_seed[s], w_l5_a0[s], ext_hz=l5_ext, alpha_eph=1.0, seed=s, pop_data=pop_data,
            n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
            compute_pair_cross=False, compute_signed_4comp=False,
        )
        ev10 = _evaluate_run(
            specs_by_seed[s], w_l5_a0[s], ext_hz=l5_ext, alpha_eph=10.0, seed=s, pop_data=pop_data,
            n_per_layer=n_per_layer, duration_s=6.0, discard_ms=2000, dt_ms=dt_ms,
            compute_pair_cross=False, compute_signed_4comp=False,
        )
        _track_errs(ev1)
        _track_errs(ev10)
        runs_l5_a1.append(ev1)
        runs_l5_a10.append(ev10)

    noise_rms_a1 = np.asarray(
        [np.mean([r["I_eph_rms_pA"][lay] for r in runs_l5_a1]) for lay in em.LAYERS], dtype=np.float32
    )
    noise_rms_a10 = np.asarray(
        [np.mean([r["I_eph_rms_pA"][lay] for r in runs_l5_a10]) for lay in em.LAYERS], dtype=np.float32
    )

    hdp_arms = {
        "HDP_a0": {"alpha_train": 0.0, "noise_rms": None},
        "HDP_a1": {"alpha_train": 1.0, "noise_rms": None},
        "HDP_a10": {"alpha_train": 10.0, "noise_rms": None},
        "HDP_ctrl_noise_a1": {"alpha_train": 0.0, "noise_rms": noise_rms_a1},
        "HDP_ctrl_noise_a10": {"alpha_train": 0.0, "noise_rms": noise_rms_a10},
    }

    part4: dict[str, Any] = {
        "noise_rms_a1_pA": {lay: float(noise_rms_a1[i]) for i, lay in enumerate(em.LAYERS)},
        "noise_rms_a10_pA": {lay: float(noise_rms_a10[i]) for i, lay in enumerate(em.LAYERS)},
        "arms": {},
    }
    for aname, acfg in hdp_arms.items():
        w_by_seed: dict[int, np.ndarray] = {}
        runs_on: list[dict[str, Any]] = []
        runs_off: list[dict[str, Any]] = []
        w_divs: list[dict[str, Any]] = []
        for s in seeds:
            spec = specs_by_seed[s]
            if aname == "HDP_a0":
                w_tr = w_l5_a0[s].copy()
            else:
                w_init = _scale_weights_by_arm(spec, "global")
                lam_vec = _ext_lambda_vec(spec, l5_ext, dt_ms)
                ops = ec.build_eph1_operators_for_emergence_spec(spec, acfg["alpha_train"])
                w_tr = ec.train_hdp_with_ephaptic(
                    spec, w_init, ext_lambda_per_target=lam_vec, ext_weight_nS=float(spec["ext_weight_nS"]),
                    I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
                    R_eph=ops["R_eph"], C_eph=ops["C_eph"],
                    alpha_eph=acfg["alpha_train"], train_seed=s,
                    e_layer_masks=_e_layer_masks(spec),
                    generic_noise_rms_pA=acfg["noise_rms"],
                    generic_noise_tau_ms=15.0,
                    generic_noise_seed=777 + s,
                )
            w_by_seed[s] = w_tr
            w_divs.append(ec.compute_block_weight_divergence(w_l5_a0[s], w_tr, spec["edge_block"], spec["block_names"]))
            ev_on = _evaluate_run(
                spec, w_tr, ext_hz=l5_ext, alpha_eph=acfg["alpha_train"], seed=s, pop_data=pop_data,
                n_per_layer=n_per_layer, duration_s=8.0, discard_ms=2000, dt_ms=dt_ms,
                generic_noise_rms_pA=acfg["noise_rms"],
                compute_pair_cross=False, compute_signed_4comp=False,
            )
            _track_errs(ev_on)
            runs_on.append(ev_on)
            if aname != "HDP_a0":
                ev_off = _evaluate_run(
                    spec, w_tr, ext_hz=l5_ext, alpha_eph=0.0, seed=s, pop_data=pop_data,
                    n_per_layer=n_per_layer, duration_s=8.0, discard_ms=2000, dt_ms=dt_ms,
                    generic_noise_rms_pA=None,
                    compute_pair_cross=False, compute_signed_4comp=False,
                )
                _track_errs(ev_off)
                runs_off.append(ev_off)

        arm_entry: dict[str, Any] = {
            "alpha_train": acfg["alpha_train"],
            "weight_divergence_vs_HDP_a0": {
                "edge_rel_l2_diff": _mean_sd([d["edge_rel_l2_diff"] for d in w_divs]),
                "block_mean_rel_l2_diff": _mean_sd([d["block_mean_rel_l2_diff"] for d in w_divs]),
                "block_mean_corr": _mean_sd([d["block_mean_corr"] for d in w_divs]),
                "top5_changed_blocks_seed1": w_divs[0]["top5_changed_blocks"],
            },
            "test_on": _aggregate_runs(runs_on),
        }
        if runs_off:
            arm_entry["test_off_acute_removal"] = _aggregate_runs(runs_off, ref_runs=runs_on)
        part4["arms"][aname] = arm_entry

    result = {
        "schema_version": "cross_spectral_and_scaling_dissection_v1",
        "backend": str(jax.default_backend()),
        "runtime_s": float(time.time() - t0),
        "max_eph_kirchhoff_err": float(max_eph_kcl),
        "max_pop_sum_rel_err": float(max_pop_sum),
        "max_endog_decomp_rel_err": float(max_endog_dec),
        "max_signed_lfp_closure_err": float(max_signed_lfp),
        "max_pair_closure_err": float(max_pair_err),
        "max_coh_disp_closure_err": float(max_coh_disp_err),
        "part1_population_pair_cross_spectra": part1,
        "part2_targeted_recurrence_combinations": part2,
        "part3_macrocolumn_scaling": {
            "alpha_equiv_geom": {f"N{k}": v for k, v in alpha_equiv.items()},
            "small_col_N1200_amplified": small_col_amplified,
            "scaled_columns": scaled_columns,
        },
        "part4_matched_noise_hdp_control": part4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        f"DONE runtime={result['runtime_s']:.2f}s "
        f"kcl={max_eph_kcl:.2e} pop={max_pop_sum:.2e} endog={max_endog_dec:.2e} "
        f"lfp4={max_signed_lfp:.2e} pair={max_pair_err:.2e} coh_disp={max_coh_disp_err:.2e}"
    )
    return result


if __name__ == "__main__":
    run_all()
