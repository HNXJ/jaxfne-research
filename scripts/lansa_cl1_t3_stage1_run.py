#!/usr/bin/env python3
"""H_CL1_T3 Stage 1 Production Execution, Analysis & Visualization Driver.

Modes:
  --mode wave     Execute all 16 8.0 s runs (A0_B0_C0, A1_B0_C0 x seeds 1..8) in parallel.
  --mode analyze  Analyze all 16 runs + Q00 probe non-distortion audit -> stage1_summary.json.
  --mode viz      Generate V2 (raster_final.png), fig1, fig2, and V3 (atlas/index.html).
  --mode all      Run wave -> analyze -> viz sequentially.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_JAXFNE = Path("/mnt/e/repos/jaxfne")
if os.environ.get("JAXFNE_SITE"):
    _jf_site = os.environ["JAXFNE_SITE"]
    if _jf_site not in sys.path:
        sys.path.insert(0, _jf_site)

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lansa_cl1_closed_loop_2x2 as cl1  # noqa: E402
import lansa_cl1_figures as cl1f  # noqa: E402
import lansa_cl1_t3_stage1_qual as s1q  # noqa: E402
import lansa_cl1_tier2_run as t2r  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402

OUT_PROD = ROOT / "outputs" / "lansa_cl1_t3_stage1" / "prod"
TIER2_OUT = ROOT / "outputs" / "lansa_cl1_tier2"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier3_stage1"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage1" / "stage1_summary.json"

SEEDS = tuple(range(1, 9))
ARMS = ("A0_B0_C0", "A1_B0_C0")
T_PROD_S = 8.0
DISCARD_S = 2.0
A_TONE_PA = 2.5
AUTH_COMMIT_SHORT = "9603e501"


def run_wave(workers: int = 4) -> list[dict]:
    """Execute all 16 8.0 s Stage 1 runs (2 arms x 8 paired seeds) with bounded concurrency."""
    OUT_PROD.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, T_PROD_S, A_TONE_PA) for seed in SEEDS for arm in ARMS]
    w = min(max(1, int(workers)), 4, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(s1q._launch_subprocess_run, a, s, d, at, OUT_PROD): (a, s) for a, s, d, at in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def _freq_resolved_transfer(r_m_1ms: np.ndarray, r_s_1ms: np.ndarray, u_m_1ms: np.ndarray, u_s_1ms: np.ndarray) -> dict:
    """Compute per-frequency |G_{M->S}(f_M)| and |G_{S->M}(f_S)| across driven bins."""
    step_ep = int(round(s1q.T_PERIOD_S * 1000.0))
    n_ep = int(r_m_1ms.size // step_ep)
    Rm = np.fft.rfft(r_m_1ms.reshape(n_ep, step_ep), axis=1)
    Rs = np.fft.rfft(r_s_1ms.reshape(n_ep, step_ep), axis=1)
    Um = np.fft.rfft(u_m_1ms.reshape(n_ep, step_ep), axis=1)
    Us = np.fft.rfft(u_s_1ms.reshape(n_ep, step_ep), axis=1)

    fm = list(s1q.F_M_AB) + list(s1q.F_M_GM)
    fs = list(s1q.F_S_AB) + list(s1q.F_S_GM)
    im = np.array([int(round(f / s1q.DF_HZ)) for f in fm], dtype=np.int64)
    is_ = np.array([int(round(f / s1q.DF_HZ)) for f in fs], dtype=np.int64)

    g_ms = np.mean(Rs[:, im] * np.conj(Um[:, im]), axis=0) / np.mean(np.abs(Um[:, im]) ** 2, axis=0)
    g_sm = np.mean(Rm[:, is_] * np.conj(Us[:, is_]), axis=0) / np.mean(np.abs(Us[:, is_]) ** 2, axis=0)
    return {
        "F_M_hz": fm,
        "abs_G_MS_by_f": [float(x) for x in np.abs(g_ms)],
        "F_S_hz": fs,
        "abs_G_SM_by_f": [float(x) for x in np.abs(g_sm)],
    }


def _analyze_single_prod(arm: str, seed: int, kernels_9: dict, kernels_12: dict) -> dict:
    tag = s1q.run_tag(arm, seed, T_PROD_S)
    rec = json.loads((OUT_PROD / f"{tag}.json").read_text(encoding="utf-8"))
    if abs(float(rec["T_s"]) - T_PROD_S) > 1e-9 or abs(float(rec["probe"]["a_tone_pA"]) - A_TONE_PA) > 1e-9:
        raise RuntimeError(f"{tag}: T_s or a_tone_pA mismatch")
    if not str(rec["jaxfne_code_sha"]).startswith("3153d973"):
        raise RuntimeError(f"{tag}: unexpected jaxfne_code_sha {rec['jaxfne_code_sha']}")

    s1q._validate_run_artifacts(tag, OUT_PROD, arm, seed, T_PROD_S)
    with np.load(OUT_PROD / f"{tag}.npz") as z:
        counts = z["counts"]
        keys = [str(k) for k in z["block_keys"]]
        vs = z["v_s_mean_mV"]
        vd = z["v_d_mean_mV"]
        g_m = z["g_mean_nS"]
        gv_m = z["gv_mean"]
        i_syn = z["i_syn_sum_pA"]
        iax_raw = z["i_ax_raw_sum_pA"]
        iax_act = z["i_ax_active_sum_pA"]
        iax_sol = z["i_ax_solved_sum_pA"]
        u_m = z["u_m_pA"]
        u_s = z["u_s_pA"]

    i0 = int(round(DISCARD_S * 1000.0 / s1q.DT_MS))
    n_post_1ms = (counts.shape[0] - i0) // 10
    dur_s = n_post_1ms * 1e-3

    counts_1ms = counts[i0:].reshape(n_post_1ms, 10, len(keys)).sum(axis=1)
    sp_spec = cl1.compute_population_spike_spectra(counts_1ms.astype(np.float64))

    rates_1ms = {}
    rates_mean_hz = {}
    for m in s1q.MODULES:
        for p in s1q.POPS:
            n_pop = int(rec["sizes"][m][p])
            c_sub = counts_1ms[:, keys.index(f"{m}_{p}")]
            rates_1ms[f"{m}_{p}"] = c_sub.astype(np.float64) / (float(n_pop) * 1e-3)
            rates_mean_hz[f"{m}_{p}"] = float(c_sub.sum() / (float(n_pop) * dur_s))

    u_m_1ms = u_m[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    u_s_1ms = u_s[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    transfer = s1q.estimate_directional_transfer(rates_1ms["M_E"], rates_1ms["S_E"], u_m_1ms, u_s_1ms)
    freq_tr = _freq_resolved_transfer(rates_1ms["M_E"], rates_1ms["S_E"], u_m_1ms, u_s_1ms)

    rev_6 = [float(x) for x in rec["g_reversal_mV"]] * 2
    ch_names = ("AMPA_soma", "GABA_PV_soma", "GABA_SST_soma", "AMPA_dend", "GABA_PV_dend", "GABA_SST_dend")
    comp_flag = (0, 0, 0, 1, 1, 1)
    max_cov_err = 0.0
    cov_summary = {}
    for mi, m in enumerate(s1q.MODULES):
        n_e = float(rec["sizes"][m]["E"])
        vs_p = vs[i0:, mi].astype(np.float64)
        vd_p = vd[i0:, mi].astype(np.float64)
        cov_summary[m] = {}
        for ci, cname in enumerate(ch_names):
            g_ts = g_m[i0:, mi, ci].astype(np.float64)
            gv_ts = gv_m[i0:, mi, ci].astype(np.float64)
            i_ts = i_syn[i0:, mi, ci].astype(np.float64)
            v_ts = vd_p if comp_flag[ci] == 1 else vs_p
            gb = float(np.mean(g_ts))
            vb = float(np.mean(v_ts))
            cov_gv = float(np.mean(gv_ts)) - gb * vb
            i_cell = float(np.mean(i_ts)) / n_e
            i_decomp = gb * (rev_6[ci] - vb) - cov_gv
            err = abs(i_cell - i_decomp) / max(abs(i_cell), 1.0)
            max_cov_err = max(max_cov_err, err)
            cov_summary[m][cname] = {
                "g_mean_nS": gb,
                "i_syn_per_cell_pA": i_cell,
                "cov_contrib_pA": -cov_gv,
            }

    i_9 = np.zeros((counts.shape[0], 9), dtype=np.float64)
    i_12 = np.zeros((counts.shape[0], 12), dtype=np.float64)
    for mi in range(3):
        i_9[:, 3 * mi + 0] = i_syn[:, mi, 0] + i_syn[:, mi, 3]
        i_9[:, 3 * mi + 1] = i_syn[:, mi, 1] + i_syn[:, mi, 4]
        i_9[:, 3 * mi + 2] = i_syn[:, mi, 2] + i_syn[:, mi, 5]
        i_12[:, 4 * mi + 0] = i_syn[:, mi, 0]
        i_12[:, 4 * mi + 1] = i_syn[:, mi, 3]
        i_12[:, 4 * mi + 2] = i_syn[:, mi, 1] + i_syn[:, mi, 4]
        i_12[:, 4 * mi + 3] = i_syn[:, mi, 2] + i_syn[:, mi, 5]

    max_decomp_err = 0.0

    def _score_lfp(i_arr: np.ndarray, k_map: dict[str, np.ndarray]) -> dict:
        nonlocal max_decomp_err
        i_1ms = rws.bin_1ms_post_discard(i_arr, s1q.DT_MS, DISCARD_S)
        _, f_r = rws.dpss_rfft(i_1ms)
        f_s = f_r[:, :, 1:151, :]
        s_real = np.einsum("wkfi,wkfj->wfij", f_s, f_s.conj()) / float(f_s.shape[1])
        u_dim = i_arr.shape[1]
        out_r = {}
        if u_dim == 9:
            for ref_name in cl1.CL1_FIXED_REFERENCES:
                sc_f = n0r.score_forward_power(s_real, k_map[ref_name])
                max_decomp_err = max(max_decomp_err, float(sc_f["decomp_rel_err"]))
                out_r[ref_name] = {k: sc_f[k] for k in ("r_ab", "r_gm", "r_proto", "mid_gamma", "crossing_2se", "halves_agree")}
            return out_r

        # 12-ch compartment-matched projection (4 channels per module S/M/D)
        s_mean = s_real.mean(axis=0)
        idx_u = np.arange(u_dim)
        s_diag = np.zeros_like(s_mean)
        s_diag[:, idx_u, idx_u] = s_mean[:, idx_u, idx_u]
        within_m = np.zeros((u_dim, u_dim), dtype=bool)
        for b in range(3):
            within_m[4 * b : 4 * (b + 1), 4 * b : 4 * (b + 1)] = True
        within_m[idx_u, idx_u] = False
        inter_m = ~within_m
        inter_m[idx_u, idx_u] = False

        b_ab = (s1q.FREQS >= 10.0) & (s1q.FREQS <= 30.0)
        b_gm = (s1q.FREQS >= 50.0) & (s1q.FREQS <= 150.0)
        tgt_ab = n0r.sc.PROTO[:, b_ab].mean(axis=1)
        tgt_gm = n0r.sc.PROTO[:, b_gm].mean(axis=1)
        mid_sel = (n0r.mf.CHANNELS >= -0.2) & (n0r.mf.CHANNELS <= 0.0)

        for ref_name in cl1.CL1_FIXED_REFERENCES:
            k_ref = k_map[ref_name]
            p_win = np.einsum("cfi,wfij,cfj->wcf", k_ref, s_real, k_ref.conj()).real
            p_full = p_win.mean(axis=0)
            p_diag = np.einsum("cfi,fij,cfj->cf", k_ref, s_diag, k_ref.conj()).real
            p_cw = np.einsum("cfi,fij,cfj->cf", k_ref, s_mean * within_m[None], k_ref.conj()).real
            p_ci = np.einsum("cfi,fij,cfj->cf", k_ref, s_mean * inter_m[None], k_ref.conj()).real
            d_err = float(np.max(np.abs(p_full - (p_diag + p_cw + p_ci))) / max(1.0, float(np.max(np.abs(p_full)))))
            max_decomp_err = max(max_decomp_err, d_err)
            r_full = p_full / np.maximum(p_full.max(axis=0, keepdims=True), 1e-30)
            out_r[ref_name] = {
                "r_ab": float(n0r.sim.pearson(r_full[:, b_ab].mean(axis=1), tgt_ab)),
                "r_gm": float(n0r.sim.pearson(r_full[:, b_gm].mean(axis=1), tgt_gm)),
                "r_proto": float(n0r._r_over_bins_target(r_full, n0r.sc.PROTO)),
                "mid_gamma": float(r_full[np.ix_(mid_sel, b_gm)].mean()),
            }
        return out_r

    lfp_9 = _score_lfp(i_9, kernels_9)
    lfp_12 = _score_lfp(i_12, kernels_12)

    return {
        "arm": arm,
        "seed": seed,
        "rates_hz": rates_mean_hz,
        "spike_ab_power": {f"{m}_E": float(sp_spec["ab_power"][keys.index(f"{m}_E")]) for m in s1q.MODULES},
        "spike_gm_power": {f"{m}_E": float(sp_spec["gm_power"][keys.index(f"{m}_E")]) for m in s1q.MODULES},
        "v_s_mean_mV": {m: float(np.mean(vs[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "v_d_mean_mV": {m: float(np.mean(vd[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "iax_solved_rms_pA": {m: float(np.sqrt(np.mean(iax_sol[i0:, mi] ** 2))) for mi, m in enumerate(s1q.MODULES)},
        "iax_raw_rms_pA": {m: float(np.sqrt(np.mean(iax_raw[i0:, mi] ** 2))) for mi, m in enumerate(s1q.MODULES)},
        "iax_active_rms_pA": {m: float(np.sqrt(np.mean(iax_act[i0:, mi] ** 2))) for mi, m in enumerate(s1q.MODULES)},
        "cov_identity_max_rel_err": max_cov_err,
        "max_decomp_rel_err": max_decomp_err,
        "cov_layers_AMPA": {m: {"soma": cov_summary[m]["AMPA_soma"], "dend": cov_summary[m]["AMPA_dend"]} for m in s1q.MODULES},
        "transfer": transfer,
        "freq_transfer": freq_tr,
        "lfp_9ch_tier2": lfp_9,
        "lfp_12ch_comp": lfp_12,
        "mem": rec["mem"],
        "wall_s": rec["wall_s"],
        "u_m_pA": u_m,
        "u_s_pA": u_s,
    }


def _audit_probe_vs_q00(per_arm_a0: list[dict]) -> dict:
    """Compare A0_B0_C0 (A_tone=2.5 pA) vs unperturbed Tier 2 Q00 across paired seeds s1..s8."""
    i0 = int(round(DISCARD_S * 1000.0 / s1q.DT_MS))
    q00_rates = {m: [] for m in s1q.MODULES}
    a0_rates = {m: [] for m in s1q.MODULES}
    for s_idx, s in enumerate(SEEDS):
        q_tag = t2r.run_tag("Q00", s, T_PROD_S)
        q_rec = json.loads((TIER2_OUT / f"{q_tag}.json").read_text(encoding="utf-8"))
        with np.load(TIER2_OUT / f"{q_tag}.npz") as z:
            counts = z["counts"]
            keys = [str(k) for k in z["block_keys"]]
        dur_s = (counts.shape[0] - i0) * (s1q.DT_MS / 1000.0)
        for m in s1q.MODULES:
            r_q = float(counts[i0:, keys.index(f"{m}_E")].sum() / (int(q_rec["sizes"][m]["E"]) * dur_s))
            q00_rates[m].append(r_q)
            a0_rates[m].append(per_arm_a0[s_idx]["rates_hz"][f"{m}_E"])

    per_layer = {}
    max_rel = 0.0
    for m in s1q.MODULES:
        qa = np.array(q00_rates[m], dtype=np.float64)
        aa = np.array(a0_rates[m], dtype=np.float64)
        rel = float(abs(np.mean(aa) - np.mean(qa)) / max(abs(np.mean(qa)), 1e-12))
        max_rel = max(max_rel, rel)
        per_layer[f"{m}_E"] = {
            "q00_mean_hz": float(np.mean(qa)),
            "a0_b0_c0_mean_hz": float(np.mean(aa)),
            "paired_diff": cl1._paired_contrast_stats(aa - qa),
            "rel_mean_distortion": rel,
        }
    return {
        "n_paired": len(SEEDS),
        "per_layer": per_layer,
        "max_rel_mean_distortion": max_rel,
        "lt_5pct": bool(max_rel < 0.05),
    }


def analyze_stage1() -> dict:
    """Analyze all 16 verified 8.0 s Stage 1 runs and write stage1_summary.json."""
    kernels_9, kirch9, kernels_12, kirch12 = s1q._load_or_build_kernels(s1q.OUT_SMOKE)
    k9_d = {
        "unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"],
        "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"],
    }

    runs: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    max_probe_diff = 0.0
    for s in SEEDS:
        r0 = _analyze_single_prod("A0_B0_C0", s, k9_d, kernels_12)
        r1 = _analyze_single_prod("A1_B0_C0", s, k9_d, kernels_12)
        max_probe_diff = max(
            max_probe_diff,
            float(np.max(np.abs(r0.pop("u_m_pA") - r1.pop("u_m_pA")))),
            float(np.max(np.abs(r0.pop("u_s_pA") - r1.pop("u_s_pA")))),
        )
        runs["A0_B0_C0"].append(r0)
        runs["A1_B0_C0"].append(r1)

    probe_q00 = _audit_probe_vs_q00(runs["A0_B0_C0"])
    stop_triggered = not probe_q00["lt_5pct"]

    def _pair_arr(fn) -> tuple[np.ndarray, np.ndarray]:
        a0 = np.array([fn(x) for x in runs["A0_B0_C0"]], dtype=np.float64)
        a1 = np.array([fn(x) for x in runs["A1_B0_C0"]], dtype=np.float64)
        return a0, a1

    g_ff_0, g_ff_1 = _pair_arr(lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"])
    g_sm_0, g_sm_1 = _pair_arr(lambda x: x["transfer"]["gamma_50_100"]["abs_G_SM"])
    dai_0, dai_1 = _pair_arr(lambda x: x["transfer"]["gamma_50_100"]["DAI_G"])
    outcome = s1q.classify_stage1_outcome(
        g_ff_1 - g_ff_0, g_sm_1 - g_sm_0, dai_1 - dai_0, stop_triggered=stop_triggered, alpha=0.05
    )

    def _contrast_pair(fn) -> dict:
        a0, a1 = _pair_arr(fn)
        return {
            "A0_B0_C0": n0r.summarize_series(a0.tolist()),
            "A1_B0_C0": n0r.summarize_series(a1.tolist()),
            "A1_minus_A0": cl1._paired_contrast_stats(a1 - a0),
        }

    co_reported = {
        "gamma_50_100": {
            "abs_G_MS": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"]),
            "abs_G_SM": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_G_SM"]),
            "abs_G_MM": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_G_MM"]),
            "abs_G_SS": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_G_SS"]),
            "abs_T_MS": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_T_MS"]),
            "abs_T_SM": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["abs_T_SM"]),
            "DAI_G": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["DAI_G"]),
            "DAI_T": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["DAI_T"]),
            "self_snr_M": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["self_snr_M"]),
            "self_snr_S": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["self_snr_S"]),
            "cross_snr_MS": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["cross_snr_MS"]),
            "cross_snr_SM": _contrast_pair(lambda x: x["transfer"]["gamma_50_100"]["cross_snr_SM"]),
        },
        "alpha_beta_10_30": {
            "abs_G_MS": _contrast_pair(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_MS"]),
            "abs_G_SM": _contrast_pair(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"]),
            "DAI_G": _contrast_pair(lambda x: x["transfer"]["alpha_beta_10_30"]["DAI_G"]),
            "abs_T_MS": _contrast_pair(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_T_MS"]),
            "abs_T_SM": _contrast_pair(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_T_SM"]),
        },
        "rates_hz": {f"{m}_E": _contrast_pair(lambda x, m=m: x["rates_hz"][f"{m}_E"]) for m in s1q.MODULES},
        "v_s_mean_mV": {m: _contrast_pair(lambda x, m=m: x["v_s_mean_mV"][m]) for m in s1q.MODULES},
        "v_d_mean_mV": {m: _contrast_pair(lambda x, m=m: x["v_d_mean_mV"][m]) for m in s1q.MODULES},
        "iax_solved_rms_pA": {m: _contrast_pair(lambda x, m=m: x["iax_solved_rms_pA"][m]) for m in s1q.MODULES},
        "S_E_AMPA_soma_g_nS": _contrast_pair(lambda x: x["cov_layers_AMPA"]["S"]["soma"]["g_mean_nS"]),
        "S_E_AMPA_soma_isyn_pA": _contrast_pair(lambda x: x["cov_layers_AMPA"]["S"]["soma"]["i_syn_per_cell_pA"]),
        "S_E_AMPA_soma_cov_pA": _contrast_pair(lambda x: x["cov_layers_AMPA"]["S"]["soma"]["cov_contrib_pA"]),
        "S_E_AMPA_dend_isyn_pA": _contrast_pair(lambda x: x["cov_layers_AMPA"]["S"]["dend"]["i_syn_per_cell_pA"]),
        "S_E_AMPA_dend_cov_pA": _contrast_pair(lambda x: x["cov_layers_AMPA"]["S"]["dend"]["cov_contrib_pA"]),
        "lfp_9ch_tier2": {
            rn: {obs: _contrast_pair(lambda x, rn=rn, obs=obs: x["lfp_9ch_tier2"][rn][obs]) for obs in ("r_ab", "r_gm")}
            for rn in cl1.CL1_FIXED_REFERENCES
        },
        "lfp_12ch_comp": {
            rn: {obs: _contrast_pair(lambda x, rn=rn, obs=obs: x["lfp_12ch_comp"][rn][obs]) for obs in ("r_ab", "r_gm")}
            for rn in cl1.CL1_FIXED_REFERENCES
        },
    }

    # Explicit falsifier dispositions F1-F3
    ph = outcome["primary_holm"]
    f1_pass = bool(ph["Delta_G_FF_gm"]["mean"] > 0.0 and ph["Delta_G_FF_gm"]["p_holm"] <= 0.05)
    f2_rev_supp = bool(
        (not f1_pass)
        and ph["Delta_DAI_MS_gm"]["mean"] > 0.0
        and ph["Delta_DAI_MS_gm"]["p_holm"] <= 0.05
        and outcome["reverse_transfer_Delta_G_SM_gm"]["mean"] < 0.0
        and outcome["reverse_transfer_Delta_G_SM_gm"]["p_perm_exact"] <= 0.05
    )
    f3_biophys = bool(
        co_reported["S_E_AMPA_soma_isyn_pA"]["A1_minus_A0"]["mean"] > 0.0
        and co_reported["S_E_AMPA_soma_isyn_pA"]["A1_minus_A0"]["p_perm_exact"] <= 0.05
    )

    all_runs = runs["A0_B0_C0"] + runs["A1_B0_C0"]
    max_cov_err = max(x["cov_identity_max_rel_err"] for x in all_runs)
    max_decomp_err = max(x["max_decomp_rel_err"] for x in all_runs)
    wall_totals = [x["wall_s"]["total"] for x in all_runs]
    vmhwm_vals = [x["mem"]["vmhwm_mb"] for x in all_runs]

    head_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    jf_head = subprocess.run(["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    gates = {
        "n_runs_16": len(all_runs) == 16,
        "probe_matched_across_arms": bool(max_probe_diff == 0.0),
        "probe_q00_non_distortion_lt_5pct": bool(probe_q00["lt_5pct"]),
        "cov_identity_ok": bool(max_cov_err < 1e-4),
        "decomp_rel_err_ok": bool(max_decomp_err < 1e-12),
        "kirchhoff_ok": bool(kirch9 < 1e-12 and kirch12 < 1e-12),
        "no_stop_state": bool(not stop_triggered),
    }
    gates["all_ok"] = bool(all(gates.values()))

    doc = {
        "schema": "jomission.cl1_t3_stage1.v1",
        "authorization": f"Owner authorized autonomous chain; sealed protocol at jomission@dev@{AUTH_COMMIT_SHORT}",
        "seal_doc": "docs/laminar_motif/SEAL_CL1_T3_STAGE1_2026-12-07.md",
        "jomission_analyze_sha": head_sha,
        "canonical_jaxfne_code_sha": s1q.PHASE_B_CODE_SHA,
        "canonical_jaxfne_head_sha": jf_head,
        "scope": {
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "n_runs": 16,
            "T_s": T_PROD_S,
            "discard_s": DISCARD_S,
            "dt_ms": s1q.DT_MS,
            "a_tone_pA": A_TONE_PA,
            "tests_routing_x_sst_interaction": False,
            "routing_x_sst_note": "Stage 1 tests Factor A (FF routing) only at baseline SST (B0, C0); routing x SST interaction is reserved for conditional Stage 2.",
        },
        "outcome": outcome,
        "falsifiers": {
            "F1_ff_gain_supported": f1_pass,
            "F2_dai_via_reverse_suppression_only": f2_rev_supp,
            "F3_realized_soma_ampa_biophysical_shift": f3_biophys,
        },
        "probe_non_distortion_vs_tier2_q00": probe_q00,
        "per_seed_paired_arrays": {
            "seeds": list(SEEDS),
            "A0_abs_G_MS_gm": g_ff_0.tolist(),
            "A1_abs_G_MS_gm": g_ff_1.tolist(),
            "A0_abs_G_SM_gm": g_sm_0.tolist(),
            "A1_abs_G_SM_gm": g_sm_1.tolist(),
            "A0_DAI_G_gm": dai_0.tolist(),
            "A1_DAI_G_gm": dai_1.tolist(),
        },
        "co_reported": co_reported,
        "per_arm_runs": runs,
        "resource_cost_observed": {
            "wall_total_s": n0r.summarize_series(wall_totals),
            "vmhwm_mb": n0r.summarize_series(vmhwm_vals),
        },
        "visualization": {
            "V0": "results/viz/lansa_cl1_tier3_stage1/jaxfne_network_hspice.png",
            "V1": "results/viz/lansa_cl1_tier3_stage1/raster_initial_1000ms.png",
            "V2": "results/viz/lansa_cl1_tier3_stage1/raster_final.png",
            "V3": "results/viz/lansa_cl1_tier3_stage1/atlas/index.html",
            "fig1": "results/viz/lansa_cl1_tier3_stage1/fig1_stage1_directional_transfer.png",
            "fig2": "results/viz/lansa_cl1_tier3_stage1/fig2_stage1_compartment_and_lfp.png",
        },
        "gates": {
            **gates,
            "max_probe_diff_pA": max_probe_diff,
            "max_cov_identity_rel_err": max_cov_err,
            "max_decomp_rel_err": max_decomp_err,
            "max_kirchhoff_err": float(max(kirch9, kirch12)),
        },
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(SUMMARY_OUT), "outcome": outcome["classification"], "gates": doc["gates"]}, indent=1), flush=True)
    return doc


def generate_viz(summary: dict | None = None) -> dict:
    """Generate V2 raster_final.png, fig1, fig2, and V3 atlas/index.html."""
    if summary is None:
        summary = json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # V2: 2000-3000 ms steady-state raster + unclipped S_E V_s/V_d
    panels = [("A0_B0_C0", 1), ("A1_B0_C0", 1), ("A0_B0_C0", 8), ("A1_B0_C0", 8)]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, (arm, seed) in enumerate(panels):
        tag = s1q.run_tag(arm, seed, T_PROD_S)
        rec = json.loads((OUT_PROD / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(OUT_PROD / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        t2r._draw_raster(axes[0, col], rec, arr, 2000.0, 3000.0)
        axes[0, col].set_title(f"{arm} (s{seed})", fontsize=8.8, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        sel = (t_ms >= 2000.0) & (t_ms < 3000.0)
        vs_t = arr["v_s_mean_mV"][sel, 0]
        vd_t = arr["v_d_mean_mV"][sel, 0]
        axes[1, col].plot(t_ms[sel], vs_t, lw=0.85, color="#1565c0", label="S_E V_s")
        axes[1, col].plot(t_ms[sel], vd_t, lw=0.85, color="#d81b60", alpha=0.85, label="S_E V_d")
        axes[1, col].axhline(s1q.V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-77.0, -50.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55, -50])
        axes[1, col].set_xticks([2200, 2400, 2600, 2800, 3000])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("S_E Mean V (mV)", fontsize=8.0)
    for p in s1q.POPS:
        axes[0, 0].scatter([], [], marker="|", color=s1q.TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("H_CL1_T3 Stage 1 V2 Steady-State Rasters & S_E Voltages (2000-3000 ms)", fontsize=10.2, fontweight="bold")
    ov_v2 = cl1f.check_text_overlaps(fig)
    if ov_v2:
        raise RuntimeError(f"V2 text overlap detected: {ov_v2}")
    v2_path = VIZ_DIR / "raster_final.png"
    fig.savefig(v2_path, dpi=200)
    plt.close(fig)

    # fig1: Directional transfer (paired G_MS/G_SM, DAI/T, freq-resolved)
    fig1, ax1 = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    ps = summary["per_seed_paired_arrays"]
    x_pos = np.array([0.0, 1.0, 2.2, 3.2])
    a0_ff, a1_ff = np.array(ps["A0_abs_G_MS_gm"]), np.array(ps["A1_abs_G_MS_gm"])
    a0_rv, a1_rv = np.array(ps["A0_abs_G_SM_gm"]), np.array(ps["A1_abs_G_SM_gm"])
    for i in range(len(SEEDS)):
        ax1[0].plot([0.0, 1.0], [a0_ff[i], a1_ff[i]], color="#2e7d32", alpha=0.4, lw=1.0)
        ax1[0].plot([2.2, 3.2], [a0_rv[i], a1_rv[i]], color="#1565c0", alpha=0.4, lw=1.0)
    means0 = [a0_ff.mean(), a1_ff.mean(), a0_rv.mean(), a1_rv.mean()]
    errs0 = [1.96 * a0_ff.std(ddof=1) / np.sqrt(8), 1.96 * a1_ff.std(ddof=1) / np.sqrt(8), 1.96 * a0_rv.std(ddof=1) / np.sqrt(8), 1.96 * a1_rv.std(ddof=1) / np.sqrt(8)]
    ax1[0].errorbar(x_pos, means0, yerr=errs0, fmt="o", color="#111111", capsize=4, zorder=5)
    ax1[0].set_xticks(x_pos, ["FF A0", "FF A1", "REV A0", "REV A1"], fontsize=8.0)
    ax1[0].set_ylabel("|G(f)| (Hz/pA)", fontsize=8.5)
    ph = summary["outcome"]["primary_holm"]
    ax1[0].set_title(f"A: Absolute FF vs REV (50-100 Hz)\np_holm(FF)={ph['Delta_G_FF_gm']['p_holm']:.4f}", fontsize=8.6, fontweight="bold")
    ax1[0].grid(alpha=0.25)

    d0, d1 = np.array(ps["A0_DAI_G_gm"]), np.array(ps["A1_DAI_G_gm"])
    for i in range(len(SEEDS)):
        ax1[1].plot([0.0, 1.0], [d0[i], d1[i]], color="#6a1b9a", alpha=0.45, lw=1.0)
    ax1[1].errorbar([0.0, 1.0], [d0.mean(), d1.mean()], yerr=[1.96 * d0.std(ddof=1) / np.sqrt(8), 1.96 * d1.std(ddof=1) / np.sqrt(8)], fmt="s", color="#111111", capsize=4, zorder=5)
    ax1[1].axhline(0.0, color="#666666", ls="--", lw=0.8)
    ax1[1].set_xlim(-0.4, 1.4)
    ax1[1].set_ylim(-0.75, 1.05)
    ax1[1].set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax1[1].set_xticks([0.0, 1.0], ["A0 (FF->dend)", "A1 (FF->soma)"], fontsize=8.0)
    ax1[1].set_ylabel("DAI_{M->S} (50-100 Hz)", fontsize=8.5)
    ax1[1].set_title(f"B: Directional Asymmetry\np_holm(DAI)={ph['Delta_DAI_MS_gm']['p_holm']:.4f}", fontsize=8.6, fontweight="bold")
    ax1[1].grid(alpha=0.25)

    fm = np.array(summary["per_arm_runs"]["A0_B0_C0"][0]["freq_transfer"]["F_M_hz"])
    fs = np.array(summary["per_arm_runs"]["A0_B0_C0"][0]["freq_transfer"]["F_S_hz"])
    gms_a0 = np.array([r["freq_transfer"]["abs_G_MS_by_f"] for r in summary["per_arm_runs"]["A0_B0_C0"]])
    gms_a1 = np.array([r["freq_transfer"]["abs_G_MS_by_f"] for r in summary["per_arm_runs"]["A1_B0_C0"]])
    gsm_a1 = np.array([r["freq_transfer"]["abs_G_SM_by_f"] for r in summary["per_arm_runs"]["A1_B0_C0"]])
    ax1[2].errorbar(fm, gms_a0.mean(axis=0), yerr=gms_a0.std(axis=0, ddof=1), fmt="o--", ms=3.5, color="#777777", label="|G_{M->S}| A0")
    ax1[2].errorbar(fm, gms_a1.mean(axis=0), yerr=gms_a1.std(axis=0, ddof=1), fmt="o-", ms=3.5, color="#2e7d32", label="|G_{M->S}| A1")
    ax1[2].errorbar(fs, gsm_a1.mean(axis=0), yerr=gsm_a1.std(axis=0, ddof=1), fmt="s-", ms=3.2, color="#1565c0", label="|G_{S->M}| A1")
    ax1[2].set_xlabel("Frequency (Hz)", fontsize=8.5)
    ax1[2].set_ylabel("|G(f)| (Hz/pA)", fontsize=8.5)
    ax1[2].set_title("C: Frequency-Resolved Transfer (Mean +/- SD)", fontsize=8.6, fontweight="bold")
    ax1[2].legend(fontsize=7.3, frameon=True, loc="upper right")
    ax1[2].grid(alpha=0.25)
    ov_f1 = cl1f.check_text_overlaps(fig1)
    if ov_f1:
        raise RuntimeError(f"fig1 text overlap detected: {ov_f1}")
    fig1_path = VIZ_DIR / "fig1_stage1_directional_transfer.png"
    fig1.savefig(fig1_path, dpi=200)
    plt.close(fig1)

    # fig2: Compartment I_syn / -Cov, firing rates / I_ax_solved, dual-ref LFP
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)
    co = summary["co_reported"]
    lbls_a = ["S AMPA_s\nI_syn", "S AMPA_s\n-Cov", "S AMPA_d\nI_syn", "S AMPA_d\n-Cov"]
    vals_a0 = [co["S_E_AMPA_soma_isyn_pA"]["A0_B0_C0"]["mean"], co["S_E_AMPA_soma_cov_pA"]["A0_B0_C0"]["mean"], co["S_E_AMPA_dend_isyn_pA"]["A0_B0_C0"]["mean"], co["S_E_AMPA_dend_cov_pA"]["A0_B0_C0"]["mean"]]
    vals_a1 = [co["S_E_AMPA_soma_isyn_pA"]["A1_B0_C0"]["mean"], co["S_E_AMPA_soma_cov_pA"]["A1_B0_C0"]["mean"], co["S_E_AMPA_dend_isyn_pA"]["A1_B0_C0"]["mean"], co["S_E_AMPA_dend_cov_pA"]["A1_B0_C0"]["mean"]]
    xa = np.arange(4)
    ax2[0].bar(xa - 0.18, vals_a0, width=0.36, color="#90a4ae", label="A0_B0_C0")
    ax2[0].bar(xa + 0.18, vals_a1, width=0.36, color="#2e7d32", label="A1_B0_C0")
    ax2[0].axhline(0.0, color="#444444", lw=0.7)
    ax2[0].set_xticks(xa, lbls_a, fontsize=7.6)
    ax2[0].set_ylabel("Current per E cell (pA)", fontsize=8.3)
    ax2[0].set_title("A: S_E AMPA Realized Charge & -Cov(g,V)", fontsize=8.5, fontweight="bold")
    ax2[0].legend(fontsize=7.3, frameon=True)
    ax2[0].grid(alpha=0.25, axis="y")

    xb = np.arange(3)
    r0 = [co["rates_hz"][f"{m}_E"]["A0_B0_C0"]["mean"] for m in s1q.MODULES]
    r1 = [co["rates_hz"][f"{m}_E"]["A1_B0_C0"]["mean"] for m in s1q.MODULES]
    ax2[1].bar(xb - 0.18, r0, width=0.36, color="#90a4ae", label="A0_B0_C0")
    ax2[1].bar(xb + 0.18, r1, width=0.36, color="#1565c0", label="A1_B0_C0")
    ax2[1].set_xticks(xb, ["S_E", "M_E", "D_E"], fontsize=8.2)
    ax2[1].set_ylabel("Mean Firing Rate (Hz)", fontsize=8.3)
    ax2[1].set_title("B: E-Cell Firing Rates (s1..s8)", fontsize=8.5, fontweight="bold")
    ax2[1].legend(fontsize=7.3, frameon=True)
    ax2[1].grid(alpha=0.25, axis="y")

    xc = np.arange(4)
    lfp_lbls = ["gt200\nr_ab", "gt200\nr_gm", "unip\nr_ab", "unip\nr_gm"]
    lfp_a0 = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_ab"]["A0_B0_C0"]["mean"], co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_gm"]["A0_B0_C0"]["mean"], co["lfp_12ch_comp"]["unipolar_inf"]["r_ab"]["A0_B0_C0"]["mean"], co["lfp_12ch_comp"]["unipolar_inf"]["r_gm"]["A0_B0_C0"]["mean"]]
    lfp_a1 = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_ab"]["A1_B0_C0"]["mean"], co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_gm"]["A1_B0_C0"]["mean"], co["lfp_12ch_comp"]["unipolar_inf"]["r_ab"]["A1_B0_C0"]["mean"], co["lfp_12ch_comp"]["unipolar_inf"]["r_gm"]["A1_B0_C0"]["mean"]]
    ax2[2].bar(xc - 0.18, lfp_a0, width=0.36, color="#90a4ae", label="A0_B0_C0")
    ax2[2].bar(xc + 0.18, lfp_a1, width=0.36, color="#6a1b9a", label="A1_B0_C0")
    ax2[2].axhline(0.0, color="#444444", lw=0.7)
    ax2[2].axhline(0.6, color="#c62828", ls="--", lw=0.8)
    ax2[2].set_xticks(xc, lfp_lbls, fontsize=7.6)
    ax2[2].set_ylabel("LFP Motif Correlation r", fontsize=8.3)
    ax2[2].set_title("C: 12-ch Dual-Ref Forward LFP", fontsize=8.5, fontweight="bold")
    ax2[2].legend(fontsize=7.3, frameon=True)
    ax2[2].grid(alpha=0.25, axis="y")
    ov_f2 = cl1f.check_text_overlaps(fig2)
    if ov_f2:
        raise RuntimeError(f"fig2 text overlap detected: {ov_f2}")
    fig2_path = VIZ_DIR / "fig2_stage1_compartment_and_lfp.png"
    fig2.savefig(fig2_path, dpi=200)
    plt.close(fig2)

    # V3: HTML atlas
    atlas_p = VIZ_DIR / "atlas" / "index.html"
    atlas_p.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>H_CL1_T3 Stage 1 Atlas</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1200px;color:#1a1a1a}}img{{max-width:100%;border:1px solid #ccc;margin:8px 0 20px 0}}pre{{background:#f6f8fa;padding:12px;border-radius:6px}}</style>
</head>
<body>
<h1>H_CL1_T3 Stage 1 Atlas (Factor A: FF Compartmental Routing)</h1>
<p><strong>Outcome:</strong> {summary['outcome']['classification']} | <strong>Authorization:</strong> {summary['authorization']}</p>
<h2>V0 Schematic &amp; V1/V2 Rasters</h2>
<img src="../jaxfne_network_hspice.png" alt="V0 schematic">
<img src="../raster_initial_1000ms.png" alt="V1 raster">
<img src="../raster_final.png" alt="V2 raster">
<h2>V3 Diagnostics</h2>
<img src="../fig1_stage1_directional_transfer.png" alt="Fig 1">
<img src="../fig2_stage1_compartment_and_lfp.png" alt="Fig 2">
<h2>Gates</h2>
<pre>{json.dumps(summary['gates'], indent=2)}</pre>
</body></html>
"""
    atlas_p.write_text(html, encoding="utf-8")
    return {"V2": str(v2_path), "fig1": str(fig1_path), "fig2": str(fig2_path), "V3": str(atlas_p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("wave", "analyze", "viz", "all"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.mode in ("wave", "all"):
        run_wave(args.workers)
    summary = None
    if args.mode in ("analyze", "all"):
        summary = analyze_stage1()
        if not summary["gates"]["all_ok"]:
            sys.exit(1)
    if args.mode in ("viz", "all"):
        res = generate_viz(summary)
        print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
