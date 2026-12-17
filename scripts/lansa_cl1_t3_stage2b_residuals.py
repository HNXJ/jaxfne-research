#!/usr/bin/env python3
"""Zero-simulation residual dissection of H_CL1_T3 Stage 2B (32 existing 8.0 s runs).

Part A: Exact M_E synaptic-channel decomposition of non-inverted T_{Iax,M <- r_S} (10-30 Hz).
Part B: Exact 12-ch forward LFP alpha-beta (10-30 Hz) laminar decomposition + descriptive weight scan.
"""
from __future__ import annotations

import json
import os
import sys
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
import lansa_cl1_t3_stage1_run as s1r  # noqa: E402
import lansa_cl1_t3_stage2b_run as s2b  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage2b_residuals" / "stage2b_residuals_summary.json"
FIG_PATH = ROOT / "results" / "viz" / "lansa_cl1_tier3_stage2b" / "fig3_stage2b_residual_dissection.png"

CH_NAMES = ("AMPA_soma", "GABA_PV_soma", "GABA_SST_soma", "AMPA_dend", "GABA_PV_dend", "GABA_SST_dend")
COMP_FLAG = (0, 0, 0, 1, 1, 1)  # 0=soma, 1=dendrite
SEEDS = tuple(range(1, 9))
ARMS = ("A0_Bsoma_C0", "A0_B0_C0", "A1_Bsoma_C0", "A1_B0_C0")


def passive_2comp_axial_tf(
    freqs_hz: np.ndarray, g_s_tot_nS: float, g_d_tot_nS: float, *, c_s_pF: float = 100.0, c_d_pF: float = 100.0, g_c_nS: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-comp axial-current transfer functions H_soma(w) = I_ax/I_s and H_dend(w) = I_ax/I_d."""
    om = 2.0 * np.pi * freqs_hz * 1e-3  # rad/ms
    y_s = g_s_tot_nS + 1j * om * c_s_pF
    y_d = g_d_tot_nS + 1j * om * c_d_pF
    det = (y_s + g_c_nS) * (y_d + g_c_nS) - g_c_nS * g_c_nS
    h_soma = -g_c_nS * y_d / det
    h_dend = +g_c_nS * y_s / det
    return h_soma, h_dend


def verify_passive_2comp_admittance_synthetic() -> dict:
    """Synthetic linear 2-comp ODE frequency-domain verification: H_soma*I_s + H_dend*I_d == I_ax."""
    n_ms = 8000
    t_s = np.arange(n_ms, dtype=np.float64) * 1e-3
    rng = np.random.default_rng(42)
    i_s = np.zeros(n_ms, dtype=np.float64)
    i_d = np.zeros(n_ms, dtype=np.float64)
    for k, f in enumerate(s1q.F_S_AB):
        i_s += 50.0 * np.cos(2.0 * np.pi * f * t_s + 0.3 * k)
        i_d += 35.0 * np.sin(2.0 * np.pi * f * t_s - 0.5 * k)
    i_s += 5.0 * rng.standard_normal(n_ms)
    i_d += 5.0 * rng.standard_normal(n_ms)

    gs, gd, cs, cd, gc = 25.0, 40.0, 100.0, 100.0, 20.0
    freqs = np.fft.rfftfreq(n_ms, d=1e-3)
    om = 2.0 * np.pi * freqs * 1e-3
    y_s = gs + 1j * om * cs
    y_d = gd + 1j * om * cd
    det = (y_s + gc) * (y_d + gc) - gc * gc
    Is_f = np.fft.rfft(i_s)
    Id_f = np.fft.rfft(i_d)
    Vs_f = ((y_d + gc) * Is_f + gc * Id_f) / det
    Vd_f = (gc * Is_f + (y_s + gc) * Id_f) / det
    Iax_exact_f = gc * (Vd_f - Vs_f)

    f_ab = np.asarray(s1q.F_S_AB, dtype=np.float64)
    idx = np.array([int(round(f / (1000.0 / n_ms))) for f in f_ab], dtype=np.int64)
    h_s, h_d = passive_2comp_axial_tf(f_ab, gs, gd, c_s_pF=cs, c_d_pF=cd, g_c_nS=gc)
    iax_tf = h_s * Is_f[idx] + h_d * Id_f[idx]
    rel_err = float(np.max(np.abs(iax_tf - Iax_exact_f[idx])) / np.max(np.abs(Iax_exact_f[idx])))
    if rel_err >= 1e-12:
        raise AssertionError(f"Synthetic passive admittance identity failed: rel_err={rel_err}")
    return {"max_rel_err": rel_err, "ok": True}


def _instrumental_transfer(y_1ms: np.ndarray, r_s_1ms: np.ndarray, u_s_1ms: np.ndarray, freqs: tuple[float, ...]) -> np.ndarray:
    step_ep = int(round(s1q.T_PERIOD_S * 1000.0))
    n_ep = int(y_1ms.size // step_ep)
    Yf = np.fft.rfft(y_1ms.reshape(n_ep, step_ep), axis=1)
    Rs = np.fft.rfft(r_s_1ms.reshape(n_ep, step_ep), axis=1)
    Us = np.fft.rfft(u_s_1ms.reshape(n_ep, step_ep), axis=1)
    idx = np.array([int(round(f / s1q.DF_HZ)) for f in freqs], dtype=np.int64)
    num = np.mean(Yf[:, idx] * np.conj(Us[:, idx]), axis=0)
    den = np.mean(Rs[:, idx] * np.conj(Us[:, idx]), axis=0)
    return num / np.where(np.abs(den) > 1e-18, den, 1e-18 + 0j)


def _signed_proj(c_vec: np.ndarray, ref_vec: np.ndarray) -> float:
    norm_ref = float(np.sqrt(np.sum(np.abs(ref_vec) ** 2)))
    return float(np.real(np.sum(c_vec * np.conj(ref_vec))) / max(norm_ref, 1e-30))


def run_dissection() -> dict:
    synth = verify_passive_2comp_admittance_synthetic()
    _, _, kernels_12, kirch12 = s1q._load_or_build_kernels(s1q.OUT_SMOKE)
    i0 = int(round(s2b.DISCARD_S * 1000.0 / s1q.DT_MS))
    n_post_1ms = int(round((s2b.T_PROD_S - s2b.DISCARD_S) * 1000.0))
    f_ab = np.asarray(s1q.F_S_AB, dtype=np.float64)
    b_ab = (s1q.FREQS >= 10.0) & (s1q.FREQS <= 30.0)
    tgt_ab = n0r.sc.PROTO[:, b_ab].mean(axis=1)
    ch_depths = n0r.mf.CHANNELS.astype(np.float64)

    # Layer-block masks on 12-ch source vector (S:0..3, M:4..7, D:8..11)
    m_s = np.zeros((12, 12), dtype=bool)
    m_s[0:4, 0:4] = True
    m_m = np.zeros((12, 12), dtype=bool)
    m_m[4:8, 4:8] = True
    m_d = np.zeros((12, 12), dtype=bool)
    m_d[8:12, 8:12] = True
    m_inter = ~(m_s | m_m | m_d)

    per_arm = {arm: [] for arm in ARMS}
    max_lfp_closure_err = 0.0

    for arm in ARMS:
        out_dir = s1r.OUT_PROD if arm in ("A0_B0_C0", "A1_B0_C0") else s2b.OUT_PROD
        for seed in SEEDS:
            tag = s1q.run_tag(arm, seed, s2b.T_PROD_S) if arm in ("A0_B0_C0", "A1_B0_C0") else s2b.run_tag_s2b(arm, seed, s2b.T_PROD_S)
            rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
            with np.load(out_dir / f"{tag}.npz") as z:
                counts, keys = z["counts"], [str(k) for k in z["block_keys"]]
                g_m, i_syn, iax_sol, u_s = z["g_mean_nS"], z["i_syn_sum_pA"], z["i_ax_solved_sum_pA"], z["u_s_pA"]

            counts_1ms = counts[i0:].reshape(n_post_1ms, 10, len(keys)).sum(axis=1)
            r_s_1ms = counts_1ms[:, keys.index("S_E")].astype(np.float64) / (float(rec["sizes"]["S"]["E"]) * 1e-3)
            u_s_1ms = u_s[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
            iax_m_1ms = iax_sol[i0:, 1].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)

            t_obs = _instrumental_transfer(iax_m_1ms, r_s_1ms, u_s_1ms, s1q.F_S_AB)
            gs_tot = 5.0 + float(np.sum(np.mean(g_m[i0:, 1, 0:3], axis=0)))
            gd_tot = 5.0 + float(np.sum(np.mean(g_m[i0:, 1, 3:6], axis=0)))
            h_s, h_d = passive_2comp_axial_tf(f_ab, gs_tot, gd_tot)

            ch_proj, ch_rms = {}, {}
            c_sum = np.zeros_like(t_obs)
            for ci, cname in enumerate(CH_NAMES):
                ic_1ms = i_syn[i0:, 1, ci].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
                t_c = _instrumental_transfer(ic_1ms, r_s_1ms, u_s_1ms, s1q.F_S_AB)
                c_vec = (h_d if COMP_FLAG[ci] == 1 else h_s) * t_c
                c_sum += c_vec
                ch_proj[cname] = _signed_proj(c_vec, t_obs)
                ch_rms[cname] = float(np.sqrt(np.mean(np.abs(c_vec) ** 2)))
            res_vec = t_obs - c_sum
            ch_proj["active_residual"] = _signed_proj(res_vec, t_obs)
            ch_rms["active_residual"] = float(np.sqrt(np.mean(np.abs(res_vec) ** 2)))

            # Part B: 12-ch LFP alpha-beta laminar residual decomposition
            i_12 = np.zeros((counts.shape[0], 12), dtype=np.float64)
            for mi in range(3):
                i_12[:, 4 * mi + 0] = i_syn[:, mi, 0]
                i_12[:, 4 * mi + 1] = i_syn[:, mi, 3]
                i_12[:, 4 * mi + 2] = i_syn[:, mi, 1] + i_syn[:, mi, 4]
                i_12[:, 4 * mi + 3] = i_syn[:, mi, 2] + i_syn[:, mi, 5]
            i_1ms = s1r.rws.bin_1ms_post_discard(i_12, s1q.DT_MS, s2b.DISCARD_S)
            _, f_r = s1r.rws.dpss_rfft(i_1ms)
            f_s = f_r[:, :, 1:151, :]
            s_mean = (np.einsum("wkfi,wkfj->wfij", f_s, f_s.conj()) / float(f_s.shape[1])).mean(axis=0)[b_ab]

            lfp_refs = {}
            for rn in cl1.CL1_FIXED_REFERENCES:
                kr = kernels_12[rn][:, b_ab, :]
                p_full = np.einsum("cfi,fij,cfj->cf", kr, s_mean, kr.conj()).real.mean(axis=1)
                p_s = np.einsum("cfi,fij,cfj->cf", kr, s_mean * m_s[None], kr.conj()).real.mean(axis=1)
                p_m = np.einsum("cfi,fij,cfj->cf", kr, s_mean * m_m[None], kr.conj()).real.mean(axis=1)
                p_d = np.einsum("cfi,fij,cfj->cf", kr, s_mean * m_d[None], kr.conj()).real.mean(axis=1)
                p_int = np.einsum("cfi,fij,cfj->cf", kr, s_mean * m_inter[None], kr.conj()).real.mean(axis=1)
                rel_err = float(np.max(np.abs(p_full - (p_s + p_m + p_d + p_int))) / max(float(np.max(np.abs(p_full))), 1.0))
                max_lfp_closure_err = max(max_lfp_closure_err, rel_err)
                lfp_refs[rn] = {
                    "p_full": p_full.tolist(), "p_S": p_s.tolist(), "p_M": p_m.tolist(), "p_D": p_d.tolist(), "p_inter": p_int.tolist(),
                    "r_full": float(n0r.sim.pearson(p_full, tgt_ab)),
                    "r_S": float(n0r.sim.pearson(p_s, tgt_ab)),
                    "r_M": float(n0r.sim.pearson(p_m, tgt_ab)),
                    "r_D": float(n0r.sim.pearson(p_d, tgt_ab)),
                }

            per_arm[arm].append({
                "seed": seed, "gs_tot_nS": gs_tot, "gd_tot_nS": gd_tot,
                "T_obs_rms_pA_per_Hz": float(np.sqrt(np.mean(np.abs(t_obs) ** 2))),
                "channel_proj_pA_per_Hz": ch_proj, "channel_rms_pA_per_Hz": ch_rms,
                "lfp_12ch_ab": lfp_refs,
            })

    # Summarize Part A across seeds
    part_a = {}
    for arm in ARMS:
        part_a[arm] = {
            "T_obs_rms": n0r.summarize_series([x["T_obs_rms_pA_per_Hz"] for x in per_arm[arm]]),
            "proj_pA_per_Hz": {k: n0r.summarize_series([x["channel_proj_pA_per_Hz"][k] for x in per_arm[arm]]) for k in (*CH_NAMES, "active_residual")},
            "rms_pA_per_Hz": {k: n0r.summarize_series([x["channel_rms_pA_per_Hz"][k] for x in per_arm[arm]]) for k in (*CH_NAMES, "active_residual")},
        }
    part_a_paired = {
        "A0_Bsoma_minus_Bdend_proj": {
            k: cl1._paired_contrast_stats(np.array([x["channel_proj_pA_per_Hz"][k] for x in per_arm["A0_Bsoma_C0"]]) - np.array([x["channel_proj_pA_per_Hz"][k] for x in per_arm["A0_B0_C0"]]))
            for k in ("AMPA_soma", "AMPA_dend", "GABA_PV_soma", "GABA_SST_dend", "active_residual")
        },
        "A1_Bsoma_minus_Bdend_proj": {
            k: cl1._paired_contrast_stats(np.array([x["channel_proj_pA_per_Hz"][k] for x in per_arm["A1_Bsoma_C0"]]) - np.array([x["channel_proj_pA_per_Hz"][k] for x in per_arm["A1_B0_C0"]]))
            for k in ("AMPA_soma", "AMPA_dend", "GABA_PV_soma", "GABA_SST_dend", "active_residual")
        },
    }

    # Summarize Part B & run DESCRIPTIVE / NONCAUSAL non-negative (w_S, w_M, w_D) simplex search
    part_b = {}
    grid = np.linspace(0.0, 1.0, 21)
    for rn in cl1.CL1_FIXED_REFERENCES:
        part_b[rn] = {}
        for arm in ARMS:
            p_full_m = np.mean([x["lfp_12ch_ab"][rn]["p_full"] for x in per_arm[arm]], axis=0)
            p_s_m = np.mean([x["lfp_12ch_ab"][rn]["p_S"] for x in per_arm[arm]], axis=0)
            p_m_m = np.mean([x["lfp_12ch_ab"][rn]["p_M"] for x in per_arm[arm]], axis=0)
            p_d_m = np.mean([x["lfp_12ch_ab"][rn]["p_D"] for x in per_arm[arm]], axis=0)
            p_int_m = np.mean([x["lfp_12ch_ab"][rn]["p_inter"] for x in per_arm[arm]], axis=0)

            best_r, best_w = -2.0, (0.0, 0.0, 0.0)
            for ws in grid:
                for wm in grid:
                    if ws + wm > 1.0 + 1e-12:
                        continue
                    wd = max(0.0, 1.0 - ws - wm)
                    if ws == 0.0 and wm == 0.0 and wd == 0.0:
                        continue
                    r_w = float(n0r.sim.pearson(ws * p_s_m + wm * p_m_m + wd * p_d_m, tgt_ab))
                    if r_w > best_r:
                        best_r, best_w = r_w, (round(float(ws), 3), round(float(wm), 3), round(float(wd), 3))

            tot_diag = float(np.sum(p_s_m) + np.sum(p_m_m) + np.sum(p_d_m))
            part_b[rn][arm] = {
                "r_full": n0r.summarize_series([x["lfp_12ch_ab"][rn]["r_full"] for x in per_arm[arm]]),
                "r_S_mean": float(n0r.sim.pearson(p_s_m, tgt_ab)),
                "r_M_mean": float(n0r.sim.pearson(p_m_m, tgt_ab)),
                "r_D_mean": float(n0r.sim.pearson(p_d_m, tgt_ab)),
                "z_pk_mm": {
                    "PROTO_ab": float(ch_depths[int(np.argmax(tgt_ab))]),
                    "full": float(ch_depths[int(np.argmax(p_full_m))]),
                    "S": float(ch_depths[int(np.argmax(p_s_m))]),
                    "M": float(ch_depths[int(np.argmax(p_m_m))]),
                    "D": float(ch_depths[int(np.argmax(p_d_m))]),
                },
                "diag_power_share": {
                    "S": float(np.sum(p_s_m) / tot_diag),
                    "M": float(np.sum(p_m_m) / tot_diag),
                    "D": float(np.sum(p_d_m) / tot_diag),
                },
                "descriptive_noncausal_max_r_nonneg_weights": {"max_r_ab": best_r, "weights_S_M_D": list(best_w), "reaches_0p60": bool(best_r >= 0.60)},
                "mean_profiles": {"p_full": p_full_m.tolist(), "p_S": p_s_m.tolist(), "p_M": p_m_m.tolist(), "p_D": p_d_m.tolist(), "p_inter": p_int_m.tolist()},
            }

    # Diagnostic figure fig3
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), constrained_layout=True)
    comp_keys = ("AMPA_soma", "AMPA_dend", "GABA_PV_soma", "GABA_SST_dend", "active_residual")
    comp_lbls = ["AMPA_s", "AMPA_d", "PV_s", "SST_d", "Active"]
    xc = np.arange(len(comp_keys))
    w = 0.20
    colors = ["#1565c0", "#90caf9", "#e65100", "#ffcc80"]
    for idx_a, (arm, lbl) in enumerate((("A0_Bsoma_C0", "A0_Bsoma"), ("A0_B0_C0", "A0_Bdend"), ("A1_Bsoma_C0", "A1_Bsoma"), ("A1_B0_C0", "A1_Bdend"))):
        vals = [part_a[arm]["proj_pA_per_Hz"][k]["mean"] for k in comp_keys]
        axes[0].bar(xc + (idx_a - 1.5) * w, vals, width=w, color=colors[idx_a], label=lbl)
    axes[0].axhline(0.0, color="#444444", lw=0.8)
    axes[0].set_xticks(xc, comp_lbls, fontsize=8.2)
    axes[0].set_ylabel("Signed Projection onto T_obs (pA/Hz)")
    axes[0].set_title("A: M_E Axial Current Decomposition (10-30 Hz)", fontsize=9.0, fontweight="bold")
    axes[0].legend(fontsize=7.4, frameon=True, loc="lower left")
    axes[0].grid(alpha=0.25, axis="y")

    pb_a0 = part_b["ref_guide_tube_200um"]["A0_B0_C0"]["mean_profiles"]
    def _norm(v):
        a = np.asarray(v, dtype=np.float64)
        return a / max(float(np.max(a)), 1e-30)
    axes[1].plot(ch_depths, _norm(tgt_ab), "k-", lw=2.2, label="Empirical PROTO_ab")
    axes[1].plot(ch_depths, _norm(pb_a0["p_full"]), "o-", color="#c62828", ms=3.5, lw=1.6, label=f"Full A0_Bdend (r={part_b['ref_guide_tube_200um']['A0_B0_C0']['r_full']['mean']:.2f})")
    axes[1].plot(ch_depths, _norm(pb_a0["p_S"]), "--", color="#1565c0", lw=1.3, label=f"S only (r={part_b['ref_guide_tube_200um']['A0_B0_C0']['r_S_mean']:.2f})")
    axes[1].plot(ch_depths, _norm(pb_a0["p_M"]), "--", color="#2e7d32", lw=1.3, label=f"M only (r={part_b['ref_guide_tube_200um']['A0_B0_C0']['r_M_mean']:.2f})")
    axes[1].plot(ch_depths, _norm(pb_a0["p_D"]), "--", color="#ef6c00", lw=1.3, label=f"D only (r={part_b['ref_guide_tube_200um']['A0_B0_C0']['r_D_mean']:.2f})")
    axes[1].set_xlabel("Cortical Depth Rel. Mid-L4 (mm)")
    axes[1].set_ylabel("Normalized 10-30 Hz Power")
    axes[1].set_ylim(-0.05, 1.28)
    axes[1].set_title("B: 12-ch gt200 Laminar Alpha-Beta Profiles", fontsize=9.0, fontweight="bold")
    axes[1].legend(fontsize=7.2, frameon=True, loc="upper left", ncol=2)
    axes[1].grid(alpha=0.25)

    fig.canvas.draw()
    ov = cl1f.check_text_overlaps(fig)
    if ov:
        raise RuntimeError(f"Stage 2B residual fig3 text overlap: {ov}")
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=200)
    plt.close(fig)

    gates = {
        "zero_new_simulations": True,
        "n_runs_analyzed_32": all(len(per_arm[a]) == 8 for a in ARMS),
        "synthetic_passive_admittance_ok": bool(synth["ok"]),
        "lfp_closure_ok": bool(max_lfp_closure_err < 1e-12),
        "kirchhoff_ok": bool(kirch12 < 1e-12),
        "fig_exists": bool(FIG_PATH.is_file()),
    }
    gates["all_ok"] = bool(all(gates.values()))

    doc = {
        "schema": "jomission.cl1_t3_stage2b_residuals.v1",
        "zero_new_simulations": True,
        "synthetic_passive_admittance": synth,
        "part_a_m_layer_dipole_decomposition": {"by_arm": part_a, "paired_bsoma_minus_bdend": part_a_paired},
        "part_b_lfp_12ch_ab_decomposition": part_b,
        "figure": str(FIG_PATH.relative_to(ROOT)),
        "gates": {**gates, "max_lfp_closure_rel_err": max_lfp_closure_err, "max_kirchhoff_err_12ch": float(kirch12)},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(OUT_JSON), "gates": doc["gates"]}, indent=1), flush=True)
    return doc


if __name__ == "__main__":
    res = run_dissection()
    if not res["gates"]["all_ok"]:
        sys.exit(1)
