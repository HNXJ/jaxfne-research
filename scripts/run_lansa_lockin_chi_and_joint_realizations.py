#!/usr/bin/env python3
"""LANSA Lock-In Shunting Audit & Chi-Guided Joint Alpha/Beta-Gamma Realizations:
1. Part 1: High-SNR 9-tone sinusoidal lock-in demodulation of 9x9 G_cl(omega) at ~20 Hz and ~60 Hz
   for MS0_baseline and MS4_combined_mode_selective (seed=0, 10 s eval), comparing open-loop
   chi_ol_dc vs. conductance-shunted chi_ol_shunt against G_cl_lockin.
2. Part 2: Chi-guided constrained spiking realizations (J0..J3, N=1200, n=3 seeds [0, 1, 2],
   ZERO spectral optimization on AdEx weights), evaluating blind V1 LFP, firing-rate spectra,
   and dominant-mode spatial loading.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_adex_transfer_and_area_residuals import _fit_gain_bounded_m0  # noqa: E402
from run_lansa_complex_L_and_operator_swaps import (  # noqa: E402
    POP9,
    POP9_INDEX,
    _build_M_syn_9x9,
)
from run_lansa_mode_selective_and_ephaptic_sweep import (  # noqa: E402
    _apply_structured_adaptation,
    _mode_loading_ratios,
    _scale_ms_weights,
)
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    B_AB,
    B_GM40,
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    TGT_AB,
    TGT_GM40,
    _build_allen_mask_9x9,
    _e_layer_masks,
    _pearson,
    _score_power_map_full,
)

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lockin_chi_shunting_and_joint_realizations_v1.json"

F_AB_TONES = [18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.5, 22.0]
F_GM_TONES = [56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0]


def _make_lockin_probes(n_steps: int, dt_ms: float, discard_steps: int, amp_pA: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    """9 mutually orthogonal integer-cycle sinusoidal dual-tone probes (20 Hz band + 60 Hz band)."""
    t_s = (np.arange(n_steps, dtype=np.float64) - float(discard_steps)) * (dt_ms * 1e-3)
    probes = np.zeros((n_steps, 9), dtype=np.float32)
    for k in range(9):
        sig = amp_pA * (np.sin(2.0 * np.pi * F_AB_TONES[k] * t_s) + np.sin(2.0 * np.pi * F_GM_TONES[k] * t_s))
        probes[:, k] = sig.astype(np.float32)
    return probes, probes.astype(np.float64)


def _lockin_demod_matrix(
    rate_1ms: np.ndarray,
    u_1ms: np.ndarray,
    tones: list[float],
    off_tones: list[float],
) -> tuple[np.ndarray, float]:
    """Exact discrete Fourier lock-in demodulation returning G (9x9, Hz/nA) and diagonal SNR."""
    n_ms = rate_1ms.shape[0]
    t_s = np.arange(n_ms, dtype=np.float64) * 1e-3
    G = np.zeros((9, 9), dtype=np.complex128)
    diag_sig = []
    noise_vals = []
    r_zm = rate_1ms - np.mean(rate_1ms, axis=0, keepdims=True)
    for q in range(9):
        exp_q = np.exp(-2j * np.pi * tones[q] * t_s)
        U_q = (2.0 / float(n_ms)) * np.sum(u_1ms[:, q] * exp_q)
        for p in range(9):
            R_p = (2.0 / float(n_ms)) * np.sum(r_zm[:, p] * exp_q)
            G[p, q] = (R_p / U_q) * 1000.0  # Hz/nA
        diag_sig.append(abs(G[q, q]))
    for f_off in off_tones:
        exp_o = np.exp(-2j * np.pi * f_off * t_s)
        for p in range(9):
            R_o = (2.0 / float(n_ms)) * np.sum(r_zm[:, p] * exp_o)
            noise_vals.append(abs((R_o / 25.0) * 1000.0))
    snr = float(np.mean(diag_sig) / max(float(np.mean(noise_vals)), 1e-12))
    return G, snr


def _compute_mean_syn_conductance_nS(
    spec: dict[str, Any],
    w_arm: np.ndarray,
    rec_tau: tuple[float, float, float],
    r_cl: np.ndarray,
    ext_hz: dict[str, float],
) -> np.ndarray:
    """Mean per-cell total synaptic conductance (recurrent + external) in nS for shunting audit."""
    nct_all = [""] * spec["n_total"]
    for pname, sl in spec["pop_slices"].items():
        _, ct = pname.split("_")
        for idx in range(sl.start, sl.stop):
            nct_all[idx] = ct
    tau_s = np.asarray(rec_tau, dtype=np.float64) * 1e-3
    g_syn = np.zeros(spec["n_total"], dtype=np.float64)
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    rec = spec["edge_receptor"]
    for ei in range(w_arm.size):
        pre_i = int(pre[ei])
        post_i = int(post[ei])
        qi = POP9_INDEX[(spec["neuron_layer"][pre_i], nct_all[pre_i])]
        g_syn[post_i] += float(w_arm[ei]) * float(r_cl[qi]) * float(tau_s[int(rec[ei])])
    # External Poisson conductance
    for idx in range(spec["n_total"]):
        lay = spec["neuron_layer"][idx]
        g_syn[idx] += float(spec["ext_weight_nS"]) * float(ext_hz[lay]) * float(tau_s[0])
    return g_syn


def _part1_lockin_shunting_audit() -> dict[str, Any]:
    spec0 = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    dt_ms = 0.2
    duration_s = 11.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_eval_ms = int(round(eval_s * 1000.0))
    n_per_layer = 50
    delays = np.full(spec0["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec0["pop_slices"][f"{lay}_E"].start, spec0["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph_zero = ec.build_eph1_operators_for_emergence_spec(spec0, 0.0)
    R_zero = np.zeros_like(eph_zero["R_eph"])
    e_zero = np.zeros_like(eph_zero["e_op"])
    C_probe9 = np.zeros((spec0["n_total"], 12), dtype=np.float32)
    for pi, (lay, ct) in enumerate(POP9):
        C_probe9[spec0["pop_slices"][f"{lay}_{ct}"], pi] = 1.0

    probes_step, probes_64 = _make_lockin_probes(n_steps, dt_ms, discard_steps, amp_pA=25.0)
    q_lock = np.zeros((n_steps, 12), dtype=np.float32)
    q_lock[:, :9] = probes_step
    u_1ms = probes_64[discard_steps:].reshape(n_eval_ms, 5, 9).mean(axis=1)

    conds = {
        "MS0_baseline": {"rec_tau": (2.0, 5.0, 15.0), "structured_adapt": False, "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
        "MS4_combined_mode_selective": {"rec_tau": (2.0, 4.0, 28.0), "structured_adapt": True, "ext_hz": {"S": 950.0, "M": 1100.0, "D": 1050.0}},
    }

    out: dict[str, Any] = {}
    eye9 = np.eye(9, dtype=np.complex128)
    d_syn_s = em.DELAY_MS * 1e-3

    for cname, cfg in conds.items():
        print(f"  [Part 1] Running lock-in shunting audit for {cname}...", flush=True)
        w_arm = _scale_ms_weights(spec0, cname)
        params = _apply_structured_adaptation(spec0, spec0["params"], cfg["structured_adapt"])
        lam_vec = np.asarray([cfg["ext_hz"][lay] * (dt_ms / 1000.0) for lay in spec0["neuron_layer"]], dtype=np.float64)

        # 1. Closed-loop lock-in
        sim_cl = ec.simulate_adex_with_ephaptic_and_currents(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec0["edge_pre"],
            edge_post=spec0["edge_post"],
            edge_weight_nS=w_arm,
            edge_receptor=spec0["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec0["receptor_reversal_mV"],
            receptor_tau_ms=cfg["rec_tau"],
            I_ext_pA=np.zeros(spec0["n_total"], dtype=np.float32),
            ext_targets=spec0["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec0["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(51000),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=R_zero,
            C_eph=C_probe9,
            e_op=e_zero,
            alpha_eph=1.0,
            q_replay=q_lock,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec0),
        )
        sp_cl = sim_cl["spikes"][discard_steps:]
        rate_cl = np.zeros((n_eval_ms, 9), dtype=np.float64)
        r_cl = np.zeros(9, dtype=np.float64)
        for pi, (lay, ct) in enumerate(POP9):
            sl = spec0["pop_slices"][f"{lay}_{ct}"]
            n_p = sl.stop - sl.start
            rate_cl[:, pi] = sp_cl[:, sl].reshape(n_eval_ms, 5, n_p).sum(axis=(1, 2)) / (float(n_p) * 1e-3)
            r_cl[pi] = float(np.mean(rate_cl[:, pi]))

        G_cl_20, snr_20 = _lockin_demod_matrix(rate_cl, u_1ms, F_AB_TONES, [17.3, 22.7])
        G_cl_60, snr_60 = _lockin_demod_matrix(rate_cl, u_1ms, F_GM_TONES, [54.3, 65.7])

        M_syn, tau_by_q = _build_M_syn_9x9(spec0, w_arm, cfg["rec_tau"])
        I_rec_mean_pA = np.zeros(spec0["n_total"], dtype=np.float32)
        I_rec_nA = M_syn @ r_cl
        for pi, (lay, ct) in enumerate(POP9):
            I_rec_mean_pA[spec0["pop_slices"][f"{lay}_{ct}"]] = float(I_rec_nA[pi] * 1000.0)

        # 2. Open-loop DC-matched lock-in
        sim_ol_dc = ec.simulate_adex_with_ephaptic_and_currents(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec0["edge_pre"],
            edge_post=spec0["edge_post"],
            edge_weight_nS=np.zeros_like(w_arm),
            edge_receptor=spec0["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec0["receptor_reversal_mV"],
            receptor_tau_ms=cfg["rec_tau"],
            I_ext_pA=I_rec_mean_pA,
            ext_targets=spec0["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec0["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(52000),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=R_zero,
            C_eph=C_probe9,
            e_op=e_zero,
            alpha_eph=1.0,
            q_replay=q_lock,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec0),
        )
        sp_dc = sim_ol_dc["spikes"][discard_steps:]
        rate_dc = np.zeros((n_eval_ms, 9), dtype=np.float64)
        for pi, (lay, ct) in enumerate(POP9):
            sl = spec0["pop_slices"][f"{lay}_{ct}"]
            n_p = sl.stop - sl.start
            rate_dc[:, pi] = sp_dc[:, sl].reshape(n_eval_ms, 5, n_p).sum(axis=(1, 2)) / (float(n_p) * 1e-3)
        G_ol_dc_20, _ = _lockin_demod_matrix(rate_dc, u_1ms, F_AB_TONES, [17.3, 22.7])
        G_ol_dc_60, _ = _lockin_demod_matrix(rate_dc, u_1ms, F_GM_TONES, [54.3, 65.7])

        # 3. Open-loop DC + shunting-conductance matched lock-in
        g_syn_nS = _compute_mean_syn_conductance_nS(spec0, w_arm, cfg["rec_tau"], r_cl, cfg["ext_hz"])
        gL_new = np.asarray(params.gL_nS, dtype=np.float64) + g_syn_nS
        V_bar = -58.0
        EL_arr = np.asarray(params.EL_mV, dtype=np.float64)
        I_shunt_pA = (I_rec_mean_pA.astype(np.float64) + g_syn_nS * (V_bar - EL_arr)).astype(np.float32)
        params_shunt = params._replace(gL_nS=jax.numpy.asarray(gL_new.astype(np.float32)))

        sim_ol_sh = ec.simulate_adex_with_ephaptic_and_currents(
            params_shunt,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec0["edge_pre"],
            edge_post=spec0["edge_post"],
            edge_weight_nS=np.zeros_like(w_arm),
            edge_receptor=spec0["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec0["receptor_reversal_mV"],
            receptor_tau_ms=cfg["rec_tau"],
            I_ext_pA=I_shunt_pA,
            ext_targets=spec0["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec0["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(53000),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=R_zero,
            C_eph=C_probe9,
            e_op=e_zero,
            alpha_eph=1.0,
            q_replay=q_lock,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec0),
        )
        sp_sh = sim_ol_sh["spikes"][discard_steps:]
        rate_sh = np.zeros((n_eval_ms, 9), dtype=np.float64)
        for pi, (lay, ct) in enumerate(POP9):
            sl = spec0["pop_slices"][f"{lay}_{ct}"]
            n_p = sl.stop - sl.start
            rate_sh[:, pi] = sp_sh[:, sl].reshape(n_eval_ms, 5, n_p).sum(axis=(1, 2)) / (float(n_p) * 1e-3)
        G_ol_sh_20, _ = _lockin_demod_matrix(rate_sh, u_1ms, F_AB_TONES, [17.3, 22.7])
        G_ol_sh_60, _ = _lockin_demod_matrix(rate_sh, u_1ms, F_GM_TONES, [54.3, 65.7])

        def _pred_err(G_ol: np.ndarray, G_cl: np.ndarray, f_hz: float) -> dict[str, float]:
            chi_d = np.diag(np.diag(G_ol))
            omega = 2.0 * np.pi * f_hz
            H_rec = np.exp(-1j * omega * d_syn_s) / (1.0 + 1j * omega * tau_by_q)
            M_w = M_syn * H_rec[None, :]
            G_pred = np.linalg.inv(eye9 - chi_d @ M_w) @ chi_d
            full_err = float(np.linalg.norm(G_pred - G_cl) / max(float(np.linalg.norm(G_cl)), 1e-12))
            diag_err = float(np.linalg.norm(np.diag(G_pred) - np.diag(G_cl)) / max(float(np.linalg.norm(np.diag(G_cl))), 1e-12))
            return {"full_rel_frob": full_err, "diag_rel_frob": diag_err}

        out[cname] = {
            "lockin_snr_20Hz": snr_20,
            "lockin_snr_60Hz": snr_60,
            "mean_g_syn_nS_E": float(np.mean([g_syn_nS[spec0["pop_slices"][f"{l}_E"]].mean() for l in em.LAYERS])),
            "pred_dc_20Hz": _pred_err(G_ol_dc_20, G_cl_20, 20.0),
            "pred_shunt_20Hz": _pred_err(G_ol_sh_20, G_cl_20, 20.0),
            "pred_dc_60Hz": _pred_err(G_ol_dc_60, G_cl_60, 60.0),
            "pred_shunt_60Hz": _pred_err(G_ol_sh_60, G_cl_60, 60.0),
            "chi_dc_20Hz_S_E": float(abs(G_ol_dc_20[0, 0])),
            "chi_shunt_20Hz_S_E": float(abs(G_ol_sh_20[0, 0])),
            "chi_dc_20Hz_D_E": float(abs(G_ol_dc_20[6, 6])),
            "chi_shunt_20Hz_D_E": float(abs(G_ol_sh_20[6, 6])),
        }
        print(
            f"    {cname}: SNR(20/60)={snr_20:.1f}/{snr_60:.1f}, "
            f"20Hz full_err dc={out[cname]['pred_dc_20Hz']['full_rel_frob']:.3f} -> "
            f"shunt={out[cname]['pred_shunt_20Hz']['full_rel_frob']:.3f}",
            flush=True,
        )
    return out


def _scale_joint_weights(spec: dict[str, Any], jname: str, G_m0: np.ndarray) -> np.ndarray:
    if jname == "J0_MS4_baseline":
        return _scale_ms_weights(spec, "MS4_combined_mode_selective")

    nct_all = [""] * spec["n_total"]
    for pname, sl in spec["pop_slices"].items():
        _, ct = pname.split("_")
        for idx in range(sl.start, sl.stop):
            nct_all[idx] = ct
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    w = spec["edge_weight_nS"].copy()

    if jname == "J1_chi_balanced_op":
        w = _scale_ms_weights(spec, "MS4_combined_mode_selective")
        for ei in range(w.size):
            lp = nlay[int(pre[ei])]
            lq = nlay[int(post[ei])]
            cp = nct_all[int(pre[ei])]
            cq = nct_all[int(post[ei])]
            if lp == "D" and lq == "D" and cp == "PV" and cq == "E":
                w[ei] = spec["edge_weight_nS"][ei] * 0.5
        return w

    if jname in ("J2_laminar_EI_decoupled_rec", "J3_chi_guided_sparse_pathway"):
        g_active = G_m0[G_m0 > 1e-6]
        g_mean = float(np.mean(g_active)) if g_active.size > 0 else 1.0
        for ei in range(w.size):
            lp = nlay[int(pre[ei])]
            lq = nlay[int(post[ei])]
            cp = nct_all[int(pre[ei])]
            cq = nct_all[int(post[ei])]
            if lp == "S" and lq == "S":
                if cp == "E" and cq == "E":
                    w[ei] *= 1.8
                elif (cp == "E" and cq == "PV") or (cp == "PV" and cq == "E"):
                    w[ei] *= 2.2
                else:
                    w[ei] *= 1.5
            elif lp == "D" and lq == "D":
                if cp == "E" and cq == "E":
                    w[ei] *= 2.8
                elif (cp == "E" and cq == "SST") or (cp == "SST" and cq == "E"):
                    w[ei] *= 2.5
                elif cp == "PV" and cq == "E":
                    w[ei] *= 0.6
                else:
                    w[ei] *= 1.5
            elif (lp == "S" and lq == "D") or (lp == "D" and lq == "S"):
                w[ei] *= 0.25

            if jname == "J3_chi_guided_sparse_pathway":
                pi = POP9_INDEX[(lq, cq)]
                qi = POP9_INDEX[(lp, cp)]
                ratio = min(float(G_m0[pi, qi]) / max(g_mean, 1e-12), 2.0)
                w[ei] *= (0.5 + 0.75 * ratio)
        return w

    raise ValueError(f"Unknown jname={jname!r}")


def _part2_joint_realizations(pop_data: dict[str, dict[str, Any]], G_m0: np.ndarray) -> dict[str, Any]:
    conds = {
        "J0_MS4_baseline": {"rec_tau": (2.0, 4.0, 28.0), "s_ad": 0.3, "d_ad": 2.5, "ext_hz": {"S": 950.0, "M": 1100.0, "D": 1050.0}},
        "J1_chi_balanced_op": {"rec_tau": (2.0, 4.0, 28.0), "s_ad": 0.3, "d_ad": 2.5, "ext_hz": {"S": 950.0, "M": 1100.0, "D": 1450.0}},
        "J2_laminar_EI_decoupled_rec": {"rec_tau": (2.0, 4.0, 28.0), "s_ad": 0.3, "d_ad": 2.0, "ext_hz": {"S": 1050.0, "M": 1150.0, "D": 1550.0}},
        "J3_chi_guided_sparse_pathway": {"rec_tau": (2.0, 4.0, 28.0), "s_ad": 0.3, "d_ad": 2.0, "ext_hz": {"S": 1050.0, "M": 1150.0, "D": 1550.0}},
    }

    dt_ms = 0.2
    duration_s = 6.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_eval_ms = int(round(eval_s * 1000.0))
    n_per_layer = 50

    results: dict[str, Any] = {}
    for jname, cfg in conds.items():
        print(f"  [Part 2] Running {jname} (n=3 seeds)...", flush=True)
        seed_rows = []
        for seed in (0, 1, 2):
            spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=seed)
            w_arm = _scale_joint_weights(spec, jname, G_m0)
            a = np.asarray(spec["params"].a_nS, dtype=np.float32).copy()
            b = np.asarray(spec["params"].b_pA, dtype=np.float32).copy()
            sl_s = spec["pop_slices"]["S_E"]
            sl_d = spec["pop_slices"]["D_E"]
            a[sl_s] *= cfg["s_ad"]
            b[sl_s] *= cfg["s_ad"]
            a[sl_d] *= cfg["d_ad"]
            b[sl_d] *= cfg["d_ad"]
            params = spec["params"]._replace(a_nS=jax.numpy.asarray(a), b_pA=jax.numpy.asarray(b))

            delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
                for lay in em.LAYERS
            ])
            eph_zero = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
            lam_vec = np.asarray([cfg["ext_hz"][lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

            sim = ec.simulate_adex_with_ephaptic_and_currents(
                params,
                n_steps=n_steps,
                dt_ms=dt_ms,
                edge_pre=spec["edge_pre"],
                edge_post=spec["edge_post"],
                edge_weight_nS=w_arm,
                edge_receptor=spec["edge_receptor"],
                edge_delay_steps=delays,
                receptor_reversal_mV=spec["receptor_reversal_mV"],
                receptor_tau_ms=cfg["rec_tau"],
                I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
                ext_targets=spec["ext_targets"],
                ext_lambda=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]),
                ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(9700 + seed),
                sample_e_idx=sample_e_idx,
                shared_ext_frac=0.0,
                R_eph=eph_zero["R_eph"],
                C_eph=eph_zero["C_eph"],
                e_op=eph_zero["e_op"],
                alpha_eph=0.0,
                q_replay=None,
                record_q=False,
                e_layer_masks=_e_layer_masks(spec),
            )
            sp_eval = sim["spikes"][discard_steps:]
            log_errs = []
            e_rates = {}
            for pname, sl in spec["pop_slices"].items():
                lay, ct = pname.split("_")
                r_hz = float(sp_eval[:, sl].sum() / (eval_s * (sl.stop - sl.start)))
                if ct == "E":
                    e_rates[lay] = r_hz
                tgt_hz = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
                log_errs.append(abs(float(np.log(max(r_hz, 0.05) / tgt_hz))))

            lfp_res = ec.evaluate_endogenous_lfp_forward(
                sim["I_tot_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
            )
            sc = _score_power_map_full(lfp_res["P_endog"])

            # Laminar E firing-rate spectra (3 layers -> interpolated/compared on 3-point S/M/D template)
            rate_psd = []
            for lay in em.LAYERS:
                sl = spec["pop_slices"][f"{lay}_E"]
                n_e = sl.stop - sl.start
                r_1ms = sp_eval[:, sl].reshape(n_eval_ms, 5, n_e).sum(axis=(1, 2)) / (float(n_e) * 1e-3)
                fw_r, p_rr = signal.welch(r_1ms - np.mean(r_1ms), fs=1000.0, nperseg=512, noverlap=256)
                rate_psd.append(p_rr)
            rate_arr = np.asarray(rate_psd, dtype=np.float64)  # (3, n_f)
            ab_r = (fw_r >= 10.0) & (fw_r <= 30.0)
            gm_r = (fw_r >= 40.0) & (fw_r <= 100.0)
            tgt_3_ab = np.array([float(np.mean(TGT_AB[0:4])), float(np.mean(TGT_AB[4:8])), float(np.mean(TGT_AB[8:12]))])
            tgt_3_gm = np.array([float(np.mean(TGT_GM40[0:4])), float(np.mean(TGT_GM40[4:8])), float(np.mean(TGT_GM40[8:12]))])
            rate_r_ab = _pearson(rate_arr[:, ab_r].mean(axis=1), tgt_3_ab)
            rate_r_gm40 = _pearson(rate_arr[:, gm_r].mean(axis=1), tgt_3_gm)

            arr = np.asarray(sim["I_tot_1ms"][discard_ms:], dtype=np.float64)
            pop_curr = arr.reshape(arr.shape[0], 3, n_per_layer, 3).sum(axis=2).reshape(arr.shape[0], 9).T
            fw_c, _ = signal.welch(pop_curr[0], fs=1000.0, nperseg=512, noverlap=256)
            S_f = np.zeros((fw_c.size, 9, 9), dtype=np.complex128)
            for p in range(9):
                for q in range(p, 9):
                    _, cxy = signal.csd(pop_curr[p], pop_curr[q], fs=1000.0, nperseg=512, noverlap=256)
                    S_f[:, p, q] = cxy
                    S_f[:, q, p] = np.conj(cxy)
            ab_c = (fw_c >= 10.0) & (fw_c <= 30.0)
            gm_c = (fw_c >= 40.0) & (fw_c <= 100.0)
            S_adex_ab = np.mean(S_f[ab_c], axis=0)
            S_adex_gm = np.mean(S_f[gm_c], axis=0)
            load_ab = _mode_loading_ratios(S_adex_ab)
            load_gm = _mode_loading_ratios(S_adex_gm)

            seed_rows.append({
                "seed": seed,
                "all_finite": bool(sim["all_finite"]),
                "mean_abs_log_rate_err": float(np.mean(log_errs)),
                "S_E_hz": e_rates["S"],
                "M_E_hz": e_rates["M"],
                "D_E_hz": e_rates["D"],
                "V1_r_ab": sc["r_ab"],
                "V1_r_gm40": sc["r_gm40"],
                "V1_ds_ab": sc["ds_ab"],
                "V1_sd_gm40": sc["sd_gm40"],
                "rate_r_ab": rate_r_ab,
                "rate_r_gm40": rate_r_gm40,
                "u1_D_over_S_loading_ab": load_ab["u1_D_over_S_loading"],
                "u1_S_over_D_loading_gm40": load_gm["u1_S_over_D_loading"],
            })

        def _agg(k: str) -> dict[str, float]:
            vals = [float(r[k]) for r in seed_rows]
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=0))}

        results[jname] = {
            "mean_abs_log_rate_err": _agg("mean_abs_log_rate_err"),
            "S_E_hz": _agg("S_E_hz"),
            "D_E_hz": _agg("D_E_hz"),
            "V1_r_ab": _agg("V1_r_ab"),
            "V1_r_gm40": _agg("V1_r_gm40"),
            "V1_ds_ab": _agg("V1_ds_ab"),
            "V1_sd_gm40": _agg("V1_sd_gm40"),
            "rate_r_ab": _agg("rate_r_ab"),
            "rate_r_gm40": _agg("rate_r_gm40"),
            "u1_D_over_S_loading_ab": _agg("u1_D_over_S_loading_ab"),
            "u1_S_over_D_loading_gm40": _agg("u1_S_over_D_loading_gm40"),
            "seed_rows": seed_rows,
        }
        print(
            f"    {jname}: D_E={results[jname]['D_E_hz']['mean']:.2f}Hz, "
            f"LFP r_ab={results[jname]['V1_r_ab']['mean']:+.3f}, r_gm40={results[jname]['V1_r_gm40']['mean']:+.3f}, "
            f"rate r_ab={results[jname]['rate_r_ab']['mean']:+.3f}, r_gm40={results[jname]['rate_r_gm40']['mean']:+.3f}",
            flush=True,
        )
    return results


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    pop_data = {
        "V1_macaque": sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    }
    K_bars = {a: np.mean(np.asarray(pd["K_pop"], dtype=np.complex128), axis=0) for a, pd in pop_data.items()}
    allen_mask = _build_allen_mask_9x9()
    fit_g05 = _fit_gain_bounded_m0(K_bars, allen_mask, g_max=0.5, train_areas=("V1_macaque",), n_restarts=2, seed=20261261)

    part1 = _part1_lockin_shunting_audit()
    part2 = _part2_joint_realizations(pop_data, fit_g05["G"])

    res = {
        "schema_version": "lansa_lockin_chi_shunting_and_joint_realizations_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "part1_lockin_shunting_audit": part1,
        "part2_chi_guided_joint_realizations": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
