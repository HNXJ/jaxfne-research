#!/usr/bin/env python3
"""LANSA Realizability Audits & Spectrum-Blind GPU Spiking Transfer:
1. PSD preservation under sparsification/pair removal & hard-exclusion reoptimization
2. Dimensionless gain bounds G_ij = tau_i W_ij <= G_max, nonnormal abscissa/resolvent/kappa(V),
   acute vs. reoptimized ablations, and 3-fold LOAO holdout with absolute spectra & peaks
3. Spectrum-blind GPU AdEx spiking transfer (S0..S3, n=3 seeds) testing M0 pathway scaling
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
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import linearized_circuit_realizability as lcr  # noqa: E402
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "realizability_audit_and_spiking_transfer_v1.json"


def _build_allen_mask_9x9() -> np.ndarray:
    probs = em._allen_collapse_probs(include_vip=False)
    ctypes = ("E", "PV", "SST")
    pop9 = [(lay, ct) for lay in ("S", "M", "D") for ct in ctypes]
    mask = np.zeros((9, 9), dtype=bool)
    for i, (lq, cq) in enumerate(pop9):
        for j, (lp, cp) in enumerate(pop9):
            mask[i, j] = float(probs.get((lp, cp, lq, cq), 0.0)) > 0.0
    return mask


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.sqrt(np.sum(ac ** 2) * np.sum(bc ** 2)))
    return 0.0 if den < 1e-30 else float(np.sum(ac * bc) / den)


def _score_power_map_full(P_raw: np.ndarray) -> dict[str, float]:
    P = np.maximum(P_raw, 0.0)
    p_sup_ab = float(P[IDX_S, B_AB].mean())
    p_deep_ab = float(P[IDX_D, B_AB].mean())
    p_sup_gm = float(P[IDX_S, B_GM40].mean())
    p_deep_gm = float(P[IDX_D, B_GM40].mean())
    mu = P.mean(axis=0, keepdims=True)
    sd = np.maximum(P.std(axis=0, keepdims=True), 1e-12)
    R = (P - mu) / sd
    p_mean_f = P.mean(axis=0)
    return {
        "r_ab": _pearson(R[:, B_AB].mean(axis=1), TGT_AB),
        "r_gm40": _pearson(R[:, B_GM40].mean(axis=1), TGT_GM40),
        "ds_ab": float(p_deep_ab / max(p_sup_ab, 1e-30)),
        "sd_gm40": float(p_sup_gm / max(p_deep_gm, 1e-30)),
        "P_sup_ab": p_sup_ab,
        "P_deep_ab": p_deep_ab,
        "P_sup_gm40": p_sup_gm,
        "P_deep_gm40": p_deep_gm,
        "peak_freq_ab_hz": float(FREQS[B_AB][int(np.argmax(p_mean_f[B_AB]))]),
        "peak_freq_gm40_hz": float(FREQS[B_GM40][int(np.argmax(p_mean_f[B_GM40]))]),
    }


def _e_layer_masks(spec: dict[str, Any]) -> np.ndarray:
    masks = np.zeros((3, spec["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        masks[li, spec["pop_slices"][f"{lay}_E"]] = 1.0
    return masks


def _scale_spiking_weights(spec: dict[str, Any], arm_name: str) -> tuple[np.ndarray, dict[str, int]]:
    w = spec["edge_weight_nS"].copy()
    is_inh = spec["block_is_inh"][spec["edge_block"]]
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    # Map neuron index -> cell type ("E", "PV", "SST")
    nct = [""] * spec["n_total"]
    for pname, sl in spec["pop_slices"].items():
        _, ct = pname.split("_")
        for idx in range(sl.start, sl.stop):
            nct[idx] = ct

    if arm_name == "S0_baseline_L0":
        return w, {"all_baseline": int(w.size)}
    if arm_name == "S1_L5_global_R4":
        for ei in range(w.size):
            w[ei] *= 4.0 if is_inh[ei] else 8.0
        return w, {"all_global_scaled": int(w.size)}

    # M0 pathway transfer: scale the top pathways from G_max=2.0 linear circuit
    # (D_E->D_PV, D_PV->D_E, S_E->S_PV, S_PV->S_E, M_SST->D_PV, D_SST->D_E, D_E->D_E)
    m0_multipliers = {
        ("D", "E", "D", "PV"): 4.0,
        ("D", "PV", "D", "E"): 3.0,
        ("S", "E", "S", "PV"): 3.5,
        ("S", "PV", "S", "E"): 2.5,
        ("M", "SST", "D", "PV"): 3.5,
        ("D", "SST", "D", "E"): 3.0,
        ("D", "E", "D", "E"): 4.0,
    }
    if arm_name == "S3_M0_pathway_plus_M_local":
        m0_multipliers.update({
            ("M", "E", "M", "E"): 2.5,
            ("M", "E", "M", "PV"): 2.5,
            ("M", "PV", "M", "E"): 2.0,
        })

    counts: dict[str, int] = {f"{k[0]}_{k[1]}->{k[2]}_{k[3]}": 0 for k in m0_multipliers}
    for ei in range(w.size):
        p_idx = int(pre[ei])
        q_idx = int(post[ei])
        key = (nlay[p_idx], nct[p_idx], nlay[q_idx], nct[q_idx])
        if key in m0_multipliers:
            w[ei] *= m0_multipliers[key]
            counts[f"{key[0]}_{key[1]}->{key[2]}_{key[3]}"] += 1
    return w, counts


def _compute_realized_pair_coherencies(
    I_tot_1ms: np.ndarray,
    n_per_layer: int,
    discard_ms: int,
) -> dict[str, float]:
    """Compute realized population-summed current cross-coherencies for (6,7) and (5,7)."""
    arr = np.asarray(I_tot_1ms[discard_ms:], dtype=np.float64)
    pop_currents = arr.reshape(arr.shape[0], 3, n_per_layer, 3).sum(axis=2).reshape(arr.shape[0], 9).T

    freqs_w, pxx_mat = signal.welch(pop_currents, fs=1000.0, nperseg=512, noverlap=256, axis=1)
    ab_m = (freqs_w >= 10.0) & (freqs_w <= 30.0)
    gm_m = (freqs_w >= 40.0) & (freqs_w <= 100.0)

    def _pair_coh(i: int, j: int, fmask: np.ndarray) -> float:
        _, pxy = signal.csd(pop_currents[i], pop_currents[j], fs=1000.0, nperseg=512, noverlap=256)
        num = float(np.abs(np.mean(pxy[fmask])))
        den = float(np.sqrt(max(float(np.mean(pxx_mat[i, fmask])) * float(np.mean(pxx_mat[j, fmask])), 1e-30)))
        return num / den

    s_ab = np.mean(pxx_mat[:, ab_m], axis=1)
    s_gm = np.mean(pxx_mat[:, gm_m], axis=1)
    return {
        "coh_D_AMPA__D_PV_ab": _pair_coh(6, 7, ab_m),
        "coh_D_AMPA__D_PV_gm40": _pair_coh(6, 7, gm_m),
        "coh_M_SST__D_PV_ab": _pair_coh(5, 7, ab_m),
        "coh_M_SST__D_PV_gm40": _pair_coh(5, 7, gm_m),
        "S_I_ab_src_D_over_S": float(np.sum(s_ab[6:9]) / max(float(np.sum(s_ab[0:3])), 1e-30)),
        "S_I_gm_src_S_over_D": float(np.sum(s_gm[0:3]) / max(float(np.sum(s_gm[6:9])), 1e-30)),
    }


def _run_spiking_arm(
    arm_name: str,
    ext_hz: dict[str, float],
    pop_data: dict[str, dict[str, Any]],
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    dt_ms = 0.2
    duration_s = 8.0
    discard_ms = 2000
    n_per_layer = 50
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)

    seed_runs = []
    for seed in seeds:
        spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=seed)
        w_arm, scaled_counts = _scale_spiking_weights(spec, arm_name)
        delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(
                spec["pop_slices"][f"{lay}_E"].start,
                spec["pop_slices"][f"{lay}_E"].start + n_per_layer,
                dtype=np.int32,
            )
            for lay in em.LAYERS
        ])
        eph_ops = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
        lam_vec = np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

        sim = ec.simulate_adex_with_ephaptic_and_currents(
            spec["params"],
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=w_arm,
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
            alpha_eph=0.0,
            q_replay=None,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec),
            generic_noise_rms_pA=None,
            generic_noise_tau_ms=15.0,
            generic_noise_seed=777 + seed,
        )
        sp_eval = sim["spikes"][discard_steps:]
        pop_rates = {}
        log_errs = []
        for pname, sl in spec["pop_slices"].items():
            lay, ct = pname.split("_")
            r_hz = float(sp_eval[:, sl].sum() / (eval_s * (sl.stop - sl.start)))
            pop_rates[pname] = r_hz
            tgt_hz = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            log_errs.append(abs(float(np.log(max(r_hz, 0.05) / tgt_hz))))

        lfp_by_area = {}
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
            lfp_by_area[area] = _score_power_map_full(lfp_res["P_endog"])
            lfp_by_area[area]["cross_power_frac_ab"] = float(lfp_res["cross_power_frac_ab"])
            lfp_by_area[area]["cross_power_frac_gm40"] = float(lfp_res["cross_power_frac_gm40"])

        pair_coh = _compute_realized_pair_coherencies(sim["I_tot_1ms"], n_per_layer, discard_ms)
        seed_runs.append({
            "seed": seed,
            "all_finite": bool(sim["all_finite"]),
            "mean_abs_log_rate_err": float(np.mean(log_errs)),
            "pop_rates": pop_rates,
            "lfp_by_area": lfp_by_area,
            "realized_coherencies": pair_coh,
            "scaled_edge_counts": scaled_counts,
        })

    def _agg(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0}

    v1_ab = [r["lfp_by_area"]["V1_macaque"]["r_ab"] for r in seed_runs]
    v1_gm = [r["lfp_by_area"]["V1_macaque"]["r_gm40"] for r in seed_runs]
    return {
        "arm_name": arm_name,
        "ext_hz": ext_hz,
        "n_seeds": len(seed_runs),
        "all_finite": all(r["all_finite"] for r in seed_runs),
        "mean_abs_log_rate_err": _agg([r["mean_abs_log_rate_err"] for r in seed_runs]),
        "V1_r_ab": _agg(v1_ab),
        "V1_r_gm40": _agg(v1_gm),
        "V1_ds_ab": _agg([r["lfp_by_area"]["V1_macaque"]["ds_ab"] for r in seed_runs]),
        "V1_sd_gm40": _agg([r["lfp_by_area"]["V1_macaque"]["sd_gm40"] for r in seed_runs]),
        "V1_peak_freq_ab_hz": _agg([r["lfp_by_area"]["V1_macaque"]["peak_freq_ab_hz"] for r in seed_runs]),
        "V1_peak_freq_gm40_hz": _agg([r["lfp_by_area"]["V1_macaque"]["peak_freq_gm40_hz"] for r in seed_runs]),
        "coh_D_AMPA__D_PV_ab": _agg([r["realized_coherencies"]["coh_D_AMPA__D_PV_ab"] for r in seed_runs]),
        "coh_M_SST__D_PV_ab": _agg([r["realized_coherencies"]["coh_M_SST__D_PV_ab"] for r in seed_runs]),
        "S_I_ab_src_D_over_S": _agg([r["realized_coherencies"]["S_I_ab_src_D_over_S"] for r in seed_runs]),
        "S_I_gm_src_S_over_D": _agg([r["realized_coherencies"]["S_I_gm_src_S_over_D"] for r in seed_runs]),
        "seed_runs": seed_runs,
    }


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    src_hdp = inspect.getsource(ec.train_hdp_with_ephaptic)
    for forbidden in ("PROTO", "r_ab", "r_gm", "welch", "evaluate_blind_spectra"):
        if forbidden in src_hdp:
            raise RuntimeError(f"Anti-leakage violation: {forbidden!r}")

    t0 = time.perf_counter()
    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    pop_data = {
        area: sgf.draw_heterogeneous_macaque_population(
            area, CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210
        )
        for area in areas
    }
    k_pop_by_area = {area: pd["K_pop"] for area, pd in pop_data.items()}
    allen_mask = _build_allen_mask_9x9()

    print("[Part 1A] Auditing PSD preservation & hard-exclusion necessity...", flush=True)
    part1a = lcr.audit_psd_and_hard_exclusion_necessity(
        k_pop_by_area, FREQS, TGT_AB, TGT_GM40, CHANNELS, seed=20261211
    )

    print("[Part 1B] Running gain-bounded linear circuit audits (G_max sweep, nonnormality, acute vs reopt, LOAO)...", flush=True)
    part1b = lcr.fit_gain_bounded_linear_circuit_and_audits(
        k_pop_by_area, FREQS, TGT_AB, TGT_GM40, CHANNELS, allen_mask,
        g_max_grid=(0.5, 1.0, 2.0, 4.0), stability_margin_s=5.0, n_restarts=2, seed=20261211,
    )

    print("[Part 2] Running spectrum-blind GPU AdEx spiking transfer (S0..S3, n=3 seeds)...", flush=True)
    spiking_arms = {
        "S0_baseline_L0": {"S": 1200.0, "M": 1200.0, "D": 1200.0},
        "S1_L5_global_R4": {"S": 750.0, "M": 750.0, "D": 750.0},
        "S2_M0_pathway_transfer": {"S": 1100.0, "M": 1150.0, "D": 950.0},
        "S3_M0_pathway_plus_M_local": {"S": 1100.0, "M": 950.0, "D": 950.0},
    }
    part2 = {}
    for arm_name, ext_hz in spiking_arms.items():
        print(f"  Running {arm_name}...", flush=True)
        part2[arm_name] = _run_spiking_arm(arm_name, ext_hz, pop_data, seeds=(0, 1, 2))
        print(
            f"    {arm_name}: V1 r_ab={part2[arm_name]['V1_r_ab']['mean']:.3f}, "
            f"r_gm40={part2[arm_name]['V1_r_gm40']['mean']:.3f}, "
            f"log_rate_err={part2[arm_name]['mean_abs_log_rate_err']['mean']:.3f}",
            flush=True,
        )

    res = {
        "schema_version": "lansa_realizability_audit_and_spiking_transfer_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "backend": jax.default_backend(),
        "part1a_psd_and_hard_exclusion": part1a,
        "part1b_gain_bounded_linear_circuit_audits": part1b,
        "part2_spectrum_blind_spiking_transfer": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
