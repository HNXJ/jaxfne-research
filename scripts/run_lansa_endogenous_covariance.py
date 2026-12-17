#!/usr/bin/env python3
"""GPU experiment: endogenous cross-cell source covariance, EPH-1 ephaptic coupling, and multi-cell LFP."""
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
import os as _os

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "endogenous_source_covariance_v1.json"

ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "B0_baseline": {
        "w_e_scale": 1.0,
        "w_i_scale": 1.0,
        "ext_rate_hz": 1200.0,
        "shared_ext_frac": 0.0,
        "alpha_eph": 0.0,
    },
    "I1_recurrent": {
        "w_e_scale": 8.0,
        "w_i_scale": 4.0,
        "ext_rate_hz": 750.0,
        "shared_ext_frac": 0.0,
        "alpha_eph": 0.0,
    },
    "CTRL_shared5pct": {
        "w_e_scale": 1.0,
        "w_i_scale": 1.0,
        "ext_rate_hz": 1200.0,
        "shared_ext_frac": 0.05,
        "alpha_eph": 0.0,
    },
    "EPH_I1_alpha1": {
        "w_e_scale": 8.0,
        "w_i_scale": 4.0,
        "ext_rate_hz": 750.0,
        "shared_ext_frac": 0.0,
        "alpha_eph": 1.0,
    },
    "EPH_I1_alpha20": {
        "w_e_scale": 8.0,
        "w_i_scale": 4.0,
        "ext_rate_hz": 750.0,
        "shared_ext_frac": 0.0,
        "alpha_eph": 20.0,
    },
}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.sqrt(np.sum(ac ** 2) * np.sum(bc ** 2)))
    return 0.0 if den < 1e-30 else float(np.sum(ac * bc) / den)


def _score_power_map(P_raw: np.ndarray) -> dict[str, float]:
    P = np.maximum(P_raw, 0.0)
    ds_ab = float(P[IDX_D, B_AB].mean() / max(P[IDX_S, B_AB].mean(), 1e-30))
    mu = P.mean(axis=0, keepdims=True)
    sd = np.maximum(P.std(axis=0, keepdims=True), 1e-12)
    R = (P - mu) / sd
    return {
        "r_ab": _pearson(R[:, B_AB].mean(axis=1), TGT_AB),
        "r_gm40": _pearson(R[:, B_GM40].mean(axis=1), TGT_GM40),
        "ds_ab": ds_ab,
    }


def _train_hdp_blind(
    spec: dict[str, Any],
    w_init: np.ndarray,
    *,
    ext_rate_hz: float,
    ext_weight_nS: float,
    I_ext_pA: np.ndarray,
    n_blocks: int = 5,
    block_s: float = 3.0,
    dt_ms: float = 0.2,
    train_seed: int = 1,
) -> np.ndarray:
    """Strictly spectrum-blind HDP rate scaling."""
    from jaxfne import emitters_adex as ea

    rule_name = em.register_homeostatic_ei_hdp_rule()
    n_steps = int(round((block_s * 1000.0) / dt_ms))
    delays = np.full(spec["edge_pre"].size, int(round(em.DELAY_MS / dt_ms)), dtype=np.int32)
    is_inh_edge = spec["block_is_inh"][spec["edge_block"]].astype(np.float32)
    plastic_mask = np.ones(spec["edge_pre"].size, dtype=np.float32)

    w_curr = w_init.copy()
    for bi in range(n_blocks):
        out = ea.simulate_adex_hdp_registered(
            spec["params"],
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=w_curr,
            edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=spec["receptor_tau_ms"],
            decay="exp",
            I_ext_pA=I_ext_pA,
            ext_targets=spec["ext_targets"],
            ext_lambda=float(ext_rate_hz * (dt_ms / 1000.0)),
            ext_weight_nS=float(ext_weight_nS),
            ext_receptor=0,
            ext_delay_steps=int(round(em.DELAY_MS / dt_ms)),
            key=jax.random.PRNGKey(3000 * int(train_seed) + bi),
            hdp_rule=rule_name,
            hdp_rule_params={
                "tau_r_ms": 300.0,
                "eta": 5e-4,
                "target_rate_hz": spec["target_rates_hz"],
                "is_inh_edge": is_inh_edge,
            },
            plasticity_mask=plastic_mask,
            record_w_trace=False,
        )
        w_curr = np.asarray(out["w_final_nS"], dtype=np.float32)
    return w_curr


def _assert_runtime_and_anti_leakage() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    src = inspect.getsource(_train_hdp_blind)
    for forbidden in ("PROTO", "r_ab", "r_gm", "welch", "evaluate_blind_spectra"):
        if forbidden in src:
            raise RuntimeError(f"Anti-leakage violation: {forbidden!r} found in _train_hdp_blind")


def _mean_nested_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sec in ("within", "between", "null_within", "null_between"):
        out[sec] = {}
        for k in items[0][sec]:
            out[sec][k] = {
                m: float(np.mean([it[sec][k][m] for it in items]))
                for m in items[0][sec][k]
            }
    return out


def run_all() -> dict[str, Any]:
    t0 = time.time()
    _assert_runtime_and_anti_leakage()

    n_per_layer = 50
    seeds = (1, 2, 3)
    dt_ms = 0.2
    duration_s = 8.0
    discard_ms = 2000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))

    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    pop_data = {
        area: sgf.draw_heterogeneous_macaque_population(
            area, CHANNELS, FREQS, CHANNEL_ORDER, n_cells=n_per_layer, seed=20261210
        )
        for area in areas
    }

    # Verify bitwise parity on seed 1 before running arms
    spec0 = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=1)
    sample0 = np.concatenate([
        np.arange(spec0["pop_slices"][f"{lay}_E"].start, spec0["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])
    I_zero = np.zeros(spec0["n_total"], dtype=np.float32)
    parity_max_spike_diff = ec.verify_adex_eph0_parity(
        spec0,
        spec0["edge_weight_nS"],
        ext_rate_hz=1200.0,
        ext_weight_nS=float(spec0["ext_weight_nS"]),
        I_ext_pA=I_zero,
        sample_e_idx=sample0,
        seed=101,
    )
    if parity_max_spike_diff != 0:
        raise RuntimeError(f"Parity check failed: max_spike_diff={parity_max_spike_diff}")

    max_eph_kirchhoff_err = 0.0
    max_pop_sum_rel_err = 0.0
    max_endog_decomp_rel_err = 0.0

    arms_out: dict[str, Any] = {}
    for arm_name, cfg in ARM_CONFIGS.items():
        cov_rec_seeds: list[dict[str, Any]] = []
        cov_tot_seeds: list[dict[str, Any]] = []
        lfp_acc: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {"endog": [], "mean_K": [], "m500": []} for a in areas
        }
        cross_frac_acc: dict[str, list[tuple[float, float]]] = {a: [] for a in areas}
        e_rms_list: list[np.ndarray] = []
        e_rate_list: list[dict[str, float]] = []
        q_max_list: list[float] = []

        for seed in seeds:
            spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=seed)
            is_inh = spec["block_is_inh"][spec["edge_block"]]
            w_init = spec["edge_weight_nS"].copy()
            w_init[~is_inh] *= float(cfg["w_e_scale"])
            w_init[is_inh] *= float(cfg["w_i_scale"])
            I_ext = np.zeros(spec["n_total"], dtype=np.float32)

            w_trained = _train_hdp_blind(
                spec,
                w_init,
                ext_rate_hz=float(cfg["ext_rate_hz"]),
                ext_weight_nS=float(spec["ext_weight_nS"]),
                I_ext_pA=I_ext,
                train_seed=seed,
            )

            sample_e_idx = np.concatenate([
                np.arange(
                    spec["pop_slices"][f"{lay}_E"].start,
                    spec["pop_slices"][f"{lay}_E"].start + n_per_layer,
                    dtype=np.int32,
                )
                for lay in em.LAYERS
            ])
            lay_map = {"S": 0, "M": 1, "D": 2}
            layer_idx_targets = np.asarray([lay_map[l] for l in spec["neuron_layer"]], dtype=np.int32)

            eph_ops = ec.build_eph1_operators_for_emergence_spec(spec, float(cfg["alpha_eph"]))
            max_eph_kirchhoff_err = max(max_eph_kirchhoff_err, eph_ops["max_abs_colsum"])

            delays = np.full(spec["edge_pre"].size, int(round(em.DELAY_MS / dt_ms)), dtype=np.int32)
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
                I_ext_pA=I_ext,
                ext_targets=spec["ext_targets"],
                ext_lambda=float(cfg["ext_rate_hz"] * (dt_ms / 1000.0)),
                ext_weight_nS=float(spec["ext_weight_nS"]),
                ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(9000 + seed),
                sample_e_idx=sample_e_idx,
                shared_ext_frac=float(cfg["shared_ext_frac"]),
                layer_idx_targets=layer_idx_targets,
                R_eph=eph_ops["R_eph"],
                C_eph=eph_ops["C_eph"],
                e_op=eph_ops["e_op"],
                alpha_eph=float(cfg["alpha_eph"]),
            )

            discard_steps = int(round(discard_ms / dt_ms))
            sp_eval = sim["spikes"][discard_steps:]
            eval_s = duration_s - (discard_ms / 1000.0)
            e_rates = {
                lay: float(sp_eval[:, spec["pop_slices"][f"{lay}_E"]].sum() / (eval_s * (spec["pop_slices"][f"{lay}_E"].stop - spec["pop_slices"][f"{lay}_E"].start)))
                for lay in em.LAYERS
            }
            e_rate_list.append(e_rates)
            e_rms_list.append(sim["E_axis_rms_mV_mm"])
            q_max_list.append(sim["q_max_abs_pA"])

            cov_rec = ec.compute_endogenous_covariance_metrics(
                sim["I_rec_1ms"], n_per_layer, FREQS, discard_ms=discard_ms, rng_seed=100 + seed
            )
            cov_tot = ec.compute_endogenous_covariance_metrics(
                sim["I_tot_1ms"], n_per_layer, FREQS, discard_ms=discard_ms, rng_seed=200 + seed
            )
            max_pop_sum_rel_err = max(max_pop_sum_rel_err, cov_rec["max_pop_sum_rel_err"], cov_tot["max_pop_sum_rel_err"])
            cov_rec_seeds.append(cov_rec)
            cov_tot_seeds.append(cov_tot)

            for area in areas:
                lfp_res = ec.evaluate_endogenous_lfp_forward(
                    sim["I_tot_1ms"],
                    pop_data[area]["K_pop"],
                    CHANNEL_ORDER,
                    n_per_layer,
                    FREQS,
                    discard_ms=discard_ms,
                    m_eff_extrap=500,
                )
                max_endog_decomp_rel_err = max(max_endog_decomp_rel_err, lfp_res["max_endog_decomp_rel_err"])
                lfp_acc[area]["endog"].append(_score_power_map(lfp_res["P_endog"]))
                lfp_acc[area]["mean_K"].append(_score_power_map(lfp_res["P_mean_K"]))
                lfp_acc[area]["m500"].append(_score_power_map(lfp_res["P_m500"]))
                cross_frac_acc[area].append((lfp_res["cross_power_frac_ab"], lfp_res["cross_power_frac_gm40"]))

        lfp_summary: dict[str, Any] = {}
        for area in areas:
            lfp_summary[area] = {
                mode: {
                    "r_ab_mean": float(np.mean([d["r_ab"] for d in lfp_acc[area][mode]])),
                    "r_gm40_mean": float(np.mean([d["r_gm40"] for d in lfp_acc[area][mode]])),
                    "ds_ab_mean": float(np.mean([d["ds_ab"] for d in lfp_acc[area][mode]])),
                }
                for mode in ("endog", "mean_K", "m500")
            }
            lfp_summary[area]["cross_power_frac_ab_mean"] = float(np.mean([x[0] for x in cross_frac_acc[area]]))
            lfp_summary[area]["cross_power_frac_gm40_mean"] = float(np.mean([x[1] for x in cross_frac_acc[area]]))

        arms_out[arm_name] = {
            "config": cfg,
            "n_seeds": len(seeds),
            "e_rates_hz_mean": {lay: float(np.mean([r[lay] for r in e_rate_list])) for lay in em.LAYERS},
            "E_axis_rms_mV_mm_mean": [float(x) for x in np.mean(np.stack(e_rms_list), axis=0)],
            "q_max_abs_pA": float(np.max(q_max_list)),
            "cov_recurrent_currents": _mean_nested_metrics(cov_rec_seeds),
            "cov_total_currents": _mean_nested_metrics(cov_tot_seeds),
            "forward_lfp_from_total_currents": lfp_summary,
        }

    out = {
        "schema": "lansa_endogenous_source_covariance_v1",
        "backend": jax.default_backend(),
        "anti_leakage_checked": True,
        "parity_max_spike_diff": parity_max_spike_diff,
        "max_eph_kirchhoff_err": max_eph_kirchhoff_err,
        "max_pop_sum_rel_err": max_pop_sum_rel_err,
        "max_endog_decomp_rel_err": max_endog_decomp_rel_err,
        "n_per_layer_sampled": n_per_layer,
        "runtime_sec": float(time.time() - t0),
        "arms": arms_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_all()
    print(json.dumps({
        "backend": res["backend"],
        "parity_max_spike_diff": res["parity_max_spike_diff"],
        "max_eph_kirchhoff_err": res["max_eph_kirchhoff_err"],
        "max_pop_sum_rel_err": res["max_pop_sum_rel_err"],
        "max_endog_decomp_rel_err": res["max_endog_decomp_rel_err"],
        "runtime_sec": res["runtime_sec"],
    }, indent=2))
