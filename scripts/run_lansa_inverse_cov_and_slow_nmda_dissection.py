#!/usr/bin/env python3
"""GPU mechanistic package:
1. Analytical PSD-constrained 9x9 inverse source-covariance reconstruction across V1, V4, dlPFC
2. Falsifiable 5-arm spectrum-blind slow-NMDA (50 ms) vs. fast-AMPA (2 ms) GPU spiking experiment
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
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "inverse_cov_and_slow_nmda_dissection_v1.json"

NMDA_ARMS: dict[str, dict[str, Any]] = {
    "N0_L0_AMPA_baseline": {"boost_mode": "baseline", "nmda_mode": "none", "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
    "N1_L5_AMPA_only": {"boost_mode": "global", "nmda_mode": "none", "ext_hz": {"S": 750.0, "M": 750.0, "D": 750.0}},
    "N2_D_FB_NMDA50_M_fast": {"boost_mode": "M_D_and_D_fb", "nmda_mode": "D_and_D_fb", "ext_hz": {"S": 1100.0, "M": 750.0, "D": 750.0}},
    "N3_L5_D_FB_NMDA50": {"boost_mode": "global", "nmda_mode": "D_and_D_fb", "ext_hz": {"S": 750.0, "M": 750.0, "D": 750.0}},
    "N4_NEG_CTRL_S_NMDA50_D_AMPA": {"boost_mode": "global", "nmda_mode": "S_and_S_ff", "ext_hz": {"S": 750.0, "M": 750.0, "D": 750.0}},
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


def _ext_lambda_vec(spec: dict[str, Any], ext_hz: dict[str, float], dt_ms: float) -> np.ndarray:
    return np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)


def _apply_boost(spec: dict[str, Any], mode: str) -> dict[str, Any]:
    out = dict(spec)
    w = spec["edge_weight_nS"].copy()
    is_inh = spec["block_is_inh"][spec["edge_block"]]
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    for ei in range(w.size):
        lp = nlay[int(pre[ei])]
        lq = nlay[int(post[ei])]
        boost = False
        if mode == "global":
            boost = True
        elif mode == "M_D_and_D_fb":
            boost = (lp == "M" and lq == "M") or (lp == "D")
        elif mode != "baseline":
            raise ValueError(f"Unknown boost mode={mode!r}")
        if boost:
            w[ei] *= 4.0 if is_inh[ei] else 8.0
    out["edge_weight_nS"] = w
    return out


def _apply_nmda_split(spec: dict[str, Any], nmda_mode: str) -> tuple[dict[str, Any], float]:
    if nmda_mode == "none":
        return spec, 0.0
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    rec = spec["edge_receptor"]
    mask = np.zeros(pre.size, dtype=bool)
    for ei in range(pre.size):
        if int(rec[ei]) != 0:
            continue
        lp = nlay[int(pre[ei])]
        if nmda_mode == "D_and_D_fb":
            mask[ei] = lp == "D"
        elif nmda_mode == "S_and_S_ff":
            mask[ei] = lp == "S"
        else:
            raise ValueError(f"Unknown nmda_mode={nmda_mode!r}")
    split_spec = ec.build_nmda_split_column_spec(spec, nmda_edge_mask=mask, nmda_frac=0.80, tau_nmda_ms=50.0)
    return split_spec, float(split_spec["nmda_charge_rel_err"])


def _compute_9x9_source_cs(
    I_tot_1ms: np.ndarray,
    n_per_layer: int,
    *,
    discard_ms: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute simulated 9x9 source cross-spectral matrices (ab, gm40) aligned with CHANNEL_ORDER."""
    M = int(n_per_layer)
    X = np.asarray(I_tot_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 3)
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    F_x = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 3)
    I_bar = np.mean(F_x, axis=3).transpose(0, 2, 3, 1).reshape(F_x.shape[0], 9, 150)  # [K, 9, 150]
    S_f = np.einsum("kpf,kqf->fpq", I_bar, I_bar.conj()) / float(F_x.shape[0])
    S_ab = np.mean(S_f[B_AB], axis=0)
    S_gm = np.mean(S_f[B_GM40], axis=0)
    return S_ab, S_gm


def _hermitian_cos_sim(A: np.ndarray, B: np.ndarray) -> float:
    num = float(np.real(np.sum(A * B.conj())))
    den = float(np.sqrt(max(float(np.real(np.sum(A * A.conj()))), 1e-30) * max(float(np.real(np.sum(B * B.conj()))), 1e-30)))
    return num / max(den, 1e-30)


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

    # Part 1: Analytical Inverse PSD Source-Covariance Reconstruction
    part1_inverse: dict[str, Any] = {}
    for area in areas:
        part1_inverse[area] = ec.reconstruct_inverse_source_covariance(
            pop_data[area]["K_pop"],
            CHANNEL_ORDER,
            FREQS,
            TGT_AB,
            TGT_GM40,
            CHANNELS,
            classes=("freq_invariant", "diagonal", "within_layer", "full_cross"),
            gamma_caps=(0.05, 0.15, 0.30, 0.50, 0.80),
            n_restarts=4,
            seed=20261211,
        )

    v1_opt_g030 = part1_inverse["V1_macaque"]["full_cross_g0p3"]
    S_star_ab = np.asarray(v1_opt_g030["S_ab_real"]) + 1j * np.asarray(v1_opt_g030["S_ab_imag"])
    S_star_gm = np.asarray(v1_opt_g030["S_gm_real"]) + 1j * np.asarray(v1_opt_g030["S_gm_imag"])

    # Part 2: Falsifiable 5-Arm Slow-NMDA vs. Fast-AMPA GPU Spiking Experiment
    specs_by_seed = {s: em.build_independent_column_spec(include_vip=False, n_total=1200, seed=s) for s in seeds}
    eph_ops_by_seed = {s: ec.build_eph1_operators_for_emergence_spec(specs_by_seed[s], 1.0) for s in seeds}

    max_eph_kcl = max(eph_ops_by_seed[s]["max_abs_colsum"] for s in seeds)
    max_pop_sum = 0.0
    max_endog_dec = 0.0
    max_signed_lfp = 0.0
    max_pair_err = 0.0
    max_coh_disp_err = 0.0
    max_nmda_charge_err = 0.0

    part2_nmda: dict[str, Any] = {}
    for aname, acfg in NMDA_ARMS.items():
        runs = []
        for s in seeds:
            base_sp = _apply_boost(specs_by_seed[s], acfg["boost_mode"])
            sp_arm, ch_err = _apply_nmda_split(base_sp, acfg["nmda_mode"])
            max_nmda_charge_err = max(max_nmda_charge_err, ch_err)

            lam_vec = _ext_lambda_vec(sp_arm, acfg["ext_hz"], dt_ms)
            w_tr = ec.train_hdp_with_ephaptic(
                sp_arm,
                sp_arm["edge_weight_nS"],
                ext_lambda_per_target=lam_vec,
                ext_weight_nS=float(sp_arm["ext_weight_nS"]),
                I_ext_pA=np.zeros(sp_arm["n_total"], dtype=np.float32),
                R_eph=eph_ops_by_seed[s]["R_eph"],
                C_eph=eph_ops_by_seed[s]["C_eph"],
                alpha_eph=0.0,
                train_seed=s,
            )

            n_steps = int(round(8000.0 / dt_ms))
            ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
            delays = np.full(sp_arm["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(
                    sp_arm["pop_slices"][f"{lay}_E"].start,
                    sp_arm["pop_slices"][f"{lay}_E"].start + n_per_layer,
                    dtype=np.int32,
                )
                for lay in em.LAYERS
            ])
            sim = ec.simulate_adex_with_ephaptic_and_currents(
                sp_arm["params"],
                n_steps=n_steps,
                dt_ms=dt_ms,
                edge_pre=sp_arm["edge_pre"],
                edge_post=sp_arm["edge_post"],
                edge_weight_nS=w_tr,
                edge_receptor=sp_arm["edge_receptor"],
                edge_delay_steps=delays,
                receptor_reversal_mV=sp_arm["receptor_reversal_mV"],
                receptor_tau_ms=sp_arm["receptor_tau_ms"],
                I_ext_pA=np.zeros(sp_arm["n_total"], dtype=np.float32),
                ext_targets=sp_arm["ext_targets"],
                ext_lambda=lam_vec,
                ext_weight_nS=float(sp_arm["ext_weight_nS"]),
                ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(9000 + s),
                sample_e_idx=sample_e_idx,
                shared_ext_frac=0.0,
                R_eph=eph_ops_by_seed[s]["R_eph"],
                C_eph=eph_ops_by_seed[s]["C_eph"],
                e_op=eph_ops_by_seed[s]["e_op"],
                alpha_eph=0.0,
            )

            discard_steps = int(round(2000.0 / dt_ms))
            sp_eval = sim["spikes"][discard_steps:]
            eval_s = 6.0
            log_errs = []
            pop_rates = {}
            for pname, sl in sp_arm["pop_slices"].items():
                lay, ct = pname.split("_")
                r_hz = float(sp_eval[:, sl].sum() / (eval_s * (sl.stop - sl.start)))
                pop_rates[pname] = r_hz
                tgt_hz = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
                log_errs.append(abs(float(np.log(max(r_hz, 0.05) / tgt_hz))))

            cov_tot = ec.compute_endogenous_covariance_metrics(
                sim["I_tot_1ms"], n_per_layer, FREQS, discard_ms=2000, rng_seed=200 + s
            )
            max_pop_sum = max(max_pop_sum, cov_tot["max_pop_sum_rel_err"])

            lfp_by_area: dict[str, Any] = {}
            P_endog_v1 = None
            for area, pd in pop_data.items():
                lfp_res = ec.evaluate_endogenous_lfp_forward(
                    sim["I_tot_1ms"], pd["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=2000, m_eff_extrap=500
                )
                max_endog_dec = max(max_endog_dec, lfp_res["max_endog_decomp_rel_err"])
                if area == "V1_macaque":
                    P_endog_v1 = lfp_res["P_endog"]
                lfp_by_area[area] = _score_power_map(lfp_res["P_endog"])

            sep_obs = ec.extract_separated_band_observables(
                sp_eval, P_endog_v1, sp_arm["pop_slices"], sp_arm["neuron_layer"], FREQS, CHANNELS, dt_ms=dt_ms
            )
            signed_4 = ec.decompose_lfp_signed_4comp_power(
                sim["I_4comp_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, CHANNELS, discard_ms=2000
            )
            max_signed_lfp = max(max_signed_lfp, signed_4["max_signed_lfp_closure_err"])

            pair_c = ec.decompose_lfp_population_pair_cross_spectra(
                sim["I_4comp_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, CHANNELS, discard_ms=2000
            )
            max_pair_err = max(max_pair_err, pair_c["max_pair_closure_err"])
            max_coh_disp_err = max(max_coh_disp_err, pair_c["max_coh_disp_closure_err"])

            S_sim_ab, S_sim_gm = _compute_9x9_source_cs(sim["I_tot_1ms"], n_per_layer, discard_ms=2000)
            cos_ab = _hermitian_cos_sim(S_sim_ab, S_star_ab)
            cos_gm = _hermitian_cos_sim(S_sim_gm, S_star_gm)

            runs.append({
                "all_finite": sim["all_finite"],
                "mean_abs_log_rate_err": float(np.mean(log_errs)),
                "pop_rates": pop_rates,
                "cov_total_within": cov_tot["within"],
                "lfp": lfp_by_area,
                "sep_obs": sep_obs,
                "signed_4comp": signed_4["depths"],
                "pair_S_ab": pair_c["depths"]["S_z_neg0p40"]["ab"]["layer_pair_3x3"],
                "cos_sim_vs_S_star_ab": cos_ab,
                "cos_sim_vs_S_star_gm40": cos_gm,
            })

        part2_nmda[aname] = {
            "config": acfg,
            "n_seeds": len(runs),
            "all_finite": all(r["all_finite"] for r in runs),
            "mean_abs_log_rate_err": _mean_sd([r["mean_abs_log_rate_err"] for r in runs]),
            "e_rates_hz": {lay: _mean_sd([r["pop_rates"][f"{lay}_E"] for r in runs]) for lay in em.LAYERS},
            "cov_total_within": {
                lay: {m: _mean_sd([r["cov_total_within"][lay][m] for r in runs]) for m in ("rho_ab", "rho_gm40")}
                for lay in em.LAYERS
            },
            "lfp": {
                area: {m: _mean_sd([r["lfp"][area][m] for r in runs]) for m in ("r_ab", "r_gm40", "ds_ab", "sd_gm40")}
                for area in areas
            },
            "separated_band_observables": {
                "lfp_laminar_ab_D_over_S": _mean_sd([r["sep_obs"]["lfp_laminar_ab"]["D_over_S"] for r in runs]),
                "lfp_laminar_gm40_S_over_D": _mean_sd([r["sep_obs"]["lfp_laminar_gm40"]["S_over_D"] for r in runs]),
                "S_peak_db_over_1f_gm40": _mean_sd([r["sep_obs"]["layers"]["S"]["peak_db_over_1f_gm40"] for r in runs]),
                "D_peak_db_over_1f_ab": _mean_sd([r["sep_obs"]["layers"]["D"]["peak_db_over_1f_ab"] for r in runs]),
            },
            "S_z_neg0p40_ab_layer_pair_3x3": {
                k: _mean_sd([r["pair_S_ab"][k] for r in runs])
                for k in ("S_S", "M_M", "D_D", "two_S_M", "two_S_D", "two_M_D")
            },
            "cos_sim_vs_S_star_ab": _mean_sd([r["cos_sim_vs_S_star_ab"] for r in runs]),
            "cos_sim_vs_S_star_gm40": _mean_sd([r["cos_sim_vs_S_star_gm40"] for r in runs]),
        }

    result = {
        "schema_version": "inverse_cov_and_slow_nmda_dissection_v1",
        "backend": str(jax.default_backend()),
        "runtime_s": float(time.time() - t0),
        "max_eph_kirchhoff_err": float(max_eph_kcl),
        "max_pop_sum_rel_err": float(max_pop_sum),
        "max_endog_decomp_rel_err": float(max_endog_dec),
        "max_signed_lfp_closure_err": float(max_signed_lfp),
        "max_pair_closure_err": float(max_pair_err),
        "max_coh_disp_closure_err": float(max_coh_disp_err),
        "max_nmda_charge_err": float(max_nmda_charge_err),
        "part1_inverse_source_covariance": part1_inverse,
        "part2_slow_nmda_vs_fast_ampa": part2_nmda,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        f"DONE runtime={result['runtime_s']:.2f}s "
        f"kcl={max_eph_kcl:.2e} pop={max_pop_sum:.2e} endog={max_endog_dec:.2e} "
        f"lfp4={max_signed_lfp:.2e} pair={max_pair_err:.2e} coh_disp={max_coh_disp_err:.2e} "
        f"nmda_q={max_nmda_charge_err:.2e}"
    )
    return result


if __name__ == "__main__":
    run_all()
