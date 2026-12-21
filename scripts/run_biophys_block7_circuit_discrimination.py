#!/usr/bin/env python3
"""SCI-BIOPHYS-IDENT-OED-2 Block 7: Circuit-Level Discrimination.

7A: Reduced 8-parameter adaptive E-I rate circuit
    theta = (w_EE, w_EI, w_IE, w_II, tau_E, g_a, tau_a, b_a)
    Full 4 perturbations x 3 observations factorial:
      Perturbations: P1_E_step, P2_I_opto_step, P3_E_chirp_osc, P4_paired_E_I_protocol
      Observations:  O1_E_rate_only, O2_E_and_I_rates, O3_E_I_rates_plus_LFP_proxy
    Computes Fisher spectra, worst collinearity pair, and 4-way competing-mechanism
    falsification (M_full vs M_no_adapt, M_no_I_rec, M_fast_E_fixed; dev seeds 9881..9885).

7B: Gate-justified compact spiking E-I AdEx circuit verification (N_E=32, N_I=8, R=8 CRN,
    T=300 ms, dt=0.2 ms) comparing worst (P1 x O1) vs best (P4 x O2) discriminability
    ranking and reporting exact compute-cost ratio.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.emitters_adex import adex_step, make_adex_params
from jomission.biophysics_identifiability import git_head

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block7_circuit_discrimination_v1.json"

CIRC_PARAMS = ("w_EE", "w_EI", "w_IE", "w_II", "tau_E_ms", "g_a", "tau_a_ms", "b_a")
THETA_CIRC_TRUE = np.array([1.2, 1.5, 1.1, 0.6, 15.0, 0.8, 120.0, 0.4], dtype=np.float64)


def _rate_perturbations(n_steps: int = 800, dt_ms: float = 0.5) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t = np.arange(n_steps, dtype=np.float64) * dt_ms
    p1 = (np.where((t >= 60.0) & (t < 320.0), 2.5, 0.5), np.full(n_steps, 0.4))
    p2 = (np.full(n_steps, 1.8), np.where((t >= 80.0) & (t < 280.0), 2.2, 0.3))
    p3 = (1.6 + 1.1 * np.sin(2.0 * np.pi * (4.0 * t + 20.0 * (t ** 2) / (n_steps * dt_ms)) * 1e-3), np.full(n_steps, 0.4))
    p4_e = np.where((t >= 40.0) & (t < 200.0), 2.8, np.where((t >= 200.0) & (t < 360.0), 1.4, 0.4))
    p4_i = np.where((t >= 120.0) & (t < 300.0), 2.2, 0.3)
    return {
        "P1_E_step": p1,
        "P2_I_opto_step": p2,
        "P3_E_chirp_osc": p3,
        "P4_paired_E_I_protocol": (p4_e, p4_i),
    }


@jax.jit
def _sim_ei_rate(eta: jax.Array, ie_ext: jax.Array, ii_ext: jax.Array, dt_ms: float = 0.5):
    th = jnp.exp(eta)
    w_ee, w_ei, w_ie, w_ii, tau_e, g_a, tau_a, b_a = th
    tau_i = 10.0

    def _step(st, inp):
        r_e, r_i, a = st
        u_e, u_i = inp
        in_e = w_ee * r_e - w_ei * r_i - g_a * a + u_e
        in_i = w_ie * r_e - w_ii * r_i + u_i
        f_e = jax.nn.softplus(in_e * 2.0) / 2.0
        f_i = jax.nn.softplus(in_i * 2.0) / 2.0
        r_e_n = r_e + dt_ms * (-r_e + f_e) / tau_e
        r_i_n = r_i + dt_ms * (-r_i + f_i) / tau_i
        a_n = a + dt_ms * (-a + b_a * r_e) / tau_a
        lfp = w_ee * r_e_n - w_ei * r_i_n
        return (r_e_n, r_i_n, a_n), (r_e_n, r_i_n, lfp)

    _, (re_tr, ri_tr, lfp_tr) = jax.lax.scan(_step, (jnp.array(0.2), jnp.array(0.2), jnp.array(0.0)), (ie_ext, ii_ext))
    return re_tr[::10], ri_tr[::10], lfp_tr[::10]


def _extract_obs(re_s: jax.Array, ri_s: jax.Array, lfp_s: jax.Array, obs_name: str) -> jax.Array:
    if obs_name == "O1_E_rate_only":
        return re_s
    if obs_name == "O2_E_and_I_rates":
        return jnp.concatenate([re_s, ri_s])
    return jnp.concatenate([re_s, ri_s, lfp_s])


def _worst_collinearity(f_mat: np.ndarray) -> dict[str, object]:
    d = np.sqrt(np.maximum(np.diag(f_mat), 1e-30))
    corr = f_mat / np.outer(d, d)
    best_abs = -1.0
    pair = (CIRC_PARAMS[0], CIRC_PARAMS[1])
    for i in range(corr.shape[0]):
        for j in range(i + 1, corr.shape[0]):
            v = abs(float(corr[i, j]))
            if v > best_abs:
                best_abs = v
                pair = (CIRC_PARAMS[i], CIRC_PARAMS[j])
    return {"max_abs_fisher_cos": float(best_abs), "pair": list(pair)}


def _run_spiking_ei_transfer(pert_name: str, obs_name: str, n_e: int = 32, n_i: int = 8, r_crn: int = 8) -> dict[str, float]:
    """Compact spiking E-I AdEx network verifying qualitative discriminability transfer."""
    dt_ms = 0.2
    n_steps = 1500  # 300 ms
    t = np.arange(n_steps, dtype=np.float64) * dt_ms
    n_tot = n_e + n_i
    types = ["E"] * n_e + ["PV"] * n_i
    p0 = make_adex_params(types)
    p0 = p0._replace(
        gL_nS=jnp.full((n_tot,), 10.0),
        C_pF=jnp.full((n_tot,), 200.0),
        a_nS=jnp.concatenate([jnp.full((n_e,), 2.0), jnp.zeros((n_i,))]),
        b_pA=jnp.concatenate([jnp.full((n_e,), 40.0), jnp.zeros((n_i,))]),
        tauw_ms=jnp.full((n_tot,), 120.0),
    )

    if pert_name == "P1_E_step":
        ie = np.where((t >= 40.0) & (t < 240.0), 260.0, 40.0)
        ii = np.full(n_steps, 60.0)
    else:
        ie = np.where((t >= 30.0) & (t < 160.0), 280.0, np.where((t >= 160.0) & (t < 260.0), 170.0, 40.0))
        ii = np.where((t >= 100.0) & (t < 240.0), 220.0, 50.0)

    rng = np.random.default_rng(9890)
    noise_e = rng.normal(0.0, 25.0, size=(r_crn, n_steps, n_tot))
    i_ext = np.zeros((r_crn, n_steps, n_tot), dtype=np.float64)
    i_ext[:, :, :n_e] = ie[None, :, None]
    i_ext[:, :, n_e:] = ii[None, :, None]
    i_ext_j = jnp.asarray(i_ext + noise_e, dtype=jnp.float64)

    @jax.jit
    def _sim_pop(scale_b: jax.Array, scale_i: jax.Array):
        p = p0._replace(b_pA=p0.b_pA * scale_b)

        def _one_trial(i_tr):
            st0 = (jnp.full((n_tot,), -65.0), jnp.zeros((n_tot,)), jnp.zeros((n_tot,), dtype=jnp.int32))

            def _body(st, it):
                # Simple mean-field recurrent feedback (zero-cost dense proxy)
                v_prev = st[0]
                e_act = jnp.mean(jax.nn.sigmoid((v_prev[:n_e] + 45.0) / 5.0))
                i_act = jnp.mean(jax.nn.sigmoid((v_prev[n_e:] + 45.0) / 5.0))
                cur = it + jnp.concatenate([
                    jnp.full((n_e,), 60.0 * e_act - 120.0 * scale_i * i_act),
                    jnp.full((n_i,), 80.0 * e_act - 40.0 * i_act),
                ])
                sn, spk = adex_step(st, cur, p, dt_ms, integrator="exp")
                return sn, (jnp.mean(spk[:n_e].astype(jnp.float64)), jnp.mean(spk[n_e:].astype(jnp.float64)))

            _, (se, si) = jax.lax.scan(_body, st0, i_tr)
            # Bin into 15 x 20 ms windows
            re_b = jnp.mean(se.reshape(15, 100), axis=1) * (1000.0 / dt_ms)
            ri_b = jnp.mean(si.reshape(15, 100), axis=1) * (1000.0 / dt_ms)
            return re_b, ri_b

        re_all, ri_all = jax.vmap(_one_trial)(i_ext_j)
        return jnp.mean(re_all, axis=0), jnp.mean(ri_all, axis=0)

    t0 = time.time()
    re0, ri0 = _sim_pop(jnp.array(1.0), jnp.array(1.0))
    re_b, ri_b = _sim_pop(jnp.array(1.2), jnp.array(1.0))
    re_i, ri_i = _sim_pop(jnp.array(1.0), jnp.array(1.2))
    elapsed = time.time() - t0

    def _feat(a, b):
        return np.asarray(a) if obs_name == "O1_E_rate_only" else np.concatenate([np.asarray(a), np.asarray(b)])

    f0 = _feat(re0, ri0)
    db = (_feat(re_b, ri_b) - f0) / 0.2
    di = (_feat(re_i, ri_i) - f0) / 0.2
    j2 = np.stack([db, di], axis=1)
    sv = np.linalg.svd(j2, compute_uv=False)
    cos_bi = float(abs(np.dot(db, di)) / max(float(np.linalg.norm(db) * np.linalg.norm(di)), 1e-12))
    return {
        "n_e": n_e,
        "n_i": n_i,
        "r_crn": r_crn,
        "wall_s": float(elapsed),
        "sval_min_2param": float(sv[-1]),
        "cond_2param": float((sv[0] / max(sv[-1], 1e-12)) ** 2),
        "abs_cos_adapt_vs_inh": cos_bi,
    }


def main() -> None:
    t0 = time.time()
    perts = _rate_perturbations()
    obs_names = ("O1_E_rate_only", "O2_E_and_I_rates", "O3_E_I_rates_plus_LFP_proxy")
    eta0 = np.log(THETA_CIRC_TRUE)
    sigma_obs = 0.05

    # --- 7A: 4 x 3 factorial Fisher & collinearity ---
    factorial = {}
    for pname, (ie, ii) in perts.items():
        ie_j = jnp.asarray(ie, dtype=jnp.float64)
        ii_j = jnp.asarray(ii, dtype=jnp.float64)
        factorial[pname] = {}
        for oname in obs_names:
            j_mat = np.asarray(
                jax.jacfwd(lambda e: _extract_obs(*_sim_ei_rate(e, ie_j, ii_j), oname))(jnp.asarray(eta0)),
                dtype=np.float64,
            ) / sigma_obs
            f_mat = j_mat.T @ j_mat
            sv = np.linalg.svd(j_mat, compute_uv=False)
            rank = int(np.sum(sv > 1e-8 * max(float(sv[0]), 1.0)))
            cond = float((sv[0] / max(sv[-1], 1e-300)) ** 2) if rank == 8 else None
            logdet = float(2.0 * np.sum(np.log(np.maximum(sv, 1e-300)))) if rank == 8 else None
            factorial[pname][oname] = {
                "rank_of_8": rank,
                "singular_values": sv.tolist(),
                "condition": cond,
                "logdet_F": logdet,
                "lam_min_F": float(sv[-1] ** 2),
                "worst_collinearity": _worst_collinearity(f_mat),
            }

    # --- 7A: 4-way competing-mechanism falsification (dev seeds 9881..9885) ---
    seeds = list(range(9881, 9886))
    ie_p4, ii_p4 = perts["P4_paired_E_I_protocol"]
    ie_p4_j, ii_p4_j = jnp.asarray(ie_p4), jnp.asarray(ii_p4)
    y_clean = np.asarray(_extract_obs(*_sim_ei_rate(jnp.asarray(eta0), ie_p4_j, ii_p4_j), "O2_E_and_I_rates"))
    models = {
        "M_full": [0, 1, 2, 3, 4, 5, 6, 7],
        "M_no_adapt": [0, 1, 2, 3, 4],           # g_a = b_a = 0
        "M_no_I_rec": [0, 1, 2, 4, 5, 6, 7],     # w_II = 0
        "M_fast_E_fixed": [0, 1, 2, 3, 5, 6, 7], # tau_E fixed at 5 ms
    }
    falsification = {}
    for mname, active in models.items():
        rmses = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            y_obs = y_clean + rng.normal(0.0, sigma_obs, size=y_clean.shape)
            x0 = eta0[active] + rng.uniform(-0.15, 0.15, size=len(active))
            bnds = [(float(eta0[j] - 1.5), float(eta0[j] + 1.5)) for j in active]

            def _obj(x):
                e = eta0.copy()
                if mname == "M_no_adapt":
                    e[5] = -20.0
                    e[7] = -20.0
                elif mname == "M_no_I_rec":
                    e[3] = -20.0
                elif mname == "M_fast_E_fixed":
                    e[4] = np.log(5.0)
                for k, j in enumerate(active):
                    e[j] = x[k]
                pred = np.asarray(_extract_obs(*_sim_ei_rate(jnp.asarray(e), ie_p4_j, ii_p4_j), "O2_E_and_I_rates"))
                return float(np.mean(((pred - y_obs) / sigma_obs) ** 2))

            res = minimize(_obj, x0, method="Powell", bounds=bnds, options={"maxfev": 180, "ftol": 1e-4})
            rmses.append(float(np.sqrt(res.fun) * sigma_obs))
        falsification[mname] = {
            "mean_rmse": float(np.mean(rmses)),
            "sd_rmse": float(np.std(rmses, ddof=1)),
            "chi2_ratio_vs_sigma": float(np.mean(rmses) / sigma_obs),
        }

    # --- 7B: Gate-justified spiking E-I AdEx transfer check ---
    t_rate_start = time.time()
    _ = _sim_ei_rate(jnp.asarray(eta0), ie_p4_j, ii_p4_j)
    rate_wall_s = time.time() - t_rate_start
    spk_p1_o1 = _run_spiking_ei_transfer("P1_E_step", "O1_E_rate_only")
    spk_p4_o2 = _run_spiking_ei_transfer("P4_paired_E_I_protocol", "O2_E_and_I_rates")

    payload = {
        "schema_version": "jaxfne_research.biophys_block7_circuit_discrimination.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "dev_seeds": seeds,
        "elapsed_s": float(time.time() - t0),
        "part_7a_factorial_4x3": factorial,
        "part_7a_mechanism_falsification_p4_o2": falsification,
        "part_7b_spiking_ei_transfer": {
            "rate_eval_wall_s": float(rate_wall_s),
            "P1_E_step_O1_E_only": spk_p1_o1,
            "P4_paired_O2_E_and_I": spk_p4_o2,
            "spiking_to_rate_cost_ratio": float(spk_p4_o2["wall_s"] / max(rate_wall_s, 1e-6)),
            "transfer_note": "Checks whether paired E/I perturbation + dual E/I readout improves adapt-vs-inh discriminability in compact spiking AdEx circuits.",
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
