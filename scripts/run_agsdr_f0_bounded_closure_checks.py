#!/usr/bin/env python3
"""Block A Closure Checks:
1. Verify exact forward correspondence (max_spike_diff == 0.0 AND max_v_diff_mV < 1e-4)
   between our AdEx STE wrapper and jaxfne.emitters_adex.simulate_adex(record_v=True).
2. Compare reset-step differentiation modes on the real recurrent E-I AdEx task:
   - reset_grad="soft_ste": V_new = spk_f * Vreset + (1 - spk_f) * v_cand
   - reset_grad="stop_reset": V_new = jnp.where(spk_b, Vreset, v_cand)
3. Reference-gradient uncertainty convergence across M in {4, 8, 16, 32} CRN seeds at
   trajectory checkpoints t in {0, 15, 50}: split-half cos, relative SE, and bootstrap
   95% CI on cos(S, g_ref).

Disjoint dev seeds [9101..9104] only. Zero held seeds touched.
Outputs: results/agsdr/agsdr_f0_bounded_closure_checks_v1.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxfne.emitters_adex import AdExParams, simulate_adex

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_agsdr_f0_adex_gradient_audit as f0

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_f0_bounded_closure_checks_v1.json"


def _simulate_ei_adex_reset_mode(
    theta: jax.Array,
    noise_pA: jax.Array,
    net: dict[str, Any],
    *,
    surrogate_beta: float | None = 0.5,
    reset_grad: str = "soft_ste",
) -> tuple[jax.Array, jax.Array]:
    """Recurrent E-I AdEx emitting V_new (matching simulate_adex(record_v=True) exactly)."""
    p: AdExParams = net["params"]
    scales_w = jnp.exp(jnp.clip(theta[:4], -2.0, 2.0))
    scale_ie = jnp.exp(jnp.clip(theta[4], -1.5, 1.5))
    scale_ii = jnp.exp(jnp.clip(theta[5], -1.5, 1.5))

    edge_w = net["edge_w_base"] * scales_w[net["edge_cls"]]
    edge_pre = net["edge_pre"]
    edge_post = net["edge_post"]
    edge_rec = net["edge_rec"]
    edge_delay = net["edge_delay"]

    i_e = f0.I_EXT_E_NOM * scale_ie + noise_pA[:, :f0.N_E]
    i_i = f0.I_EXT_I_NOM * scale_ii + noise_pA[:, f0.N_E:]
    I_ext = jnp.concatenate([i_e, i_i], axis=1)

    max_delay = int(np.max(np.asarray(edge_delay)))
    n_rec = 2
    rev = jnp.asarray(f0.REC_REV_MV, dtype=jnp.float32)
    tau = jnp.asarray(f0.REC_TAU_MS, dtype=jnp.float32)
    decay = jnp.exp(-f0.DT_MS / tau)
    v_thr = jnp.where(jnp.isnan(p.Vpeak_mV), p.VT_mV + 5.0 * p.Delta_mV, p.Vpeak_mV)
    is_lif = p.Delta_mV == 0.0
    safe_delta = jnp.where(is_lif, jnp.ones_like(p.Delta_mV), p.Delta_mV)
    n_ref = jnp.round(p.Tref_ms / f0.DT_MS).astype(jnp.int32)

    buf_len = max_delay + 1
    g_init = jnp.zeros((n_rec, f0.N_TOT), dtype=jnp.float32)
    ring_init = jnp.zeros((buf_len, n_rec, f0.N_TOT), dtype=jnp.float32)
    V0 = jnp.asarray(p.EL_mV, dtype=jnp.float32)
    w0 = jnp.zeros((f0.N_TOT,), dtype=jnp.float32)
    ref0 = jnp.zeros((f0.N_TOT,), dtype=jnp.int32)

    def _step(carry, xs):
        V, w, ref, g, ring, t = carry
        i_ext_t = xs
        slot = t % buf_len
        g_in = ring[slot]
        ring = ring.at[slot].set(jnp.zeros((n_rec, f0.N_TOT), dtype=jnp.float32))
        g_new = g * decay[:, None] + g_in

        i_syn = jnp.sum(g_new * (rev[:, None] - V[None, :]), axis=0)
        I_tot = i_ext_t + i_syn

        arg = jnp.minimum((V - p.VT_mV) / safe_delta, 20.0)
        exp_curr = jnp.where(is_lif, jnp.zeros_like(arg), p.gL_nS * p.Delta_mV * jnp.exp(arg))
        dV = (p.gL_nS * (p.EL_mV - V) + exp_curr - w + I_tot) / p.C_pF * f0.DT_MS
        dw_act = (p.a_nS * (V - p.EL_mV) - w) / p.tauw_ms * f0.DT_MS
        dw_ref = (p.a_nS * (p.Vreset_mV - p.EL_mV) - w) / p.tauw_ms * f0.DT_MS
        active = ref <= 0
        v_cand = V + dV
        if surrogate_beta is None:
            spk_f = (active & (v_cand >= v_thr)).astype(jnp.float32)
        else:
            spk_raw = f0._spike_ste_sigmoid(v_cand - v_thr, jnp.asarray(surrogate_beta, dtype=jnp.float32))
            spk_f = jnp.where(active, spk_raw, jnp.zeros_like(spk_raw))
        spk_b = spk_f > 0.5
        if reset_grad == "soft_ste":
            V_new = spk_f * p.Vreset_mV + (1.0 - spk_f) * jnp.where(active, v_cand, p.Vreset_mV)
            w_new = jnp.where(active, w + dw_act + spk_f * p.b_pA, w + dw_ref)
        elif reset_grad == "stop_reset":
            V_new = jnp.where(spk_b, p.Vreset_mV, jnp.where(active, v_cand, p.Vreset_mV))
            w_new = jnp.where(active, w + dw_act + jnp.where(spk_b, p.b_pA, 0.0), w + dw_ref)
        else:
            raise ValueError(reset_grad)
        ref_new = jnp.where(spk_b, n_ref, jnp.maximum(ref - 1, 0))

        arr_slot = (t + edge_delay) % buf_len
        contrib = spk_f[edge_pre] * edge_w
        ring = ring.at[arr_slot, edge_rec, edge_post].add(contrib)
        return (V_new, w_new, ref_new, g_new, ring, t + 1), (spk_f, V_new)

    _, (spks, vs) = jax.lax.scan(_step, (V0, w0, ref0, g_init, ring_init, jnp.int32(0)), I_ext)
    return spks, vs


def _bootstrap_cos_ci(s_vec: np.ndarray, g_all: np.ndarray, *, n_boot: int = 400, seed: int = 9301) -> list[float]:
    rng = np.random.default_rng(seed)
    m = g_all.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        g_b = np.mean(g_all[idx], axis=0)
        vals.append(f0._cos_sim(s_vec, g_b))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    t0 = time.perf_counter()
    net = f0._build_base_connectivity(f0.TRUTH_SEED)
    d = len(f0.PARAM_NAMES)

    # 1. Exact forward correspondence check against simulate_adex(record_v=True)
    th0 = jnp.zeros((d,), dtype=jnp.float32)
    ns_chk = f0._make_noise_array(99999)
    spks_soft, vs_soft = _simulate_ei_adex_reset_mode(th0, ns_chk, net, surrogate_beta=0.5, reset_grad="soft_ste")
    spks_stop, vs_stop = _simulate_ei_adex_reset_mode(th0, ns_chk, net, surrogate_beta=0.5, reset_grad="stop_reset")
    I_ext = jnp.concatenate([f0.I_EXT_E_NOM + ns_chk[:, :f0.N_E], f0.I_EXT_I_NOM + ns_chk[:, f0.N_E:]], axis=1)
    out_ref = simulate_adex(
        params=net["params"],
        I_ext_pA=I_ext,
        dt_ms=f0.DT_MS,
        n_steps=f0.N_STEPS,
        decay="exp",
        edge_pre=np.asarray(net["edge_pre"], dtype=np.int32),
        edge_post=np.asarray(net["edge_post"], dtype=np.int32),
        edge_weight_nS=np.asarray(net["edge_w_base"], dtype=np.float32),
        edge_receptor=np.asarray(net["edge_rec"], dtype=np.int32),
        edge_delay_steps=np.asarray(net["edge_delay"], dtype=np.int32),
        receptor_reversal_mV=f0.REC_REV_MV,
        receptor_tau_ms=f0.REC_TAU_MS,
        record_v=True,
    )
    ref_spks = np.asarray(out_ref["spikes"], dtype=np.float32)
    ref_v = np.asarray(out_ref["V"], dtype=np.float32)
    fwd_check = {
        "soft_ste_max_spike_diff": float(np.max(np.abs(np.asarray(spks_soft) - ref_spks))),
        "soft_ste_max_v_diff_mV": float(np.max(np.abs(np.asarray(vs_soft) - ref_v))),
        "stop_reset_max_spike_diff": float(np.max(np.abs(np.asarray(spks_stop) - ref_spks))),
        "stop_reset_max_v_diff_mV": float(np.max(np.abs(np.asarray(vs_stop) - ref_v))),
    }
    print("Forward check:", json.dumps(fwd_check), flush=True)

    # Target observables
    theta_star = jnp.array([0.35, -0.30, 0.25, -0.25, 0.18, -0.15], dtype=jnp.float32)
    truth_noises = jnp.stack([f0._make_noise_array(f0.TRUTH_SEED + 100 + k) for k in range(8)], axis=0)
    scales = jnp.asarray(f0.OBS_SCALES, dtype=jnp.float32)

    @jax.jit
    def _obs_hard(th, ns):
        s, v = _simulate_ei_adex_reset_mode(th, ns, net, surrogate_beta=None, reset_grad="stop_reset")
        return f0._observables_from_trace(s, v, soft_rate=False)

    obs_target = jnp.mean(jax.vmap(lambda ns: _obs_hard(theta_star, ns))(truth_noises), axis=0)

    def _loss_hard(th, ns):
        r = (_obs_hard(th, ns) - obs_target) / scales
        return 0.5 * jnp.sum(r * r)

    def _make_vg(reset_grad: str):
        def _loss(th, ns):
            s, v = _simulate_ei_adex_reset_mode(th, ns, net, surrogate_beta=0.5, reset_grad=reset_grad)
            r = (f0._observables_from_trace(s, v, soft_rate=False) - obs_target) / scales
            return 0.5 * jnp.sum(r * r)
        return jax.jit(jax.value_and_grad(_loss))

    vg_soft = _make_vg("soft_ste")
    vg_stop = _make_vg("stop_reset")
    eye_d = jnp.eye(d, dtype=jnp.float32)

    @jax.jit
    def _crn_grads(th, noises, sigma=0.02):
        def _one(ns):
            def _pair(ei):
                lp = _loss_hard(th + sigma * ei, ns)
                lm = _loss_hard(th - sigma * ei, ns)
                return (lp - lm) / (2.0 * sigma)
            return jax.vmap(_pair)(eye_d)
        return jax.vmap(_one)(noises)

    # 2. Check M in {4, 8, 16, 32} uncertainty convergence & both reset modes at t in {0, 15, 50}
    m_list = [4, 8, 16, 32]
    ckpt_rows = []
    for seed in (9101, 9102):
        crn_32 = jnp.stack([f0._make_noise_array(seed * 100 + k) for k in range(32)], axis=0)
        opt_noise = crn_32[0]
        opt = optax.adamw(learning_rate=0.04, weight_decay=0.0)
        th = jnp.zeros((d,), dtype=jnp.float32)
        st = opt.init(th)
        for t in range(51):
            _, g_soft = vg_soft(th, opt_noise)
            if t in (0, 15, 50):
                _, g_stop = vg_stop(th, opt_noise)
                g_all = np.asarray(_crn_grads(th, crn_32, 0.02), dtype=np.float64)  # (32, d)
                s_soft = np.asarray(g_soft, dtype=np.float64)
                s_stop = np.asarray(g_stop, dtype=np.float64)
                m_stats = {}
                for M in m_list:
                    sub = g_all[:M]
                    g_mu = np.mean(sub, axis=0)
                    g_se = np.linalg.norm(np.std(sub, axis=0, ddof=1) / math.sqrt(M))
                    half = M // 2
                    sp_cos = f0._cos_sim(np.mean(sub[:half], axis=0), np.mean(sub[half:], axis=0))
                    m_stats[str(M)] = {
                        "split_half_cos": sp_cos,
                        "rel_se": float(g_se / max(float(np.linalg.norm(g_mu)), 1e-12)),
                        "soft_ste_cos": f0._cos_sim(s_soft, g_mu),
                        "stop_reset_cos": f0._cos_sim(s_stop, g_mu),
                        "soft_ste_ci95": _bootstrap_cos_ci(s_soft, sub, seed=seed + M + t),
                        "stop_reset_ci95": _bootstrap_cos_ci(s_stop, sub, seed=seed + 100 + M + t),
                    }
                ckpt_rows.append({
                    "seed": seed,
                    "step": t,
                    "cos_soft_vs_stop": f0._cos_sim(s_soft, s_stop),
                    "m_convergence": m_stats,
                })
            u, st = opt.update(g_soft, st, th)
            th = optax.apply_updates(th, u)

    agg_m = {}
    for M in m_list:
        ms = [r["m_convergence"][str(M)] for r in ckpt_rows]
        agg_m[str(M)] = {
            "mean_split_half_cos": float(np.mean([x["split_half_cos"] for x in ms])),
            "mean_rel_se": float(np.mean([x["rel_se"] for x in ms])),
            "mean_soft_ste_cos": float(np.mean([x["soft_ste_cos"] for x in ms])),
            "mean_stop_reset_cos": float(np.mean([x["stop_reset_cos"] for x in ms])),
        }

    report = {
        "schema_version": "agsdr_f0_bounded_closure_checks_v1",
        "held_seeds_untouched": True,
        "forward_correspondence": fwd_check,
        "mean_cos_soft_vs_stop_reset": float(np.mean([r["cos_soft_vs_stop"] for r in ckpt_rows])),
        "m_convergence_aggregated": agg_m,
        "checkpoints": ckpt_rows,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "forward_correspondence": fwd_check,
        "mean_cos_soft_vs_stop_reset": report["mean_cos_soft_vs_stop_reset"],
        "m_convergence_aggregated": agg_m,
        "elapsed_s": report["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
