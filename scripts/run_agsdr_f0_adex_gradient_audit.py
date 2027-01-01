#!/usr/bin/env python3
"""Block B (F0): Discriminating surrogate-vs-reference gradient audit on real
recurrent E-I AdEx optimization trajectories (jaxfne==0.5.17).

Measures along real AdamW-on-surrogate trajectories (dev seeds [9101..9104]):
- Directional alignment cos(S, g_ref) + split-half noise-ceiling
- Relative L2 error ||S - g_ref|| / ||g_ref|| & unit-vector error
- Magnitude calibration ||S|| / ||g_ref|| & optimal scalar c*
- Sign agreement & directional descent derivative g_ref . (-S / ||S||)
- Smoothing bias (sigma sweep {0.005, 0.02, 0.05, 0.10}) vs MC noise (split-half)
- Jacobian conditioning kappa(J_ref) vs kappa(J_ad) via jax.jacfwd
- Near-stationary stall behavior & equal-cost improvement on independent seeds [9201..9208]
- Measured wall-clock T_fwd, T_bwd, T_zo_batch

Hard firewalls: fresh disjoint seeds only; never touches held seeds or results/outputs.
Outputs: results/agsdr/agsdr_f0_adex_gradient_audit_v1.json
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxfne.emitters_adex import AdExParams, make_adex_params, simulate_adex

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_f0_adex_gradient_audit_v1.json"

DEV_SEEDS = [9101, 9102, 9103, 9104]
EVAL_SEEDS = [9201, 9202, 9203, 9204, 9205, 9206, 9207, 9208]
TRUTH_SEED = 90001
PARAM_NAMES = ("log_w_EI", "log_w_IE", "log_w_II", "log_w_EE", "log_I_E", "log_I_I")
OBS_NAMES = ("r_E_hz", "r_I_hz", "std_rE_bin", "log_gamma_pow", "mean_VE_mV")
OBS_SCALES = np.array([20.0, 40.0, 20.0, 2.0, 10.0], dtype=np.float32)

# Network geometry (authentic E-I PING AdEx architecture from P5b)
N_E = 40
N_I = 10
N_TOT = N_E + N_I
DT_MS = 0.2
T_TOTAL_MS = 350.0
T_BURN_MS = 100.0
BIN_MS = 5.0
N_STEPS = int(round(T_TOTAL_MS / DT_MS))      # 1750
BURN_STEPS = int(round(T_BURN_MS / DT_MS))    # 500
BIN_STEPS = int(round(BIN_MS / DT_MS))        # 25
N_EVAL_STEPS = N_STEPS - BURN_STEPS           # 1250
N_BINS = N_EVAL_STEPS // BIN_STEPS            # 50

I_EXT_E_NOM = 510.0
I_EXT_I_NOM = 90.0
NOISE_STD_PA = 35.0
REC_REV_MV = (0.0, -80.0)
REC_TAU_MS = (2.0, 8.0)


@jax.custom_jvp
def _spike_ste_sigmoid(x: jax.Array, beta: jax.Array) -> jax.Array:
    return (x >= 0.0).astype(x.dtype)


@_spike_ste_sigmoid.defjvp
def _spike_ste_sigmoid_jvp(primals, tangents):
    x, beta = primals
    x_dot, _ = tangents
    s = jax.nn.sigmoid(beta * x)
    return (x >= 0.0).astype(x.dtype), beta * s * (1.0 - s) * x_dot


def _build_base_connectivity(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    cell_types = ["E"] * N_E + ["PV"] * N_I
    params: AdExParams = make_adex_params(cell_types)

    pre_list: list[int] = []
    post_list: list[int] = []
    w_list: list[float] = []
    rec_list: list[int] = []
    del_list: list[int] = []
    cls_list: list[int] = []  # 0=EI, 1=IE, 2=II, 3=EE

    for i in range(N_E):
        targets = rng.choice(np.arange(N_E, N_TOT), size=max(1, int(0.60 * N_I)), replace=False)
        for j in targets:
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(2.8)
            rec_list.append(0)
            del_list.append(6)
            cls_list.append(0)
    for i in range(N_E, N_TOT):
        targets = rng.choice(np.arange(0, N_E), size=max(1, int(0.60 * N_E)), replace=False)
        for j in targets:
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(3.8)
            rec_list.append(1)
            del_list.append(8)
            cls_list.append(1)
    for i in range(N_E, N_TOT):
        pool = [j for j in range(N_E, N_TOT) if j != i]
        targets = rng.choice(pool, size=max(1, int(0.30 * len(pool))), replace=False)
        for j in targets:
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(1.2)
            rec_list.append(1)
            del_list.append(6)
            cls_list.append(2)
    for i in range(N_E):
        pool = [j for j in range(N_E) if j != i]
        targets = rng.choice(pool, size=max(1, int(0.10 * len(pool))), replace=False)
        for j in targets:
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(0.35)
            rec_list.append(0)
            del_list.append(6)
            cls_list.append(3)

    return {
        "params": params,
        "edge_pre": jnp.asarray(pre_list, dtype=jnp.int32),
        "edge_post": jnp.asarray(post_list, dtype=jnp.int32),
        "edge_w_base": jnp.asarray(w_list, dtype=jnp.float32),
        "edge_rec": jnp.asarray(rec_list, dtype=jnp.int32),
        "edge_delay": jnp.asarray(del_list, dtype=jnp.int32),
        "edge_cls": jnp.asarray(cls_list, dtype=jnp.int32),
    }


def _make_noise_array(seed: int) -> jax.Array:
    rng = np.random.default_rng(int(seed))
    return jnp.asarray(rng.normal(0.0, NOISE_STD_PA, size=(N_STEPS, N_TOT)), dtype=jnp.float32)


def _simulate_ei_adex(
    theta: jax.Array,
    noise_pA: jax.Array,
    net: dict[str, Any],
    *,
    surrogate_beta: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Recurrent E-I AdEx network matching jaxfne.emitters_adex.simulate_adex(decay='exp').

    When surrogate_beta is not None, applies straight-through sigmoid surrogate on spike emission
    while keeping forward state/spikes identical to simulate_adex.
    """
    p: AdExParams = net["params"]
    scales_w = jnp.exp(jnp.clip(theta[:4], -2.0, 2.0))
    scale_ie = jnp.exp(jnp.clip(theta[4], -1.5, 1.5))
    scale_ii = jnp.exp(jnp.clip(theta[5], -1.5, 1.5))

    edge_w = net["edge_w_base"] * scales_w[net["edge_cls"]]
    edge_pre = net["edge_pre"]
    edge_post = net["edge_post"]
    edge_rec = net["edge_rec"]
    edge_delay = net["edge_delay"]

    i_e = I_EXT_E_NOM * scale_ie + noise_pA[:, :N_E]
    i_i = I_EXT_I_NOM * scale_ii + noise_pA[:, N_E:]
    I_ext = jnp.concatenate([i_e, i_i], axis=1)

    max_delay = int(np.max(np.asarray(edge_delay)))
    n_rec = 2
    rev = jnp.asarray(REC_REV_MV, dtype=jnp.float32)
    tau = jnp.asarray(REC_TAU_MS, dtype=jnp.float32)
    decay = jnp.exp(-DT_MS / tau)
    v_thr = jnp.where(jnp.isnan(p.Vpeak_mV), p.VT_mV + 5.0 * p.Delta_mV, p.Vpeak_mV)
    is_lif = p.Delta_mV == 0.0
    safe_delta = jnp.where(is_lif, jnp.ones_like(p.Delta_mV), p.Delta_mV)
    n_ref = jnp.round(p.Tref_ms / DT_MS).astype(jnp.int32)

    buf_len = max_delay + 1
    g_init = jnp.zeros((n_rec, N_TOT), dtype=jnp.float32)
    ring_init = jnp.zeros((buf_len, n_rec, N_TOT), dtype=jnp.float32)
    V0 = jnp.asarray(p.EL_mV, dtype=jnp.float32)
    w0 = jnp.zeros((N_TOT,), dtype=jnp.float32)
    ref0 = jnp.zeros((N_TOT,), dtype=jnp.int32)

    def _step(carry, xs):
        V, w, ref, g, ring, t = carry
        i_ext_t = xs
        slot = t % buf_len
        g_in = ring[slot]
        ring = ring.at[slot].set(jnp.zeros((n_rec, N_TOT), dtype=jnp.float32))
        g_new = g * decay[:, None] + g_in

        i_syn = jnp.sum(g_new * (rev[:, None] - V[None, :]), axis=0)
        I_tot = i_ext_t + i_syn

        arg = jnp.minimum((V - p.VT_mV) / safe_delta, 20.0)
        exp_curr = jnp.where(is_lif, jnp.zeros_like(arg), p.gL_nS * p.Delta_mV * jnp.exp(arg))
        dV = (p.gL_nS * (p.EL_mV - V) + exp_curr - w + I_tot) / p.C_pF * DT_MS
        dw_act = (p.a_nS * (V - p.EL_mV) - w) / p.tauw_ms * DT_MS
        dw_ref = (p.a_nS * (p.Vreset_mV - p.EL_mV) - w) / p.tauw_ms * DT_MS
        active = ref <= 0
        v_cand = V + dV
        if surrogate_beta is None:
            spk_f = (active & (v_cand >= v_thr)).astype(jnp.float32)
        else:
            spk_raw = _spike_ste_sigmoid(v_cand - v_thr, jnp.asarray(surrogate_beta, dtype=jnp.float32))
            spk_f = jnp.where(active, spk_raw, jnp.zeros_like(spk_raw))
        spk_b = spk_f > 0.5
        V_new = spk_f * p.Vreset_mV + (1.0 - spk_f) * jnp.where(active, v_cand, p.Vreset_mV)
        w_new = jnp.where(active, w + dw_act + spk_f * p.b_pA, w + dw_ref)
        ref_new = jnp.where(spk_b, n_ref, jnp.maximum(ref - 1, 0))

        # Scatter delayed spikes into ring buffer
        arr_slot = (t + edge_delay) % buf_len
        contrib = spk_f[edge_pre] * edge_w
        ring = ring.at[arr_slot, edge_rec, edge_post].add(contrib)
        return (V_new, w_new, ref_new, g_new, ring, t + 1), (spk_f, V)

    _, (spks, vs) = jax.lax.scan(_step, (V0, w0, ref0, g_init, ring_init, jnp.int32(0)), I_ext)
    return spks, vs


def _observables_from_trace(spks: jax.Array, vs: jax.Array, *, soft_rate: bool = False) -> jax.Array:
    eval_s = spks[BURN_STEPS:]
    eval_v = vs[BURN_STEPS:]
    dur_s = N_EVAL_STEPS * DT_MS / 1000.0
    if soft_rate:
        # Smooth voltage-based firing proxy matching soft-readout spirit (properly dt-normalized crossing)
        v_prev = eval_v[:-1]
        v_curr = eval_v[1:]
        cross = jax.nn.sigmoid((v_curr - (-30.0)) / 3.0) * jax.nn.sigmoid(((-30.0) - v_prev) / 3.0)
        r_E = jnp.sum(cross[:, :N_E]) / (dur_s * N_E)
        r_I = jnp.sum(cross[:, N_E:]) / (dur_s * N_I)
        e_bins = jnp.mean(cross[:, :N_E], axis=1)
        e_bins = jnp.pad(e_bins, (0, 1)).reshape(N_BINS, BIN_STEPS)
        pop_rate = jnp.sum(e_bins, axis=1) / (BIN_MS / 1000.0)
    else:
        r_E = jnp.sum(eval_s[:, :N_E]) / (dur_s * N_E)
        r_I = jnp.sum(eval_s[:, N_E:]) / (dur_s * N_I)
        e_bins = jnp.mean(eval_s[:, :N_E], axis=1).reshape(N_BINS, BIN_STEPS)
        pop_rate = jnp.sum(e_bins, axis=1) / (BIN_MS / 1000.0)

    std_rE = jnp.sqrt(jnp.var(pop_rate) + 1e-6)
    pop_c = pop_rate - jnp.mean(pop_rate)
    spec = jnp.abs(jnp.fft.rfft(pop_c)) ** 2
    freqs = jnp.fft.rfftfreq(N_BINS, d=BIN_MS / 1000.0)
    gmask = ((freqs >= 25.0) & (freqs <= 55.0)).astype(jnp.float32)
    gamma_pow = jnp.sum(spec * gmask) / jnp.maximum(jnp.sum(gmask), 1.0)
    log_gp = jnp.log(gamma_pow + 1.0)
    mean_ve = jnp.mean(jnp.clip(eval_v[:, :N_E], -90.0, 20.0))
    return jnp.stack([r_E, r_I, std_rE, log_gp, mean_ve])


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _verify_bit_identity(net: dict[str, Any]) -> dict[str, Any]:
    """Verify our STE forward pass matches jaxfne.emitters_adex.simulate_adex exactly."""
    th0 = jnp.zeros((len(PARAM_NAMES),), dtype=jnp.float32)
    noise = _make_noise_array(99999)
    spks_ste, vs_ste = _simulate_ei_adex(th0, noise, net, surrogate_beta=0.5)

    I_ext = jnp.concatenate([I_EXT_E_NOM + noise[:, :N_E], I_EXT_I_NOM + noise[:, N_E:]], axis=1)
    out_ref = simulate_adex(
        params=net["params"],
        I_ext_pA=I_ext,
        dt_ms=DT_MS,
        n_steps=N_STEPS,
        decay="exp",
        edge_pre=np.asarray(net["edge_pre"], dtype=np.int32),
        edge_post=np.asarray(net["edge_post"], dtype=np.int32),
        edge_weight_nS=np.asarray(net["edge_w_base"], dtype=np.float32),
        edge_receptor=np.asarray(net["edge_rec"], dtype=np.int32),
        edge_delay_steps=np.asarray(net["edge_delay"], dtype=np.int32),
        receptor_reversal_mV=REC_REV_MV,
        receptor_tau_ms=REC_TAU_MS,
        record_v=True,
    )
    spk_diff = float(np.max(np.abs(np.asarray(spks_ste) - np.asarray(out_ref["spikes"], dtype=np.float32))))
    v_diff = float(np.max(np.abs(np.asarray(vs_ste) - np.asarray(out_ref["V"], dtype=np.float32))))
    r_e = float(np.sum(np.asarray(spks_ste)[BURN_STEPS:, :N_E]) / ((N_EVAL_STEPS * DT_MS / 1000.0) * N_E))
    r_i = float(np.sum(np.asarray(spks_ste)[BURN_STEPS:, N_E:]) / ((N_EVAL_STEPS * DT_MS / 1000.0) * N_I))
    return {
        "max_spike_diff": spk_diff,
        "max_v_diff_mV": v_diff,
        "nominal_r_E_hz": r_e,
        "nominal_r_I_hz": r_i,
        "forward_matches_simulate_adex": bool(spk_diff == 0.0 and v_diff < 1e-4),
    }


def _stats_list(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    t_crit = 3.182446 if n == 4 else (2.364624 if n == 8 else 1.96)
    return {"mean": mu, "sd": sd, "sem": sem, "n": n, "ci95_low": mu - t_crit * sem, "ci95_high": mu + t_crit * sem}


def main() -> None:
    t_start = time.perf_counter()
    net = _build_base_connectivity(TRUTH_SEED)
    id_check = _verify_bit_identity(net)
    print("Bit-identity check:", json.dumps(id_check), flush=True)

    # Synthetic off-center ground truth theta*
    theta_star = jnp.array([0.35, -0.30, 0.25, -0.25, 0.18, -0.15], dtype=jnp.float32)
    truth_noises = jnp.stack([_make_noise_array(TRUTH_SEED + 100 + k) for k in range(8)], axis=0)
    scales = jnp.asarray(OBS_SCALES, dtype=jnp.float32)

    @jax.jit
    def _obs_hard(th, ns):
        s, v = _simulate_ei_adex(th, ns, net, surrogate_beta=None)
        return _observables_from_trace(s, v, soft_rate=False)

    obs_target = jnp.mean(jax.vmap(lambda ns: _obs_hard(theta_star, ns))(truth_noises), axis=0)
    print("Target observables:", dict(zip(OBS_NAMES, [float(x) for x in obs_target])), flush=True)

    def _residual_hard(th, ns):
        return (_obs_hard(th, ns) - obs_target) / scales

    def _loss_hard(th, ns):
        r = _residual_hard(th, ns)
        return 0.5 * jnp.sum(r * r)

    def _make_surr_fns(beta: float | None, soft_rate: bool = False):
        def _res(th, ns):
            s, v = _simulate_ei_adex(th, ns, net, surrogate_beta=beta)
            return (_observables_from_trace(s, v, soft_rate=soft_rate) - obs_target) / scales

        def _loss(th, ns):
            r = _res(th, ns)
            return 0.5 * jnp.sum(r * r)

        return jax.jit(jax.value_and_grad(_loss)), jax.jit(jax.jacfwd(_res))

    vg_ste05, jf_ste05 = _make_surr_fns(beta=0.5, soft_rate=False)
    vg_ste20, _ = _make_surr_fns(beta=2.0, soft_rate=False)
    vg_soft, _ = _make_surr_fns(beta=None, soft_rate=True)

    d = len(PARAM_NAMES)
    eye_d = jnp.eye(d, dtype=jnp.float32)

    @jax.jit
    def _crn_fd_jacobian(th: jax.Array, noises: jax.Array, sigma: float):
        """Antithetic CRN finite-difference residual Jacobian & loss gradient.
        noises: (M, N_STEPS, N_TOT). Returns J_ref (m, d, M), g_ref (d, M), loss_0 (M,).
        """
        def _eval_one_seed(ns):
            r0 = _residual_hard(th, ns)
            l0 = 0.5 * jnp.sum(r0 * r0)
            def _pair(e_i):
                rp = _residual_hard(th + sigma * e_i, ns)
                rm = _residual_hard(th - sigma * e_i, ns)
                lp = 0.5 * jnp.sum(rp * rp)
                lm = 0.5 * jnp.sum(rm * rm)
                return (rp - rm) / (2.0 * sigma), (lp - lm) / (2.0 * sigma)
            J_cols, g_cols = jax.vmap(_pair)(eye_d)  # (d, m), (d,)
            return J_cols.T, g_cols, r0, l0

        return jax.vmap(_eval_one_seed)(noises)

    eval_noises = jnp.stack([_make_noise_array(s) for s in EVAL_SEEDS], axis=0)
    loss_eval_jit = jax.jit(lambda th: jnp.mean(jax.vmap(lambda ns: _loss_hard(th, ns))(eval_noises)))
    fwd_single_jit = jax.jit(_loss_hard)

    # Timing benchmarks (warmup + 5 reps)
    th_bench = jnp.zeros((d,), dtype=jnp.float32)
    ns_bench = _make_noise_array(9101)
    ns_batch4 = jnp.stack([_make_noise_array(9101 + k) for k in range(4)], axis=0)
    fwd_single_jit(th_bench, ns_bench).block_until_ready()
    vg_ste05(th_bench, ns_bench)[1].block_until_ready()
    _crn_fd_jacobian(th_bench, ns_batch4, 0.02)[1].block_until_ready()

    t0 = time.perf_counter()
    for _ in range(5):
        fwd_single_jit(th_bench, ns_bench).block_until_ready()
    t_fwd_s = (time.perf_counter() - t0) / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        vg_ste05(th_bench, ns_bench)[1].block_until_ready()
    t_bwd_s = (time.perf_counter() - t0) / 5.0

    t0 = time.perf_counter()
    for _ in range(3):
        _crn_fd_jacobian(th_bench, ns_batch4, 0.02)[1].block_until_ready()
    t_zo_4seeds_s = (time.perf_counter() - t0) / 3.0

    timing = {
        "T_fwd_single_ms": t_fwd_s * 1e3,
        "T_bwd_ste_single_ms": t_bwd_s * 1e3,
        "T_zo_2d_4seeds_ms": t_zo_4seeds_s * 1e3,
        "ratio_bwd_over_fwd": t_bwd_s / max(t_fwd_s, 1e-12),
        "ratio_zo4seeds_over_bwd": t_zo_4seeds_s / max(t_bwd_s, 1e-12),
        "ratio_zo1seed_est_over_bwd": (t_zo_4seeds_s / 4.0) / max(t_bwd_s, 1e-12),
    }
    print("Timing:", json.dumps(timing), flush=True)

    # Checkpoints along AdamW-on-S-STE(beta=0.5) trajectory
    ckpt_steps = [0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 59]
    n_opt = 60
    sigmas = [0.005, 0.02, 0.05, 0.10]

    per_seed_summaries = []
    sigma_sweep_agg: dict[str, list[float]] = {str(s): [] for s in sigmas}
    ckpt_records_by_t: dict[int, list[dict[str, Any]]] = {t: [] for t in ckpt_steps}
    eq_cost_probes = []

    for seed in DEV_SEEDS:
        print(f"--- Seed {seed} ---", flush=True)
        crn_noises = jnp.stack([_make_noise_array(seed * 100 + k) for k in range(16)], axis=0)
        opt_noise = crn_noises[0]
        opt = optax.adamw(learning_rate=0.04, weight_decay=0.0)
        th = jnp.zeros((d,), dtype=jnp.float32)
        st = opt.init(th)
        loss_init_eval = float(loss_eval_jit(th))
        loss_hist_eval = []

        for t in range(n_opt):
            l_ste05, g_ste05 = vg_ste05(th, opt_noise)
            if t in ckpt_steps:
                _, g_ste20 = vg_ste20(th, opt_noise)
                _, g_soft = vg_soft(th, opt_noise)
                J_ad = np.asarray(jf_ste05(th, opt_noise), dtype=np.float64)
                # Reference gradient at primary sigma=0.02, M=16 CRN seeds
                J_all, g_all, r0_all, l0_all = _crn_fd_jacobian(th, crn_noises, 0.02)
                g_all_np = np.asarray(g_all, dtype=np.float64)  # (16, d)
                J_all_np = np.asarray(J_all, dtype=np.float64)  # (16, m, d)
                r0_mean = np.mean(np.asarray(r0_all, dtype=np.float64), axis=0)
                g_ref = np.mean(g_all_np, axis=0)
                g_ref_A = np.mean(g_all_np[:8], axis=0)
                g_ref_B = np.mean(g_all_np[8:], axis=0)
                split_cos = _cos_sim(g_ref_A, g_ref_B)
                # Spearman-Brown corrected noise ceiling
                sb_ceil = math.sqrt(max(0.0, 2.0 * split_cos / (1.0 + max(split_cos, -0.99)))) if split_cos > 0 else 0.0
                g_se = float(np.linalg.norm(np.std(g_all_np, axis=0, ddof=1) / math.sqrt(16.0)))
                J_ref = np.mean(J_all_np, axis=0)

                s_05 = np.asarray(g_ste05, dtype=np.float64)
                s_20 = np.asarray(g_ste20, dtype=np.float64)
                s_sf = np.asarray(g_soft, dtype=np.float64)

                # Condition numbers
                sv_ref = np.linalg.svd(J_ref, compute_uv=False)
                sv_ad = np.linalg.svd(J_ad, compute_uv=False)
                k_ref = float(sv_ref[0] / max(sv_ref[-1], 1e-12))
                k_ad = float(sv_ad[0] / max(sv_ad[-1], 1e-12))

                n_ref = float(np.linalg.norm(g_ref))
                n_s05 = float(np.linalg.norm(s_05))
                cos05 = _cos_sim(s_05, g_ref)
                c_star05 = float(np.dot(s_05, g_ref) / max(np.dot(s_05, s_05), 1e-24))
                rel_err05 = float(np.linalg.norm(s_05 - g_ref) / max(n_ref, 1e-12))
                dir_desc05 = float(np.dot(g_ref, -s_05 / max(n_s05, 1e-12)))
                sign_agr05 = float(np.mean(np.sign(s_05) == np.sign(g_ref)))

                l_ev = float(loss_eval_jit(th))
                loss_hist_eval.append((t, l_ev))
                rec = {
                    "step": t,
                    "eval_loss_hard": l_ev,
                    "norm_g_ref": n_ref,
                    "mc_se_g_ref": g_se,
                    "split_half_cos": split_cos,
                    "noise_ceiling_cos": sb_ceil,
                    "ste05_cos": cos05,
                    "ste05_cos_over_ceil": float(cos05 / max(sb_ceil, 1e-6)) if sb_ceil > 0 else 0.0,
                    "ste05_rel_err": rel_err05,
                    "ste05_mag_ratio": float(n_s05 / max(n_ref, 1e-12)),
                    "ste05_c_star": c_star05,
                    "ste05_sign_agree": sign_agr05,
                    "ste05_dir_deriv": dir_desc05,
                    "ste20_cos": _cos_sim(s_20, g_ref),
                    "ste20_rel_err": float(np.linalg.norm(s_20 - g_ref) / max(n_ref, 1e-12)),
                    "soft_cos": _cos_sim(s_sf, g_ref),
                    "soft_mag_ratio": float(np.linalg.norm(s_sf) / max(n_ref, 1e-12)),
                    "kappa_J_ref": k_ref,
                    "kappa_J_ad": k_ad,
                    "r0_mean_norm": float(np.linalg.norm(r0_mean)),
                }
                ckpt_records_by_t[t].append(rec)

                # Sigma smoothing-bias sweep at initial (t=0) and late (t=50) checkpoints
                if t in (0, 50):
                    g_by_s = {}
                    for sg in sigmas:
                        _, gs_all, _, _ = _crn_fd_jacobian(th, crn_noises, sg)
                        g_by_s[sg] = np.mean(np.asarray(gs_all, dtype=np.float64), axis=0)
                    for sg in sigmas:
                        sigma_sweep_agg[str(sg)].append(_cos_sim(g_by_s[sg], g_by_s[0.02]))

                # Equal-cost single-step improvement probe at stall point (t=59) on independent EVAL_SEEDS
                if t == 59:
                    # Try small line search along -S, -g_ref, and LM CRN-GN step on CRN, evaluate on EVAL_SEEDS
                    H_gn = J_ref.T @ J_ref
                    grad_gn = J_ref.T @ r0_mean
                    lam_lm = 0.05 * max(float(np.mean(np.diag(H_gn))), 1e-3)
                    d_gn = -np.linalg.solve(H_gn + lam_lm * np.eye(d), grad_gn)
                    d_gn_norm = np.linalg.norm(d_gn)
                    if d_gn_norm > 0.35:
                        d_gn = d_gn * (0.35 / d_gn_norm)
                    d_ref = -0.10 * (g_ref / max(n_ref, 1e-12))
                    d_ste = -0.10 * (s_05 / max(n_s05, 1e-12))
                    # 10 more steps of AdamW-on-S from stall
                    th_adam = th
                    st_adam = st
                    for _ in range(10):
                        _, ga = vg_ste05(th_adam, opt_noise)
                        ua, st_adam = opt.update(ga, st_adam, th_adam)
                        th_adam = optax.apply_updates(th_adam, ua)
                    eq_cost_probes.append({
                        "seed": seed,
                        "stall_eval_loss": l_ev,
                        "after_10_more_adamw_ste": float(loss_eval_jit(th_adam)),
                        "after_1_ste_step": float(loss_eval_jit(th + jnp.asarray(d_ste, dtype=jnp.float32))),
                        "after_1_gref_step": float(loss_eval_jit(th + jnp.asarray(d_ref, dtype=jnp.float32))),
                        "after_1_crn_lm_gn_step": float(loss_eval_jit(th + jnp.asarray(d_gn, dtype=jnp.float32))),
                        "gain_gn_vs_adam10": float(loss_eval_jit(th_adam) - loss_eval_jit(th + jnp.asarray(d_gn, dtype=jnp.float32))),
                        "gain_gref_vs_stall": float(l_ev - loss_eval_jit(th + jnp.asarray(d_ref, dtype=jnp.float32))),
                        "gain_gn_vs_stall": float(l_ev - loss_eval_jit(th + jnp.asarray(d_gn, dtype=jnp.float32))),
                    })

            u, st = opt.update(g_ste05, st, th)
            th = optax.apply_updates(th, u)

        per_seed_summaries.append({
            "seed": seed,
            "init_eval_loss": loss_init_eval,
            "final_eval_loss": loss_hist_eval[-1][1],
            "loss_reduction_ratio": float(loss_hist_eval[-1][1] / max(loss_init_eval, 1e-12)),
        })

    # Aggregate across seeds per checkpoint
    agg_ckpts = []
    for t in ckpt_steps:
        rows = ckpt_records_by_t[t]
        agg_ckpts.append({
            "step": t,
            "eval_loss_hard": _stats_list([r["eval_loss_hard"] for r in rows]),
            "split_half_cos": _stats_list([r["split_half_cos"] for r in rows]),
            "ste05_cos": _stats_list([r["ste05_cos"] for r in rows]),
            "ste05_rel_err": _stats_list([r["ste05_rel_err"] for r in rows]),
            "ste05_mag_ratio": _stats_list([r["ste05_mag_ratio"] for r in rows]),
            "ste05_sign_agree": _stats_list([r["ste05_sign_agree"] for r in rows]),
            "ste20_cos": _stats_list([r["ste20_cos"] for r in rows]),
            "soft_cos": _stats_list([r["soft_cos"] for r in rows]),
            "soft_mag_ratio": _stats_list([r["soft_mag_ratio"] for r in rows]),
            "kappa_J_ref": _stats_list([r["kappa_J_ref"] for r in rows]),
            "kappa_J_ad": _stats_list([r["kappa_J_ad"] for r in rows]),
            "norm_g_ref": _stats_list([r["norm_g_ref"] for r in rows]),
        })

    # Overall summary across all checkpoints
    all_rows = [r for t in ckpt_steps for r in ckpt_records_by_t[t]]
    late_rows = [r for t in (40, 50, 59) for r in ckpt_records_by_t[t]]
    summary = {
        "mean_ste05_cos_all": float(np.mean([r["ste05_cos"] for r in all_rows])),
        "mean_ste05_cos_late": float(np.mean([r["ste05_cos"] for r in late_rows])),
        "mean_ste05_rel_err_all": float(np.mean([r["ste05_rel_err"] for r in all_rows])),
        "mean_ste05_mag_ratio_all": float(np.mean([r["ste05_mag_ratio"] for r in all_rows])),
        "mean_ste20_cos_all": float(np.mean([r["ste20_cos"] for r in all_rows])),
        "mean_soft_cos_all": float(np.mean([r["soft_cos"] for r in all_rows])),
        "mean_split_half_cos_all": float(np.mean([r["split_half_cos"] for r in all_rows])),
        "median_kappa_J_ref": float(np.median([r["kappa_J_ref"] for r in all_rows])),
        "median_kappa_J_ad": float(np.median([r["kappa_J_ad"] for r in all_rows])),
        "mean_gain_gn_vs_stall": _stats_list([p["gain_gn_vs_stall"] for p in eq_cost_probes]),
        "mean_gain_gn_vs_adam10": _stats_list([p["gain_gn_vs_adam10"] for p in eq_cost_probes]),
        "mean_gain_gref_vs_stall": _stats_list([p["gain_gref_vs_stall"] for p in eq_cost_probes]),
        "sigma_sweep_cos_vs_002": {k: float(np.mean(v)) for k, v in sigma_sweep_agg.items()},
    }

    report = {
        "schema_version": "agsdr_f0_adex_gradient_audit_v1",
        "dev_seeds": DEV_SEEDS,
        "eval_seeds": EVAL_SEEDS,
        "truth_seed": TRUTH_SEED,
        "held_seeds_untouched": True,
        "network_spec": {
            "N_E": N_E, "N_I": N_I, "dt_ms": DT_MS,
            "T_total_ms": T_TOTAL_MS, "T_burn_ms": T_BURN_MS, "bin_ms": BIN_MS,
        },
        "bit_identity_check": id_check,
        "target_observables": dict(zip(OBS_NAMES, [float(x) for x in obs_target])),
        "timing": timing,
        "per_seed_trajectories": per_seed_summaries,
        "checkpoints_aggregated": agg_ckpts,
        "stall_equal_cost_probes": eq_cost_probes,
        "summary": summary,
        "elapsed_s": float(time.perf_counter() - t_start),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "summary": summary,
        "timing": timing,
        "per_seed": per_seed_summaries,
        "elapsed_s": report["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
