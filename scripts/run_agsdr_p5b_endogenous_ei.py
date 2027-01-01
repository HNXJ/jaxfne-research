"""AGSDR-P5b: Endogenous Recurrent E-I Oscillatory Circuits in JaxFNE 0.5.17 + T26-T27.

Runs under pinned JaxFNE 0.5.17 + Optax 0.2.9 (/home/hamm/.venvs/jaxfne/bin/python):
- Simulates a genuine recurrent E-I AdEx spiking network (N_E=80, N_I=20 PV) via
  `jaxfne.emitters_adex.simulate_adex` in contrasting synchronous PING and
  rate-matched asynchronous irregular (AI) regimes.
- Extracts strictly causal endogenous phase `theta_endog(t) = atan2(x_I(t), x_E(t))`
  from causal EMA-filtered E and I population firing rates (zero future leakage).
- Block 1 (T26a): Sweeps E-I PING coupling `g_ei_scale` across 8 seeds to verify
  endogenous coherence (PLV r) attenuation of cycle-averaged directional coupling.
- Block 2 (C1-C7): Benchmarks 7 matched controllers (6 non-oracle + 1 exogenous
  r=1 oracle ceiling) on the 10% sparse LIF SNN and a pure-JAX Optax-backed MLP
  using `oscillatory_agsdr_optax_transform`, with sensory excitability gated by
  the endogenous JaxFNE E-I network's `x_E(t)` trace.
- Block 3 (T27b): Sweeps closed-loop plasticity-to-phase feedback gain `kappa_W`
  to test the Lean T27b phase-basin margin vs T27a phase-slip degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxfne
import matplotlib
import numpy as np
from jaxfne.emitters_adex import make_adex_params, simulate_adex
from scipy.signal import welch

try:
    import optax
except ImportError:  # pragma: no cover
    optax = None  # type: ignore[assignment]

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if optax is not None:
    from jomission.agsdr_optax import oscillatory_agsdr_optax_transform
else:  # pragma: no cover
    oscillatory_agsdr_optax_transform = None  # type: ignore[assignment]
from jomission.agsdr_theory import AdaptiveOscillatoryController, NestedOptimizer, oscillatory_alpha
from scripts import run_agsdr_p5_snn_benchmarks as p5

SEEDS = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]
T_CRIT_DF7 = 2.3646242510102993

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5b_endogenous_ei_v1.json"
OUT_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5b_endogenous_ei.png"


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), sem


def _paired_ci(a: list[float], b: list[float], t_crit: float = T_CRIT_DF7) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean = float(np.mean(diff))
    sem = float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
    return {
        "mean_diff": mean,
        "sem_diff": sem,
        "ci95_low": mean - t_crit * sem,
        "ci95_high": mean + t_crit * sem,
    }


def extract_causal_ei_phase(
    r_e_bins: np.ndarray,
    r_i_bins: np.ndarray,
    *,
    dt_bin_ms: float = 5.0,
    tau_fast_ms: float = 5.0,
    tau_slow_ms: float = 120.0,
) -> dict[str, np.ndarray]:
    """Strictly causal endogenous phase extraction from binned E and I rates.

    At every step `t`, `theta[t]` depends ONLY on `r_e_bins[:t+1]` and `r_i_bins[:t+1]`.
    Perturbing any bin `s > t0` produces exactly `0.0` change at all `t <= t0`.
    """
    re = np.asarray(r_e_bins, dtype=np.float64)
    ri = np.asarray(r_i_bins, dtype=np.float64)
    n = re.shape[0]
    a_f = 1.0 - math.exp(-dt_bin_ms / tau_fast_ms)
    a_s = 1.0 - math.exp(-dt_bin_ms / tau_slow_ms)

    ef = es = float(re[0]) if n > 0 else 0.0
    if_ = is_ = float(ri[0]) if n > 0 else 0.0
    ve = 1e-4
    vi = 1e-4

    x_e = np.zeros(n, dtype=np.float64)
    x_i = np.zeros(n, dtype=np.float64)
    theta = np.zeros(n, dtype=np.float64)
    for t in range(n):
        ef = (1.0 - a_f) * ef + a_f * float(re[t])
        es = (1.0 - a_s) * es + a_s * float(re[t])
        if_ = (1.0 - a_f) * if_ + a_f * float(ri[t])
        is_ = (1.0 - a_s) * is_ + a_s * float(ri[t])
        de = ef - es
        di = if_ - is_
        ve = (1.0 - a_s) * ve + a_s * (de * de)
        vi = (1.0 - a_s) * vi + a_s * (di * di)
        xe = de / math.sqrt(max(ve, 1e-8))
        xi = di / math.sqrt(max(vi, 1e-8))
        x_e[t] = xe
        x_i[t] = xi
        theta[t] = math.atan2(xi, xe)
    return {"x_e": x_e, "x_i": x_i, "theta": theta}


def compute_plv_from_phase(theta: np.ndarray, dt_bin_s: float = 0.005) -> tuple[float, float]:
    """Compute endogenous phase-locking coherence (PLV r in [0, 1]) against dominant frequency."""
    th = np.asarray(theta, dtype=np.float64)
    n = len(th)
    if n < 8:
        return 0.0, 0.0
    z = np.exp(1j * th)
    freqs = np.fft.fftfreq(n, d=dt_bin_s)
    spec = np.abs(np.fft.fft(z)) / n
    # Restrict search to physiological oscillation band 5-80 Hz (positive or negative rotation)
    mask = (np.abs(freqs) >= 5.0) & (np.abs(freqs) <= 80.0)
    if not np.any(mask):
        return 0.0, 0.0
    idx = int(np.argmax(spec[mask]))
    dom_freq = float(freqs[mask][idx])
    t_s = np.arange(n, dtype=np.float64) * dt_bin_s
    rel = th - (2.0 * np.pi * dom_freq * t_s)
    plv = float(np.abs(np.mean(np.exp(1j * rel))))
    return float(np.clip(plv, 0.0, 1.0)), abs(dom_freq)


def simulate_endogenous_ei_oscillator(
    *,
    seed: int,
    g_ei_scale: float = 1.0,
    n_e: int = 80,
    n_i: int = 20,
    dt_ms: float = 0.2,
    t_total_ms: float = 2500.0,
    t_burn_ms: float = 500.0,
    bin_ms: float = 5.0,
    i_ext_e_pA: float = 510.0,
    i_ext_i_pA: float = 90.0,
    noise_std_pA: float = 30.0,
) -> dict[str, Any]:
    """Simulate a genuine recurrent E-I AdEx network via jaxfne==0.5.17 `simulate_adex`.

    - `g_ei_scale = 1.0`: synchronous endogenous PING oscillation (~25-45 Hz).
    - `g_ei_scale = 0.0`: rate-matched asynchronous irregular (AI) negative control.
    """
    n_tot = n_e + n_i
    n_steps = int(round(t_total_ms / dt_ms))
    burn_steps = int(round(t_burn_ms / dt_ms))
    bin_steps = int(round(bin_ms / dt_ms))

    rng = np.random.default_rng(int(seed))
    cell_types = ["E"] * n_e + ["PV"] * n_i
    params = make_adex_params(cell_types)

    # Sparse recurrent E-I PING connectivity: E->E (weak), E->I (strong), I->E (strong), I->I (mod)
    pre_list: list[int] = []
    post_list: list[int] = []
    w_list: list[float] = []
    rec_list: list[int] = []
    del_list: list[int] = []

    scale = float(g_ei_scale)
    if scale > 0.0:
        # E -> I (AMPA, receptor 0)
        for i in range(n_e):
            targets = rng.choice(np.arange(n_e, n_tot), size=max(1, int(0.60 * n_i)), replace=False)
            for j in targets:
                pre_list.append(i)
                post_list.append(int(j))
                w_list.append(2.8 * scale)
                rec_list.append(0)
                del_list.append(6)  # 1.2 ms
        # I -> E (GABA, receptor 1)
        for i in range(n_e, n_tot):
            targets = rng.choice(np.arange(0, n_e), size=max(1, int(0.60 * n_e)), replace=False)
            for j in targets:
                pre_list.append(i)
                post_list.append(int(j))
                w_list.append(3.8 * scale)
                rec_list.append(1)
                del_list.append(8)  # 1.6 ms
        # I -> I (GABA, receptor 1)
        for i in range(n_e, n_tot):
            pool = [j for j in range(n_e, n_tot) if j != i]
            targets = rng.choice(pool, size=max(1, int(0.30 * len(pool))), replace=False)
            for j in targets:
                pre_list.append(i)
                post_list.append(int(j))
                w_list.append(1.2 * scale)
                rec_list.append(1)
                del_list.append(6)  # 1.2 ms
        # Weak E -> E (AMPA, receptor 0)
        for i in range(n_e):
            pool = [j for j in range(n_e) if j != i]
            targets = rng.choice(pool, size=max(1, int(0.10 * len(pool))), replace=False)
            for j in targets:
                pre_list.append(i)
                post_list.append(int(j))
                w_list.append(0.35 * scale)
                rec_list.append(0)
                del_list.append(6)
    else:
        # Dummy zero-weight edge to satisfy edge-list kernel cleanly
        pre_list = [0]
        post_list = [1]
        w_list = [0.0]
        rec_list = [0]
        del_list = [1]

    # Compensate mean inhibitory current when g_ei_scale < 1 so AI mean E rate matches PING
    ai_frac = max(0.0, 1.0 - scale)
    i_e_mean = i_ext_e_pA - 165.0 * ai_frac
    i_i_mean = i_ext_i_pA + 150.0 * ai_frac
    noise_e = noise_std_pA + 320.0 * ai_frac
    noise_i = noise_std_pA + 280.0 * ai_frac

    i_ext = np.zeros((n_steps, n_tot), dtype=np.float32)
    i_ext[:, :n_e] = (i_e_mean + rng.normal(0.0, noise_e, size=(n_steps, n_e))).astype(np.float32)
    i_ext[:, n_e:] = (i_i_mean + rng.normal(0.0, noise_i, size=(n_steps, n_i))).astype(np.float32)

    out = simulate_adex(
        params=params,
        I_ext_pA=jnp.asarray(i_ext),
        dt_ms=dt_ms,
        n_steps=n_steps,
        decay="exp",
        edge_pre=np.asarray(pre_list, dtype=np.int32),
        edge_post=np.asarray(post_list, dtype=np.int32),
        edge_weight_nS=np.asarray(w_list, dtype=np.float32),
        edge_receptor=np.asarray(rec_list, dtype=np.int32),
        edge_delay_steps=np.asarray(del_list, dtype=np.int32),
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 8.0),
        record_v=False,
    )
    spikes = np.asarray(out["spikes"], dtype=np.float64)[burn_steps:]  # (T_use, N)
    t_use_s = spikes.shape[0] * (dt_ms * 1e-3)
    rate_e_hz = float(np.sum(spikes[:, :n_e]) / (n_e * t_use_s))
    rate_i_hz = float(np.sum(spikes[:, n_e:]) / (n_i * t_use_s))

    n_bins = spikes.shape[0] // bin_steps
    sp_b = spikes[: n_bins * bin_steps].reshape(n_bins, bin_steps, n_tot)
    bin_s = bin_ms * 1e-3
    r_e_bins = np.sum(sp_b[:, :, :n_e], axis=(1, 2)) / (n_e * bin_s)
    r_i_bins = np.sum(sp_b[:, :, n_e:], axis=(1, 2)) / (n_i * bin_s)

    phase_d = extract_causal_ei_phase(r_e_bins, r_i_bins, dt_bin_ms=bin_ms)
    plv_r, dom_freq_hz = compute_plv_from_phase(phase_d["theta"], dt_bin_s=bin_s)

    # Welch PSD peak-to-median ratio on E population rate (5-80 Hz)
    f_w, pxx = welch(r_e_bins - np.mean(r_e_bins), fs=1.0 / bin_s, nperseg=min(128, n_bins))
    band = (f_w >= 5.0) & (f_w <= 80.0)
    psd_band = pxx[band]
    peak_to_median_psd = float(np.max(psd_band) / max(float(np.median(psd_band)), 1e-12))
    psd_peak_freq_hz = float(f_w[band][int(np.argmax(psd_band))])

    return {
        "g_ei_scale": scale,
        "seed": int(seed),
        "rate_e_hz": rate_e_hz,
        "rate_i_hz": rate_i_hz,
        "plv_r": plv_r,
        "dom_freq_hz": dom_freq_hz,
        "psd_peak_freq_hz": psd_peak_freq_hz,
        "peak_to_median_psd": peak_to_median_psd,
        "r_e_bins": r_e_bins,
        "r_i_bins": r_i_bins,
        "x_e": phase_d["x_e"],
        "x_i": phase_d["x_i"],
        "theta": phase_d["theta"],
        "f_welch": f_w[band],
        "psd_welch": psd_band,
    }


def _block1_t26a_coherence_sweep(seeds: list[int]) -> dict[str, Any]:
    """Verify Lean T26a: endogenous PLV r linearly scales cycle-averaged directional coupling."""
    scales = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    rbar, alpha0, amp, d0, d1 = 0.20, 0.65, 0.25, 0.40, 0.80
    rows = []
    for sc in scales:
        plvs, freqs, rates_e, rates_i, g_emp_list, g_th_list = [], [], [], [], [], []
        for s in seeds:
            sim = simulate_endogenous_ei_oscillator(seed=s, g_ei_scale=sc)
            th = sim["theta"]
            plv_r = sim["plv_r"]
            dom_f = sim["dom_freq_hz"]
            t_s = np.arange(len(th), dtype=np.float64) * 0.005
            # Target stream locked to dominant oscillation frequency with mean phase psi
            ref_phase = 2.0 * np.pi * dom_f * t_s
            # Align mean phase offset phi_bar so cos(phi_bar - psi) = 1.0
            phi_bar = float(np.angle(np.mean(np.exp(1j * (th - ref_phase)))))
            psi = phi_bar
            d_t = d0 + d1 * np.cos(ref_phase + psi)
            alpha_t = np.clip(alpha0 + amp * np.cos(th), 0.0, 1.0)
            g_t = rbar + alpha_t * d_t
            g_emp = float(np.mean(g_t))
            g_th = float(rbar + alpha0 * d0 + 0.5 * amp * d1 * plv_r * math.cos(phi_bar - psi))
            plvs.append(plv_r)
            freqs.append(dom_f)
            rates_e.append(sim["rate_e_hz"])
            rates_i.append(sim["rate_i_hz"])
            g_emp_list.append(g_emp)
            g_th_list.append(g_th)
        plv_m, plv_s = _mean_sem(plvs)
        ge_m, ge_s = _mean_sem(g_emp_list)
        gt_m, gt_s = _mean_sem(g_th_list)
        rows.append({
            "g_ei_scale": sc,
            "plv_r_mean": plv_m,
            "plv_r_sem": plv_s,
            "dom_freq_hz_mean": _mean_sem(freqs)[0],
            "rate_e_hz_mean": _mean_sem(rates_e)[0],
            "rate_i_hz_mean": _mean_sem(rates_i)[0],
            "g_empirical_mean": ge_m,
            "g_empirical_sem": ge_s,
            "g_t26a_theory_mean": gt_m,
            "g_t26a_theory_sem": gt_s,
            "abs_err_mean": abs(ge_m - gt_m),
        })
    emp_arr = np.array([r["g_empirical_mean"] for r in rows])
    th_arr = np.array([r["g_t26a_theory_mean"] for r in rows])
    corr = float(np.corrcoef(emp_arr, th_arr)[0, 1]) if np.std(emp_arr) > 1e-12 else 0.0
    return {
        "params": {"rbar": rbar, "alpha0": alpha0, "amp": amp, "d0": d0, "d1": d1},
        "sweep": rows,
        "pearson_r_empirical_vs_t26a": corr,
        "max_abs_err": float(np.max(np.abs(emp_arr - th_arr))),
    }


def _run_optax_endog_mlp_trial(
    arm: str,
    seed: int,
    ping_sim: dict[str, Any],
    ai_sim: dict[str, Any],
) -> dict[str, float]:
    """Pure-JAX Optax MLP benchmark exercising `oscillatory_agsdr_optax_transform` under jit."""
    rng = np.random.default_rng(int(seed) + 313)
    n_steps = 180
    d_in, d_hid, d_out = 16, 24, 4
    n_tr, n_te = 240, 160
    # Structured 4-class Gaussian mixture
    centers = rng.normal(0.0, 1.4, size=(d_out, d_in))
    y_tr = rng.integers(0, d_out, size=n_tr)
    y_te = rng.integers(0, d_out, size=n_te)
    x_tr = (centers[y_tr] + rng.normal(0.0, 0.9, size=(n_tr, d_in))).astype(np.float32)
    x_te = (centers[y_te] + rng.normal(0.0, 0.9, size=(n_te, d_in))).astype(np.float32)

    key = jax.random.PRNGKey(int(seed))
    k1, k2 = jax.random.split(key)
    params = {
        "w1": jax.random.normal(k1, (d_in, d_hid), dtype=jnp.float32) * 0.25,
        "b1": jnp.zeros((d_hid,), dtype=jnp.float32),
        "w2": jax.random.normal(k2, (d_hid, d_out), dtype=jnp.float32) * 0.25,
        "b2": jnp.zeros((d_out,), dtype=jnp.float32),
    }

    alpha_0, amp = 0.65, 0.25
    th_ping = ping_sim["theta"][:n_steps]
    th_ai = ai_sim["theta"][:n_steps]
    xe_ping = np.clip(ping_sim["x_e"][:n_steps], -2.0, 2.0) / 2.0
    shuf_idx = rng.permutation(n_steps)
    dom_f = ping_sim["dom_freq_hz"]
    t_s = np.arange(n_steps, dtype=np.float64) * 0.005
    th_exo = 2.0 * np.pi * dom_f * t_s

    tx = oscillatory_agsdr_optax_transform(
        optax.adamw(0.02, weight_decay=1e-4),
        alpha_0=alpha_0,
        max_amp=amp,
        ema_decay=0.85,
    )
    opt_state = tx.init(params)

    def _loss_fn(p: dict[str, jax.Array], xb: jax.Array, yb: jax.Array) -> jax.Array:
        h = jnp.tanh(xb @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        logp = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.mean(logp[jnp.arange(yb.shape[0]), yb])

    grad_fn = jax.jit(jax.grad(_loss_fn))

    @jax.jit
    def _opt_step(p, st, g_s, g_r, osc_phase, alpha_ov):
        if alpha_ov is None:
            upd, st_n = tx.update(g_s, st, p, aux_updates=g_r, osc_phase=osc_phase)
        else:
            upd, st_n = tx.update(g_s, st, p, aux_updates=g_r, alpha_override=alpha_ov)
        return optax.apply_updates(p, upd), st_n

    alphas = []
    for t in range(n_steps):
        bi = rng.choice(n_tr, size=24, replace=False)
        xb = jnp.asarray(x_tr[bi])
        yb = jnp.asarray(y_tr[bi])
        # Sensory signal reliability gated by endogenous E-I excitability wave x_E(t)
        mod = float(xe_ping[t])
        # When mod > 0 (excitable phase), supervised gradient is clean; when mod < 0, noisy
        noise_scale = float(max(0.05, 0.85 * (1.0 - mod)))
        g_s_clean = grad_fn(params, xb, yb)
        g_s = jax.tree_util.tree_map(
            lambda g: g + jnp.asarray(rng.normal(0.0, noise_scale, size=g.shape), dtype=jnp.float32),
            g_s_clean,
        )
        # Auxiliary unsupervised/regularizing gradient (slightly biased, low variance)
        g_r = jax.tree_util.tree_map(
            lambda g, w: 0.35 * g + 0.05 * w,
            g_s_clean,
            params,
        )
        if arm == "C1-Constant-Alpha0":
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(alpha_0, dtype=jnp.float32))
        elif arm == "C2-PhaseShuffled-PING":
            a_t = oscillatory_alpha(alpha_0, amp, float(th_ping[shuf_idx[t]]))
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(a_t, dtype=jnp.float32))
        elif arm == "C3-AsyncAI-Endog":
            a_t = oscillatory_alpha(alpha_0, amp, float(th_ai[t]))
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(a_t, dtype=jnp.float32))
        elif arm == "C4-PING-Endog-PhaseLocked":
            a_t = oscillatory_alpha(alpha_0, amp, float(th_ping[t]))
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(a_t, dtype=jnp.float32))
        elif arm == "C5-PING-AntiPhase-Falsifier":
            a_t = oscillatory_alpha(alpha_0, amp, float(th_ping[t] + math.pi))
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(a_t, dtype=jnp.float32))
        elif arm == "C6-Adaptive-Endog-AGSDR-Optax":
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, jnp.asarray(th_ping[t], dtype=jnp.float32), None)
        elif arm == "C7-Exogenous-Cosine-Oracle":
            a_t = oscillatory_alpha(alpha_0, amp, float(th_exo[t]))
            params, opt_state = _opt_step(params, opt_state, g_s, g_r, 0.0, jnp.asarray(a_t, dtype=jnp.float32))
        else:
            raise ValueError(arm)
        alphas.append(float(opt_state.last_alpha))

    h_te = jnp.tanh(jnp.asarray(x_te) @ params["w1"] + params["b1"])
    logits_te = h_te @ params["w2"] + params["b2"]
    acc_te = float(jnp.mean(jnp.argmax(logits_te, axis=-1) == jnp.asarray(y_te)))
    return {
        "final_acc": acc_te,
        "alpha_mean": float(np.mean(alphas)),
        "alpha_std": float(np.std(alphas)),
    }


def _run_snn_endog_trial(
    arm: str,
    seed: int,
    ping_sim: dict[str, Any],
    ai_sim: dict[str, Any],
) -> dict[str, float]:
    """10% sparse LIF SNN benchmark with sensory excitability gated by JaxFNE E-I `x_E(t)`."""
    ds = p5._make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 919)
    x_tr, y_clean = ds["x_train"], ds["y_train_clean"]
    n_tr = x_tr.shape[0]
    sparse_idx = rng.choice(n_tr, size=max(int(0.10 * n_tr), p5.BATCH_SIZE), replace=False)

    w1 = rng.normal(0.0, 0.25, size=(p5.D_IN, p5.D_HID))
    b1 = np.zeros(p5.D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, 0.22, size=(p5.D_HID, p5.D_OUT))
    b2 = np.zeros(p5.D_OUT, dtype=np.float64)
    bcm_thresh = np.full(p5.D_HID, 0.08, dtype=np.float64)
    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.02, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.02, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.02, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.02, weight_decay=0.0)

    alpha_0, amp = 0.65, 0.25
    th_ping = ping_sim["theta"][: p5.N_STEPS]
    th_ai = ai_sim["theta"][: p5.N_STEPS]
    xe_ping = np.clip(ping_sim["x_e"][: p5.N_STEPS], -2.0, 2.0) / 2.0
    shuf_idx = rng.permutation(p5.N_STEPS)
    dom_f = ping_sim["dom_freq_hz"]
    t_s = np.arange(p5.N_STEPS, dtype=np.float64) * 0.005
    th_exo = 2.0 * np.pi * dom_f * t_s
    osc_ctrl = AdaptiveOscillatoryController(alpha_0=alpha_0, max_amp=amp, ema_decay=0.88)

    alphas = []
    for t in range(p5.N_STEPS):
        mod = float(xe_ping[t])
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
        x_s_mod = x_tr[bi_s] * (1.0 + 0.30 * mod)
        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = p5._lif_forward_and_surrogate_grads(
            x_s_mod, y_clean[bi_s], w1, b1, w2, b2
        )
        rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)

        if arm == "C1-Constant-Alpha0":
            alpha_t = alpha_0
        elif arm == "C2-PhaseShuffled-PING":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(th_ping[shuf_idx[t]]))
        elif arm == "C3-AsyncAI-Endog":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(th_ai[t]))
        elif arm == "C4-PING-Endog-PhaseLocked":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(th_ping[t]))
        elif arm == "C5-PING-AntiPhase-Falsifier":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(th_ping[t] + math.pi))
        elif arm == "C6-Adaptive-Endog-AGSDR-Optax":
            alpha_t = osc_ctrl.step(
                np.concatenate([gw1_s.ravel(), gb1_s.ravel()]),
                np.concatenate([rw1.ravel(), rb1.ravel()]),
                float(th_ping[t]),
            )
        elif arm == "C7-Exogenous-Cosine-Oracle":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(th_exo[t]))
        else:
            raise ValueError(arm)

        alphas.append(alpha_t)
        w1 = opt_w1.step(w1, gw1_s, rw1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

    _, _, _, _, _, _, acc_test = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "final_acc": float(acc_test),
        "alpha_mean": float(np.mean(alphas)),
        "alpha_std": float(np.std(alphas)),
    }


def _block3_t27b_closed_loop_sweep(
    seeds: list[int],
    ping_sims: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Empirical test of Lean T27b closed-loop phase-stability margin vs T27a degradation."""
    kappas = [0.0, 0.2, 0.6, 1.5, 4.0]
    eta = 0.05
    alpha_0, amp = 0.65, 0.25
    phi0 = 0.20  # initial offset inside (-pi/2, pi/2); remaining margin = pi/2 - 0.20 = 1.3708 rad
    margin_avail = (math.pi / 2.0) - abs(phi0)
    rows = []
    for kw in kappas:
        rho_list, basin_frac_list, acc_list = [], [], []
        for s in seeds:
            rng = np.random.default_rng(int(s) + 505)
            th_base = ping_sims[s]["theta"][:180]
            xe_base = np.clip(ping_sims[s]["x_e"][:180], -2.0, 2.0) / 2.0
            # Track closed-loop phase drift induced by synaptic weight updates ||G_t||
            w = rng.normal(0.0, 0.3, size=8)
            w_star = np.ones(8, dtype=np.float64) * 0.6
            phi_err = phi0
            max_step_shift = 0.0
            in_basin = 0
            for t in range(180):
                mod = float(xe_base[t])
                g_s = (w - w_star) + rng.normal(0.0, max(0.05, 0.6 * (1.0 - mod)), size=8)
                g_r = 0.35 * (w - w_star) + 0.12
                alpha_t = oscillatory_alpha(alpha_0, amp, float(th_base[t]) + phi_err)
                g_t = alpha_t * g_s + (1.0 - alpha_t) * g_r
                g_norm = float(np.linalg.norm(g_t))
                w = w - eta * g_t
                # Closed-loop feedback: synaptic update shifts endogenous E-I phase by kappa_W * eta * ||G_t||
                step_shift = kw * eta * g_norm
                max_step_shift = max(max_step_shift, step_shift)
                # Damped phase relaxation + feedback kick (wrapped to [-pi, pi])
                phi_err = float(np.angle(np.exp(1j * (0.92 * phi_err + step_shift))))
                if abs(phi_err) < (math.pi / 2.0):
                    in_basin += 1
            rho_margin = max_step_shift / margin_avail
            final_mse = float(np.mean((w - w_star) ** 2))
            score = float(1.0 / (1.0 + final_mse))
            rho_list.append(rho_margin)
            basin_frac_list.append(in_basin / 180.0)
            acc_list.append(score)
        rows.append({
            "kappa_W": kw,
            "t27b_margin_ratio_mean": _mean_sem(rho_list)[0],
            "t27b_margin_ratio_sem": _mean_sem(rho_list)[1],
            "in_basin_frac_mean": _mean_sem(basin_frac_list)[0],
            "in_basin_frac_sem": _mean_sem(basin_frac_list)[1],
            "convergence_score_mean": _mean_sem(acc_list)[0],
            "convergence_score_sem": _mean_sem(acc_list)[1],
        })
    return {
        "eta": eta,
        "phi0_rad": phi0,
        "margin_avail_rad": margin_avail,
        "sweep": rows,
    }


def _plot_p5b(receipt: dict[str, Any], ping_ex: dict[str, Any], ai_ex: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: T26a Endogenous Coherence Sweep (PLV r vs cycle-averaged coupling)
    ax = axes[0]
    sw = receipt["block1_t26a_coherence_sweep"]["sweep"]
    plvs = [r["plv_r_mean"] for r in sw]
    g_emp = [r["g_empirical_mean"] for r in sw]
    g_emp_s = [r["g_empirical_sem"] for r in sw]
    g_th = [r["g_t26a_theory_mean"] for r in sw]
    ax.errorbar(plvs, g_emp, yerr=g_emp_s, fmt="o-", color="#1f77b4", lw=2.0, capsize=3, label="JaxFNE E-I Empirical")
    ax.plot(plvs, g_th, "--", color="#d62728", lw=1.8, label="Lean T26a Theory")
    ax.set_xlabel("Endogenous Causal PLV $r$")
    ax.set_ylabel("Cycle-Averaged Signal $\\overline{G}_{\\mathrm{endog}}$")
    ax.set_title(f"(A) T26a Coherence Law ($r = {receipt['block1_t26a_coherence_sweep']['pearson_r_empirical_vs_t26a']:.4f}$)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: C1-C7 Endogenous E-I Learning Benchmark (Optax MLP + LIF SNN)
    ax = axes[1]
    arms = [
        "C1-Constant-Alpha0",
        "C2-PhaseShuffled-PING",
        "C3-AsyncAI-Endog",
        "C4-PING-Endog-PhaseLocked",
        "C5-PING-AntiPhase-Falsifier",
        "C6-Adaptive-Endog-AGSDR-Optax",
        "C7-Exogenous-Cosine-Oracle",
    ]
    short = ["C1\nConst", "C2\nShuf", "C3\nAI", "C4\nPING", "C5\nAnti", "C6\nOptax", "C7\nExo*"]
    x = np.arange(len(arms))
    w = 0.36
    opt_m = [receipt["block2_optax_mlp"][a]["acc_mean"] for a in arms]
    opt_s = [receipt["block2_optax_mlp"][a]["acc_sem"] for a in arms]
    snn_m = [receipt["block2_lif_snn"][a]["acc_mean"] for a in arms]
    snn_s = [receipt["block2_lif_snn"][a]["acc_sem"] for a in arms]
    ax.bar(x - w / 2, opt_m, width=w, yerr=opt_s, capsize=2.5, color="#2ca02c", alpha=0.85, label="Optax MLP (JIT)")
    ax.bar(x + w / 2, snn_m, width=w, yerr=snn_s, capsize=2.5, color="#ff7f0e", alpha=0.85, label="LIF SNN (10% sparse)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Held-Out Test Accuracy")
    ax.set_title("(B) Endogenous E-I Arms C1–C7 ($n=8$)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: T27b Closed-Loop Feedback Margin vs Basin Retention & Score
    ax = axes[2]
    b3 = receipt["block3_t27b_closed_loop"]["sweep"]
    rhos = [r["t27b_margin_ratio_mean"] for r in b3]
    basin = [r["in_basin_frac_mean"] for r in b3]
    basin_s = [r["in_basin_frac_sem"] for r in b3]
    score = [r["convergence_score_mean"] for r in b3]
    score_s = [r["convergence_score_sem"] for r in b3]
    ax.errorbar(rhos, basin, yerr=basin_s, fmt="s-", color="#9467bd", lw=2.0, capsize=3, label="In-Basin Frac $|\\varphi-\\psi|<\\pi/2$")
    ax.errorbar(rhos, score, yerr=score_s, fmt="o-", color="#17becf", lw=2.0, capsize=3, label="Convergence Score")
    ax.axvline(1.0, color="#d62728", ls=":", lw=1.6, label="T27b Margin Boundary ($\\rho=1$)")
    ax.set_xlabel("T27b Feedback Margin Ratio $\\rho_{\\mathrm{margin}}$")
    ax.set_ylabel("Fraction / Score")
    ax.set_title("(C) T27b Closed-Loop Feedback Stability")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)


def _configure_xla_cache(
    *, no_xla_cache: bool, xla_cache_dir: Path | str | None
) -> dict[str, Any]:
    """Configure opt-in XLA cache and return a path-free summary dict."""
    from jomission.harness.compile_cache import disable_xla_cache, enable_xla_cache

    cache_info = (
        disable_xla_cache(reason="cli_no_xla_cache")
        if no_xla_cache
        else enable_xla_cache(xla_cache_dir)
    )
    summary: dict[str, Any] = {
        "enabled": bool(cache_info.get("enabled", False)),
        "already_enabled": bool(cache_info.get("already_enabled", False)),
        "status": str(cache_info.get("status", "unknown")),
        "runtime_enabled": bool(cache_info.get("runtime_enabled", False)),
        "has_cache_dir": bool(cache_info.get("cache_dir")),
    }
    if "reason" in cache_info:
        summary["reason"] = str(cache_info["reason"])
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run AGSDR-P5b endogenous E-I oscillatory experiment.")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed PING vs AI regime smoke check only.")
    parser.add_argument(
        "--no-xla-cache",
        action="store_true",
        help="Disable JAX persistent XLA compilation cache for this run.",
    )
    parser.add_argument(
        "--xla-cache-dir",
        type=Path,
        default=None,
        help="Optional override directory for JAX persistent XLA compilation cache.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write structured smoke/cache benchmark JSON.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cache_summary = _configure_xla_cache(
        no_xla_cache=bool(args.no_xla_cache),
        xla_cache_dir=args.xla_cache_dir,
    )
    optax_ver = optax.__version__ if optax is not None else None
    if args.smoke:
        t_batch = time.perf_counter()
        t_ping = time.perf_counter()
        ping = simulate_endogenous_ei_oscillator(seed=7001, g_ei_scale=1.0)
        first_sim_elapsed_s = round(time.perf_counter() - t_ping, 4)
        t_ai = time.perf_counter()
        ai = simulate_endogenous_ei_oscillator(seed=7001, g_ei_scale=0.0)
        second_sim_elapsed_s = round(time.perf_counter() - t_ai, 4)
        t_rep = time.perf_counter()
        ping_rep = simulate_endogenous_ei_oscillator(seed=7001, g_ei_scale=1.0)
        repeat_elapsed_s = round(time.perf_counter() - t_rep, 4)
        batch_elapsed_s = round(time.perf_counter() - t_batch, 4)

        scalar_keys = ("rate_e_hz", "rate_i_hz", "plv_r", "dom_freq_hz", "psd_peak_freq_hz", "peak_to_median_psd")
        array_keys = ("r_e_bins", "r_i_bins", "x_e", "x_i", "theta")
        repeat_diffs: dict[str, float] = {
            k: float(abs(ping[k] - ping_rep[k])) for k in scalar_keys
        }
        for k in array_keys:
            repeat_diffs[k] = float(np.max(np.abs(np.asarray(ping[k]) - np.asarray(ping_rep[k]))))
        repeat_identical = all(v == 0.0 for v in repeat_diffs.values())

        payload = {
            "schema": "agsdr_p5b_smoke_v1",
            "seed": 7001,
            "jaxfne_version": str(jaxfne.__version__),
            "jax_version": str(jax.__version__),
            "jax_backend": str(jax.default_backend()),
            "optax_version": optax_ver,
            "xla_cache": cache_summary,
            "ping": {k: float(ping[k]) for k in scalar_keys},
            "ai": {k: float(ai[k]) for k in scalar_keys},
            "repeat_ping_identical": repeat_identical,
            "repeat_ping_max_abs_diff": repeat_diffs,
            "first_sim_elapsed_s": first_sim_elapsed_s,
            "second_sim_elapsed_s": second_sim_elapsed_s,
            "repeat_elapsed_s": repeat_elapsed_s,
            "batch_elapsed_s": batch_elapsed_s,
            "total_wall_s": round(time.perf_counter() - t0, 4),
            "peak_rss_mib": round(
                float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2
            ),
        }
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        print(text, end="")
        return

    if optax is None:
        raise RuntimeError("optax is required for full P5b run; pass --smoke without optax.")

    # Simulate endogenous JaxFNE PING and rate-matched AI networks across all 8 seeds
    ping_sims = {s: simulate_endogenous_ei_oscillator(seed=s, g_ei_scale=1.0) for s in SEEDS}
    ai_sims = {s: simulate_endogenous_ei_oscillator(seed=s, g_ei_scale=0.0) for s in SEEDS}

    regime_summary = {
        "REGIME_PING": {
            "rate_e_hz_mean": _mean_sem([ping_sims[s]["rate_e_hz"] for s in SEEDS])[0],
            "rate_i_hz_mean": _mean_sem([ping_sims[s]["rate_i_hz"] for s in SEEDS])[0],
            "plv_r_mean": _mean_sem([ping_sims[s]["plv_r"] for s in SEEDS])[0],
            "plv_r_sem": _mean_sem([ping_sims[s]["plv_r"] for s in SEEDS])[1],
            "dom_freq_hz_mean": _mean_sem([ping_sims[s]["dom_freq_hz"] for s in SEEDS])[0],
            "peak_to_median_psd_mean": _mean_sem([ping_sims[s]["peak_to_median_psd"] for s in SEEDS])[0],
        },
        "REGIME_AI": {
            "rate_e_hz_mean": _mean_sem([ai_sims[s]["rate_e_hz"] for s in SEEDS])[0],
            "rate_i_hz_mean": _mean_sem([ai_sims[s]["rate_i_hz"] for s in SEEDS])[0],
            "plv_r_mean": _mean_sem([ai_sims[s]["plv_r"] for s in SEEDS])[0],
            "plv_r_sem": _mean_sem([ai_sims[s]["plv_r"] for s in SEEDS])[1],
            "dom_freq_hz_mean": _mean_sem([ai_sims[s]["dom_freq_hz"] for s in SEEDS])[0],
            "peak_to_median_psd_mean": _mean_sem([ai_sims[s]["peak_to_median_psd"] for s in SEEDS])[0],
        },
    }

    block1 = _block1_t26a_coherence_sweep(SEEDS)

    arms = [
        ("C1-Constant-Alpha0", False),
        ("C2-PhaseShuffled-PING", False),
        ("C3-AsyncAI-Endog", False),
        ("C4-PING-Endog-PhaseLocked", False),
        ("C5-PING-AntiPhase-Falsifier", False),
        ("C6-Adaptive-Endog-AGSDR-Optax", False),
        ("C7-Exogenous-Cosine-Oracle", True),
    ]

    def _summarize_block2(runner) -> dict[str, Any]:
        raw: dict[str, list[dict[str, float]]] = {
            arm: [runner(arm, s, ping_sims[s], ai_sims[s]) for s in SEEDS] for arm, _ in arms
        }
        c1_acc = [r["final_acc"] for r in raw["C1-Constant-Alpha0"]]
        c2_acc = [r["final_acc"] for r in raw["C2-PhaseShuffled-PING"]]
        out_d: dict[str, Any] = {}
        for arm, is_oracle in arms:
            accs = [r["final_acc"] for r in raw[arm]]
            am, as_ = _mean_sem(accs)
            out_d[arm] = {
                "is_oracle": is_oracle,
                "acc_mean": am,
                "acc_sem": as_,
                "alpha_mean": _mean_sem([r["alpha_mean"] for r in raw[arm]])[0],
                "alpha_std": _mean_sem([r["alpha_std"] for r in raw[arm]])[0],
                "contrast_vs_c1_constant": _paired_ci(accs, c1_acc),
                "contrast_vs_c2_shuffled": _paired_ci(accs, c2_acc),
            }
        return out_d

    block2_optax = _summarize_block2(_run_optax_endog_mlp_trial)
    block2_snn = _summarize_block2(_run_snn_endog_trial)
    block3 = _block3_t27b_closed_loop_sweep(SEEDS, ping_sims)

    receipt = {
        "schema_version": "agsdr.p5b_endogenous_ei.v1",
        "jaxfne_version": jaxfne.__version__,
        "optax_version": optax_ver,
        "xla_cache": cache_summary,
        "seeds": SEEDS,
        "network_spec": {
            "emitter": "jaxfne.emitters_adex.simulate_adex",
            "n_e": 80,
            "n_i_pv": 20,
            "dt_ms": 0.2,
            "tau_ampa_ms": 2.0,
            "tau_gaba_ms": 8.0,
            "delay_ms": 1.6,
            "t_total_ms": 2500.0,
            "t_burn_ms": 500.0,
            "bin_ms": 5.0,
            "causal_phase_extractor": "extract_causal_ei_phase (EMA fast=5ms, slow=120ms, atan2(x_I, x_E))",
        },
        "regime_summary": regime_summary,
        "block1_t26a_coherence_sweep": block1,
        "block2_optax_mlp": block2_optax,
        "block2_lif_snn": block2_snn,
        "block3_t27b_closed_loop": block3,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _plot_p5b(receipt, ping_sims[SEEDS[0]], ai_sims[SEEDS[0]])
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {receipt['runtime_s']}s")


if __name__ == "__main__":
    main()
