"""Fixation-GLO P4: Autonomous Spiking Functional Competence & Carrier Dynamics Dissection.

Strictly development seeds DEV_SEEDS_8 = [2018..2025] ONLY:
- guard_seed() blocks seed 2026.
- assert_omission_free() enforces zero stimulus omissions.
- k_v = 0.0 strictly on all neural motor arms (zero velocity oracle).
- zero_u_ab_oracle_in_pfc = True strictly on all 3-area PFC arms.
- s_est-free strictly causal readout for M5/M5a/M4 (no p4_dir leaky-integrator wrapper).

Two bounded experiments:
  Part A: Autonomous Spiking Active Fixation Competence Ladder (5 plant regimes, 8 dev seeds x 200 trials)
          comparing C0, C2 (simpler matched filtered-PD), C3 (rate ON/OFF), C4_Legacy,
          C4a_Sym, C4b_SynFilter (tau_syn=15ms), C4c_Pop20_SynFilter, and C4d_Online_Plastic_m2.
  Part B: Carrier Dynamics vs Common-Mode Modulation vs Generalizable Information Processing
          comparing M0_Reactive_Only, M1_Constant_Carrier_NoLearner, M2_Simple_1DOF_LeakyTracker,
          M3_PFC_WithinEpoch_Shuffled, M4_Static_3Area_PFC, M5_Plastic_3Area_PFC_A0, and
          M5a_Plastic_3Area_PFC_A1 across ep1 (80% AAAB), ep2 (80% AAAA), ep3 (50/50 neutral),
          block reversal, and 80 ms timing jitter.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from jomission.fixation_boat.glo_dt_invariant_qualification import phi_step_avg
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt, guard_seed
from jomission.fixation_boat.glo_p2_multiscale_rf import C_TARGET_LOCAL, _arch_basis_params
from jomission.fixation_boat.glo_uncertainty_and_rf_tradeoff import DEV_SEEDS_8
from jomission.paradigm.glo_protocols import assert_omission_free

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE4_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"

DT_S = 0.020
ACQ_RADIUS = 1.2
CALIBRATED_G_D = 2.0
F0_DECODER = 2.5
T2_GAIN_DIFF = 8.0
RECRUIT_OFFSETS = np.array([-0.18, -0.09, 0.0, 0.09, 0.18], dtype=np.float64)


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 1.96
    dz = mu / max(sd, 1e-12)
    abs_obs = abs(mu)
    n_ext = 0
    if n <= 12:
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
                n_ext += 1
        p_sf = float(n_ext / (2 ** n))
    else:
        p_sf = float(stats.ttest_1samp(arr, 0.0).pvalue)
    return {
        "n": n,
        "mean": mu,
        "sem": sem,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
        "cohens_dz": float(dz),
        "exact_sign_flip_p": p_sf,
        "n_positive": int(np.sum(arr > 0.0)),
        "per_seed": [float(x) for x in arr],
    }


def _mean_ci(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 1.96
    return {
        "n": n,
        "mean": mu,
        "sem": sem,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
        "per_seed": [float(x) for x in arr],
    }


def _symmetrize_w_t2(W_t2: np.ndarray) -> np.ndarray:
    W_sym = W_t2.copy()
    for c_pos, c_neg in ((0, 2), (4, 6), (8, 10)):
        m0 = 0.5 * (W_sym[0, c_pos] + W_sym[1, c_neg])
        m1 = 0.5 * (W_sym[1, c_pos] + W_sym[0, c_neg])
        W_sym[0, c_pos], W_sym[1, c_neg] = m0, m0
        W_sym[1, c_pos], W_sym[0, c_neg] = m1, m1
    for c_pos, c_neg in ((1, 3), (5, 7), (9, 11)):
        m2 = 0.5 * (W_sym[2, c_pos] + W_sym[3, c_neg])
        m3 = 0.5 * (W_sym[3, c_pos] + W_sym[2, c_neg])
        W_sym[2, c_pos], W_sym[3, c_neg] = m2, m2
        W_sym[3, c_pos], W_sym[2, c_neg] = m3, m3
    return W_sym


def _make_jit_motor_lif_stepper(n_per_pool: int, tau_syn_ms: float | None = None):
    """Pure-JAX 4-pool opponent LIF motor stepper (20 substeps of 1 ms = 20 ms interval).

    Matches the biophysical LIF parameters of build_dev100 (tau_m=20ms, V_rest=-70mV,
    V_th=-50mV, V_reset=-65mV, t_ref=2ms) with exact-exponential membrane integration,
    zero velocity oracle (k_v=0.0), and optional causal postsynaptic conductance filter.
    """
    n_tot = 4 * int(n_per_pool)
    dt_ms = 1.0
    dec_v = jnp.float32(math.exp(-dt_ms / 20.0))
    one_m_dec_v = jnp.float32(1.0 - math.exp(-dt_ms / 20.0))
    use_syn = tau_syn_ms is not None
    dec_syn = jnp.float32(math.exp(-dt_ms / float(tau_syn_ms))) if use_syn else jnp.float32(0.0)
    # Normalization so a neuron firing at rate r Hz yields mean filtered conductance ~ r / 1000
    syn_inc = jnp.float32(1000.0 / float(tau_syn_ms)) if use_syn else jnp.float32(0.0)

    @jax.jit
    def _step_20ms(
        v_in: jnp.ndarray,
        ref_in: jnp.ndarray,
        g_syn_in: jnp.ndarray,
        motor_amps: jnp.ndarray,
        offsets: jnp.ndarray,
        key: jax.Array,
    ):
        # motor_amps: (B, 4), offsets: (n_per_pool,)
        B = motor_amps.shape[0]
        # Drive per neuron: (B, 4, n_per_pool) -> (B, n_tot)
        # Scale matched so amp ~ 2.0 drives ~60 Hz
        drv = jnp.maximum(0.0, motor_amps[:, :, None] + offsets[None, None, :]).reshape((B, n_tot))
        # Current drive in mV equivalent (calibrated to dev100 f-I curve: threshold ~ 20 mV above -70)
        i_ext = jnp.float32(16.0) + jnp.float32(6.5) * drv
        sub_keys = jax.random.split(key, 20)

        def _substep(carry, k_sub):
            v, ref, g_syn, spk_sum = carry
            noise = jax.random.normal(k_sub, shape=(B, n_tot), dtype=jnp.float32) * jnp.float32(1.8)
            active = ref == 0
            v_next = jnp.where(
                active,
                jnp.float32(-70.0) + (v + jnp.float32(70.0)) * dec_v + (i_ext + noise) * one_m_dec_v,
                jnp.float32(-65.0),
            )
            spk = active & (v_next >= jnp.float32(-50.0))
            v_next = jnp.where(spk, jnp.float32(-65.0), v_next)
            ref_next = jnp.where(spk, jnp.int32(2), jnp.maximum(jnp.int32(0), ref - jnp.int32(1)))
            spk_f = spk.astype(jnp.float32)
            if use_syn:
                g_syn_next = g_syn * dec_syn + spk_f * syn_inc
            else:
                g_syn_next = g_syn
            return (v_next, ref_next, g_syn_next, spk_sum + spk_f), None

        (v_f, ref_f, g_syn_f, spk_sum), _ = jax.lax.scan(
            _substep, (v_in, ref_in, g_syn_in, jnp.zeros((B, n_tot), dtype=jnp.float32)), sub_keys
        )
        if use_syn:
            # Mean postsynaptic conductance rate (Hz equivalent) per pool: (B, 4)
            pool_rates = jnp.mean(g_syn_f.reshape((B, 4, n_per_pool)), axis=2)
        else:
            # Raw 20 ms binned spike count rate (Hz) per pool: (B, 4)
            pool_rates = jnp.sum(spk_sum.reshape((B, 4, n_per_pool)), axis=2) / jnp.float32(n_per_pool * DT_S)
        return v_f, ref_f, g_syn_f, pool_rates

    return _step_20ms


def run_part_a_competence_ladder(
    seeds: list[int],
    *,
    n_trials: int = 200,
) -> dict[str, Any]:
    """Part A: Autonomous Spiking Active Fixation Competence Ladder (k_v=0.0 strictly)."""
    for s in seeds:
        guard_seed(s)

    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    W_sym = _symmetrize_w_t2(W_t2)

    stepper_5_raw = _make_jit_motor_lif_stepper(5, tau_syn_ms=None)
    stepper_5_syn = _make_jit_motor_lif_stepper(5, tau_syn_ms=15.0)
    stepper_20_syn = _make_jit_motor_lif_stepper(20, tau_syn_ms=15.0)

    # Calibrate deterministic rate LUT for C3 from stepper_20_syn
    amp_grid = np.linspace(-1.5, 4.0, 23, dtype=np.float32)
    v_lut = jnp.full((23, 80), -70.0, dtype=jnp.float32)
    r_lut = jnp.zeros((23, 80), dtype=jnp.int32)
    g_lut = jnp.zeros((23, 80), dtype=jnp.float32)
    amps_lut = jnp.stack([jnp.asarray(amp_grid), jnp.zeros(23), jnp.zeros(23), jnp.zeros(23)], axis=1)
    offs_20 = jnp.zeros((20,), dtype=jnp.float32)
    k_lut = jax.random.PRNGKey(1234)
    obs_rs = []
    for i in range(15):
        v_lut, r_lut, g_lut, pr = stepper_20_syn(v_lut, r_lut, g_lut, amps_lut, offs_20, jax.random.fold_in(k_lut, i))
        if i >= 4:
            obs_rs.append(np.asarray(pr[:, 0], dtype=np.float64))
    lut_rates = np.mean(obs_rs, axis=0)

    def _det_rates(motor_amps: np.ndarray) -> np.ndarray:
        return np.interp(motor_amps, np.asarray(amp_grid, dtype=np.float64), lut_rates)

    af, as1 = DT_S / 0.020, DT_S / 0.100
    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
    ]
    controllers = [
        "C0_Position_only_P",
        "C2_Causal_Filtered_PD",
        "C3_Rate_Based_Opponent_ON_OFF",
        "C4_Legacy_Spiking",
        "C4a_Sym_Spiking",
        "C4b_SynFilter_Spiking",
        "C4c_Pop20_SynFilter_Spiking",
    ]

    def _enc_batch(pa: np.ndarray) -> np.ndarray:
        x, y = pa[:, 0], pa[:, 1]
        arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
        return arr / (arr + 1.0)

    def _eval_ctrl_seed(cname: str, seed_val: int, beta: float, mass: float, delay_steps: int) -> dict[str, float]:
        rng_e = np.random.default_rng(seed_val + 18800 + int(round(beta * 100 + mass * 10 + delay_steps)))
        thetas = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        dists = rng_e.normal(0.0, 0.45, size=(n_trials, tot_steps, 2))
        p = np.stack([2.5 * np.cos(thetas), 2.5 * np.sin(thetas)], axis=1)
        v = np.zeros((n_trials, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        ff = _enc_batch(p)
        fs1 = ff.copy()
        acq_ok = np.zeros(n_trials, dtype=bool)
        hold_ok = np.ones(n_trials, dtype=bool)
        u2_sum = np.zeros(n_trials, dtype=np.float64)

        W_use = W_t2 if cname in ("C0_Position_only_P", "C4_Legacy_Spiking") else W_sym
        n_pool = 20 if cname == "C4c_Pop20_SynFilter_Spiking" else 5
        stepper = (
            stepper_20_syn if cname == "C4c_Pop20_SynFilter_Spiking"
            else (stepper_5_syn if cname == "C4b_SynFilter_Spiking" else stepper_5_raw)
        )
        offs = jnp.asarray(RECRUIT_OFFSETS, dtype=jnp.float32) if cname == "C4_Legacy_Spiking" else jnp.zeros((n_pool,), dtype=jnp.float32)
        v_lif = jnp.full((n_trials, 4 * n_pool), -70.0, dtype=jnp.float32)
        ref_lif = jnp.zeros((n_trials, 4 * n_pool), dtype=jnp.int32)
        g_lif = jnp.zeros((n_trials, 4 * n_pool), dtype=jnp.float32)
        key_s = jax.random.PRNGKey(seed_val + 5000)

        for st in range(tot_steps):
            p_obs = p_buf[0]
            up_now = _enc_batch(p_obs)
            ff = (1.0 - af) * ff + af * up_now
            fs1 = (1.0 - as1) * fs1 + as1 * up_now
            if cname == "C2_Causal_Filtered_PD":
                pos_err_est = np.stack([ff[:, 0] - ff[:, 2], ff[:, 1] - ff[:, 3]], axis=1) * 3.0
                diff_vec = T2_GAIN_DIFF * (ff - fs1)
                vel_est = np.stack([diff_vec[:, 0] - diff_vec[:, 2], diff_vec[:, 1] - diff_vec[:, 3]], axis=1) * 3.0
                act = np.clip(-3.2 * pos_err_est - 1.6 * vel_est, -6.0, 6.0)
            elif cname == "C3_Rate_Based_Opponent_ON_OFF":
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                rts = _det_rates(CALIBRATED_G_D * (psi @ W_use.T))
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
            else:
                if cname == "C0_Position_only_P":
                    motor_amps = CALIBRATED_G_D * 1.5 * (ff @ W_t2[:, :4].T)
                else:
                    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                    psi = np.concatenate([ff, on1, off1], axis=1)
                    motor_amps = CALIBRATED_G_D * (psi @ W_use.T)
                v_lif, ref_lif, g_lif, rts_j = stepper(
                    v_lif, ref_lif, g_lif, jnp.asarray(motor_amps, dtype=jnp.float32), offs, jax.random.fold_in(key_s, st)
                )
                rts = np.asarray(rts_j, dtype=np.float64)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)

            u2_sum += np.sum(act * act, axis=1) * DT_S
            a_p = (act + dists[:, st, :] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
            v = v + DT_S * a_p
            p_buf.append(p.copy())
            p_buf.pop(0)
            rn = np.hypot(p[:, 0], p[:, 1])
            if st <= 150:
                acq_ok |= (rn <= ACQ_RADIUS)
            if st >= 150:
                hold_ok &= (rn <= ACQ_RADIUS)

        valid = acq_ok & hold_ok
        return {
            "valid_rate": float(np.mean(valid)),
            "acq_rate": float(np.mean(acq_ok)),
            "hold_rate": float(np.mean(hold_ok)),
            "rms_effort": float(np.mean(np.sqrt(u2_sum / (tot_steps * DT_S)))),
        }

    ladder: dict[str, Any] = {}
    for rname, beta, mass, d_st in regimes:
        ladder[rname] = {}
        for cname in controllers:
            per_s = [_eval_ctrl_seed(cname, s, beta, mass, d_st) for s in seeds]
            ladder[rname][cname] = {
                "valid_rate": _mean_ci([x["valid_rate"] for x in per_s]),
                "rms_effort": _mean_ci([x["rms_effort"] for x in per_s]),
            }

    # Paired contrasts across regimes: C4c_Pop20_SynFilter vs C4_Legacy, and C4c vs C2
    contrasts: dict[str, Any] = {}
    for rname, _, _, _ in regimes:
        c4c = ladder[rname]["C4c_Pop20_SynFilter_Spiking"]["valid_rate"]["per_seed"]
        c4b = ladder[rname]["C4b_SynFilter_Spiking"]["valid_rate"]["per_seed"]
        c4a = ladder[rname]["C4a_Sym_Spiking"]["valid_rate"]["per_seed"]
        c4l = ladder[rname]["C4_Legacy_Spiking"]["valid_rate"]["per_seed"]
        c2 = ladder[rname]["C2_Causal_Filtered_PD"]["valid_rate"]["per_seed"]
        contrasts[rname] = {
            "C4a_minus_C4_Legacy": _seed_inference([a - b for a, b in zip(c4a, c4l)]),
            "C4b_minus_C4_Legacy": _seed_inference([a - b for a, b in zip(c4b, c4l)]),
            "C4c_minus_C4_Legacy": _seed_inference([a - b for a, b in zip(c4c, c4l)]),
            "C4c_minus_C2": _seed_inference([a - b for a, b in zip(c4c, c2)]),
        }

    return {"k_v_neural_arms": 0.0, "n_trials_per_seed": n_trials, "ladder": ladder, "contrasts": contrasts}


def _extract_pfc_endogenous_context(
    seeds: list[int],
    *,
    plastic: bool,
    tau_iti_s: float | None,
    jitter_ms: float = 0.0,
    n_ep1: int = 50,
    n_ep2: int = 50,
    n_ep3: int = 40,
) -> tuple[np.ndarray, list[list[str]], list[list[str]]]:
    """Run oracle-free 3-area V1->V4->PFC spiking circuit and return strictly causal, s_est-free
    pre-p4 endogenous prediction differential ctx_pfc[ti, si] = pred_B - pred_A (from W_p @ h_pre).

    Zero u_ab oracle in PFC; zero stimulus omissions; zero p4_dir leaky-integrator wrapper.
    """
    for s in seeds:
        guard_seed(s)
    S = len(seeds)
    n_tot_trials = n_ep1 + n_ep2 + n_ep3

    # Counterbalanced streams per seed (omission-free)
    streams_per_seed: list[list[tuple[str, ...]]] = []
    epochs_per_seed: list[list[str]] = []
    for si, s_val in enumerate(seeds):
        rng_seq = np.random.default_rng(91000 + s_val)
        ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(n_ep1)]
        ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(n_ep2)]
        ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(n_ep3)]
        if si % 2 == 0:
            seq = ep1 + ep2 + ep3
            ep_l = ["ep1"] * n_ep1 + ["ep2"] * n_ep2 + ["ep3"] * n_ep3
        else:
            seq = ep2 + ep1 + ep3
            ep_l = ["ep2"] * n_ep2 + ["ep1"] * n_ep1 + ["ep3"] * n_ep3
        assert_omission_free(seq)
        streams_per_seed.append(seq)
        epochs_per_seed.append(ep_l)

    # Lightweight exact-exp V1->V4->PFC slow-trace predictive readout (zero u_ab oracle: driven by spiking V4_M)
    dt_ms = 2.0
    dt_s = dt_ms * 1e-3
    n_v1, n_v4 = 24, 24
    half = 12
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    max_jit = int(round(jitter_ms / dt_ms))
    dec_v = jnp.float32(math.exp(-dt_ms / 20.0))
    one_m_dec_v = jnp.float32(1.0 - math.exp(-dt_ms / 20.0))
    dec_read = jnp.float32(math.exp(-dt_ms / 40.0))
    one_m_dec_read = jnp.float32(1.0 - math.exp(-dt_ms / 40.0))
    inst_hz_scale = jnp.float32(1000.0 / (dt_ms * float(half)))

    # 24 unassigned slow sequence traces (intermediate sigma_h=0.040, local normalization)
    centers_2d, sigmas_2d, tau_slow, _ = _arch_basis_params("intermediate")
    centers = centers_2d[0]
    sigmas = sigmas_2d[0]
    tau_slow_j = jnp.asarray(tau_slow, dtype=jnp.float32)
    centers_j = jnp.asarray(centers, dtype=jnp.float32)
    sigmas_j = jnp.asarray(sigmas, dtype=jnp.float32)
    dec_slow = jnp.exp(-jnp.float32(dt_s) / tau_slow_j)
    one_m_dec_slow = jnp.float32(1.0) - dec_slow
    iti_decay = jnp.exp(-jnp.float32(2.0) / (jnp.float32(tau_iti_s) if tau_iti_s is not None else tau_slow_j))

    @jax.jit
    def _run_slot(carry0, xs_all):
        def _step(carry, xs):
            v1, r1, v4, r4, z_slow, r_read, key = carry
            da, db, step_i = xs
            k1, k2 = jax.random.split(jax.random.fold_in(key, step_i), 2)
            # V1_E (first half A-tuned, second half B-tuned; physiological ~10-25 Hz driven)
            i1_a = jnp.float32(19.0) + jnp.float32(35.0) * da[:, None] + jax.random.normal(k1, (S, half), jnp.float32) * jnp.float32(2.5)
            i1_b = jnp.float32(19.0) + jnp.float32(35.0) * db[:, None] + jax.random.normal(k1, (S, half), jnp.float32) * jnp.float32(2.5)
            i1 = jnp.concatenate([i1_a, i1_b], axis=1)
            act1 = r1 == 0
            v1 = jnp.where(act1, jnp.float32(-70.0) + (v1 + jnp.float32(70.0)) * dec_v + i1 * one_m_dec_v, jnp.float32(-65.0))
            sp1 = act1 & (v1 >= jnp.float32(-50.0))
            v1 = jnp.where(sp1, jnp.float32(-65.0), v1)
            r1 = jnp.where(sp1, jnp.int32(1), jnp.maximum(jnp.int32(0), r1 - jnp.int32(1)))

            # V4_M driven solely by V1 spikes (zero u_ab oracle)
            sp1_a = jnp.mean(sp1[:, :half].astype(jnp.float32), axis=1, keepdims=True)
            sp1_b = jnp.mean(sp1[:, half:].astype(jnp.float32), axis=1, keepdims=True)
            i4_a = jnp.float32(18.5) + jnp.float32(40.0) * sp1_a + jax.random.normal(k2, (S, half), jnp.float32) * jnp.float32(2.5)
            i4_b = jnp.float32(18.5) + jnp.float32(40.0) * sp1_b + jax.random.normal(k2, (S, half), jnp.float32) * jnp.float32(2.5)
            i4 = jnp.concatenate([i4_a, i4_b], axis=1)
            act4 = r4 == 0
            v4 = jnp.where(act4, jnp.float32(-70.0) + (v4 + jnp.float32(70.0)) * dec_v + i4 * one_m_dec_v, jnp.float32(-65.0))
            sp4 = act4 & (v4 >= jnp.float32(-50.0))
            v4 = jnp.where(sp4, jnp.float32(-65.0), v4)
            r4 = jnp.where(sp4, jnp.int32(1), jnp.maximum(jnp.int32(0), r4 - jnp.int32(1)))

            # Filtered V4_M spiking rate (Hz) -> normalized ascending drive to PFC slow traces
            r_inst = jnp.stack([
                jnp.sum(sp4[:, :half].astype(jnp.float32), axis=1) * inst_hz_scale,
                jnp.sum(sp4[:, half:].astype(jnp.float32), axis=1) * inst_hz_scale,
            ], axis=1)
            r_read = r_read * dec_read + r_inst * one_m_dec_read
            r_norm = jnp.clip((r_read - jnp.float32(3.0)) / jnp.float32(20.0), 0.0, 1.5)
            # Slow traces: first 12 driven by V4_M_A, second 12 by V4_M_B
            z_in = jnp.concatenate([
                jnp.broadcast_to(r_norm[:, 0:1], (S, 12)),
                jnp.broadcast_to(r_norm[:, 1:2], (S, 12)),
            ], axis=1)
            z_slow = z_slow * dec_slow + z_in * one_m_dec_slow
            return (v1, r1, v4, r4, z_slow, r_read, key), r_norm
        return jax.lax.scan(_step, carry0, xs_all)

    v1 = jnp.full((S, n_v1), -70.0, dtype=jnp.float32)
    r1 = jnp.zeros((S, n_v1), dtype=jnp.int32)
    v4 = jnp.full((S, n_v4), -70.0, dtype=jnp.float32)
    r4 = jnp.zeros((S, n_v4), dtype=jnp.int32)
    z_slow = jnp.zeros((S, 24), dtype=jnp.float32)
    r_read = jnp.zeros((S, 2), dtype=jnp.float32)
    W_p = np.zeros((S, 2, 24), dtype=np.float64)
    ctx_pfc = np.zeros((n_tot_trials, S), dtype=np.float64)
    key_base = jax.random.PRNGKey(77700 + int(jitter_ms))
    rng_j = np.random.default_rng(88800 + int(jitter_ms))
    step_ctr = 0

    for ti in range(n_tot_trials):
        for slot_idx in range(4):
            # Stimulus slot p1..p4
            da_l, db_l = [], []
            for si in range(S):
                tok = streams_per_seed[si][ti][slot_idx]
                if tok == "A":
                    da_l.append(drives["A"][:, 0])
                    db_l.append(drives["A"][:, 1])
                else:
                    da_l.append(drives["B"][:, 0])
                    db_l.append(drives["B"][:, 1])
            da_j = jnp.asarray(np.stack(da_l, axis=1), dtype=jnp.float32)  # (T, S)
            db_j = jnp.asarray(np.stack(db_l, axis=1), dtype=jnp.float32)

            # Strictly BEFORE p4 arrives (at end of d3), read out endogenous prediction W_p @ h_pre!
            if slot_idx == 3:
                z_np = np.asarray(z_slow, dtype=np.float64)
                h_raw = np.exp(-0.5 * ((z_np - np.asarray(centers)) / np.asarray(sigmas)) ** 2)
                h_pre = h_raw * (C_TARGET_LOCAL / np.maximum(np.sum(h_raw, axis=1, keepdims=True), 1e-6))
                pred_ab = np.einsum("sij,sj->si", W_p, h_pre)  # (S, 2): [pred_A, pred_B]
                # Positive when PFC predicts B (AAAB), negative when PFC predicts A (AAAA)
                ctx_pfc[ti, :] = pred_ab[:, 1] - pred_ab[:, 0]

            (v1, r1, v4, r4, z_slow, r_read, _), r_norm_hist = _run_slot(
                (v1, r1, v4, r4, z_slow, r_read, jax.random.fold_in(key_base, step_ctr)),
                (da_j, db_j, jnp.arange(t_p, dtype=jnp.int32)),
            )
            step_ctr += 1

            # Local unsupervised predictive transition plasticity at p4 (strictly AFTER pre-p4 readout)
            if plastic and slot_idx == 3:
                r_post = np.mean(np.asarray(r_norm_hist, dtype=np.float64), axis=0)  # (S, 2)
                # Multiplicative-decay delta rule matching P2/P3
                err = r_post - np.clip(pred_ab, 0.0, 1.5)
                W_p = np.clip((1.0 - 0.01) * W_p + 0.30 * np.einsum("si,sj->sij", err, h_pre), 0.0, 2.0)

            # Delay slot d1..d3 (with optional timing jitter)
            if slot_idx < 3:
                t_del = t_d + (int(rng_j.integers(-max_jit, max_jit + 1)) if max_jit > 0 else 0)
                t_del = max(10, t_del)
                z_del = jnp.zeros((t_del, S), dtype=jnp.float32)
                (v1, r1, v4, r4, z_slow, r_read, _), _ = _run_slot(
                    (v1, r1, v4, r4, z_slow, r_read, jax.random.fold_in(key_base, step_ctr)),
                    (z_del, z_del, jnp.arange(t_del, dtype=jnp.int32)),
                )
                step_ctr += 1

        # 2.0 s ITI decay of slow traces
        z_slow = z_slow * iti_decay

    return ctx_pfc, streams_per_seed, epochs_per_seed


def run_part_b_carrier_vs_information(
    seeds: list[int],
    *,
    p4_amps: tuple[float, ...] = (18.0, 22.0, 26.0),
) -> dict[str, Any]:
    """Part B: Separate common-mode modulation, carrier dynamics, and generalizable information processing."""
    for s in seeds:
        guard_seed(s)
    S = len(seeds)
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_sym = _symmetrize_w_t2(np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64))
    stepper_20_syn = _make_jit_motor_lif_stepper(20, tau_syn_ms=15.0)
    offs_20 = jnp.zeros((20,), dtype=jnp.float32)
    af, as1 = DT_S / 0.020, DT_S / 0.100

    # Extract strictly causal, s_est-free endogenous PFC signals
    ctx_static, streams, epochs = _extract_pfc_endogenous_context(seeds, plastic=False, tau_iti_s=None, jitter_ms=0.0)
    ctx_a0_0ms, _, _ = _extract_pfc_endogenous_context(seeds, plastic=True, tau_iti_s=None, jitter_ms=0.0)
    ctx_a1_0ms, _, _ = _extract_pfc_endogenous_context(seeds, plastic=True, tau_iti_s=0.25, jitter_ms=0.0)
    ctx_a1_80ms, _, _ = _extract_pfc_endogenous_context(seeds, plastic=True, tau_iti_s=0.25, jitter_ms=80.0)
    n_trials = ctx_a0_0ms.shape[0]

    # Build M1 (constant DC carrier, no learner) and M2 (simpler matched 1-DOF leaky tracker)
    ctx_m1 = np.ones((n_trials, S), dtype=np.float64)
    ctx_m2 = np.zeros((n_trials, S), dtype=np.float64)
    for si in range(S):
        s_ema = 0.0
        for ti in range(n_trials):
            ctx_m2[ti, si] = s_ema
            p4_dir = 1.0 if streams[si][ti][3] == "B" else -1.0
            s_ema = 0.85 * s_ema + 0.15 * p4_dir

    # Within-epoch shuffle of M5a (destroys trial-level alignment while keeping block mean)
    ctx_m3 = np.zeros_like(ctx_a1_0ms)
    rng_sh = np.random.default_rng(2025 + 6666)
    for si in range(S):
        for ep_lbl in ("ep1", "ep2", "ep3"):
            idx = [ti for ti in range(n_trials) if epochs[si][ti] == ep_lbl]
            ctx_m3[idx, si] = ctx_a1_0ms[rng_sh.permutation(idx), si]

    # RMS-match all non-zero context signals to M2's RMS
    rms_ref = max(float(np.sqrt(np.mean(ctx_m2 ** 2))), 1e-6)
    def _rms_match(arr: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(np.mean(arr ** 2)))
        return arr * (rms_ref / r) if r > 1e-9 else arr

    arms_ctx = {
        "M0_Reactive_Only": None,
        "M1_Constant_Carrier_NoLearner": _rms_match(ctx_m1),
        "M2_Simple_1DOF_LeakyTracker": ctx_m2,
        "M3_PFC_WithinEpoch_Shuffled": _rms_match(ctx_m3),
        "M4_Static_3Area_PFC": _rms_match(ctx_static),
        "M5_Plastic_3Area_PFC_A0_0ms": _rms_match(ctx_a0_0ms),
        "M5a_Plastic_3Area_PFC_A1_0ms": _rms_match(ctx_a1_0ms),
        "M5a_Plastic_3Area_PFC_A1_80ms": _rms_match(ctx_a1_80ms),
    }

    def _eval_pulse(ctx_mat: np.ndarray | None, p4_amp: float) -> dict[str, Any]:
        per_s = []
        for si, s_val in enumerate(seeds):
            rng_m = np.random.default_rng(s_val + 7700)
            p = np.zeros((n_trials, 2), dtype=np.float64)
            v = np.zeros((n_trials, 2), dtype=np.float64)
            p_buf = [p.copy(), p.copy(), p.copy()]
            ff = np.zeros((n_trials, 4), dtype=np.float64)
            fs1 = np.zeros((n_trials, 4), dtype=np.float64)
            ctx_vec = np.zeros(n_trials, dtype=np.float64) if ctx_mat is None else ctx_mat[:, si]
            # Pulse direction: B -> -x, A -> +x; positive ctx_vec (predicting B) applies +x anticipatory force
            p4_dirs = np.array([-1.0 if streams[si][ti][3] == "B" else 1.0 for ti in range(n_trials)], dtype=np.float64)
            hold_ok = np.ones(n_trials, dtype=bool)
            noises = rng_m.normal(0.0, 0.25, size=(45, n_trials, 2))
            v_lif = jnp.full((n_trials, 80), -70.0, dtype=jnp.float32)
            ref_lif = jnp.zeros((n_trials, 80), dtype=jnp.int32)
            g_lif = jnp.zeros((n_trials, 80), dtype=jnp.float32)
            key_s = jax.random.PRNGKey(s_val + 9900)

            for st in range(45):
                p_obs = p_buf[0]
                x, y = p_obs[:, 0], p_obs[:, 1]
                arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
                up_now = arr / (arr + 1.0)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                psi = np.concatenate([ff, on1, off1], axis=1)
                motor_amps = CALIBRATED_G_D * (psi @ W_sym.T)
                v_lif, ref_lif, g_lif, rts_j = stepper_20_syn(
                    v_lif, ref_lif, g_lif, jnp.asarray(motor_amps, dtype=jnp.float32), offs_20, jax.random.fold_in(key_s, st)
                )
                rts = np.asarray(rts_j, dtype=np.float64)
                act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
                if 5 <= st < 12:
                    act[:, 0] = np.clip(act[:, 0] + 3.5 * ctx_vec, -6.0, 6.0)
                pulse = np.zeros((n_trials, 2), dtype=np.float64)
                if 10 <= st < 15:
                    pulse[:, 0] = p4_amp * p4_dirs
                a_p = (act + pulse + noises[st] - 0.10 * v) / 1.0
                p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
                v = v + DT_S * a_p
                p_buf.append(p.copy())
                p_buf.pop(0)
                rn = np.hypot(p[:, 0], p[:, 1])
                if st >= 10:
                    hold_ok &= (rn <= ACQ_RADIUS)

            ep1_m = np.array([epochs[si][ti] == "ep1" for ti in range(n_trials)], dtype=bool)
            ep2_m = np.array([epochs[si][ti] == "ep2" for ti in range(n_trials)], dtype=bool)
            ep3_m = np.array([epochs[si][ti] == "ep3" for ti in range(n_trials)], dtype=bool)
            ep12_m = ep1_m | ep2_m
            per_s.append({
                "ep12_valid_rate": float(np.mean(hold_ok[ep12_m])),
                "ep1_valid_rate": float(np.mean(hold_ok[ep1_m])),
                "ep2_valid_rate": float(np.mean(hold_ok[ep2_m])),
                "ep3_neutral_valid_rate": float(np.mean(hold_ok[ep3_m])),
            })
        return {
            "ep12_valid_rate": _mean_ci([x["ep12_valid_rate"] for x in per_s]),
            "ep1_valid_rate": _mean_ci([x["ep1_valid_rate"] for x in per_s]),
            "ep2_valid_rate": _mean_ci([x["ep2_valid_rate"] for x in per_s]),
            "ep3_neutral_valid_rate": _mean_ci([x["ep3_neutral_valid_rate"] for x in per_s]),
        }

    dose_res: dict[str, Any] = {}
    for amp in p4_amps:
        akey = f"p4_{int(amp)}"
        dose_res[akey] = {name: _eval_pulse(cmat, amp) for name, cmat in arms_ctx.items()}

    a22 = dose_res["p4_22"]
    contrasts_22 = {
        "M5a_A1_minus_M0_ep12": _seed_inference([a - b for a, b in zip(a22["M5a_Plastic_3Area_PFC_A1_0ms"]["ep12_valid_rate"]["per_seed"], a22["M0_Reactive_Only"]["ep12_valid_rate"]["per_seed"])]),
        "M5a_A1_minus_M1_Const_ep12": _seed_inference([a - b for a, b in zip(a22["M5a_Plastic_3Area_PFC_A1_0ms"]["ep12_valid_rate"]["per_seed"], a22["M1_Constant_Carrier_NoLearner"]["ep12_valid_rate"]["per_seed"])]),
        "M5a_A1_minus_M4_Static_ep12": _seed_inference([a - b for a, b in zip(a22["M5a_Plastic_3Area_PFC_A1_0ms"]["ep12_valid_rate"]["per_seed"], a22["M4_Static_3Area_PFC"]["ep12_valid_rate"]["per_seed"])]),
        "M5a_A1_minus_M2_Leaky_ep12": _seed_inference([a - b for a, b in zip(a22["M5a_Plastic_3Area_PFC_A1_0ms"]["ep12_valid_rate"]["per_seed"], a22["M2_Simple_1DOF_LeakyTracker"]["ep12_valid_rate"]["per_seed"])]),
        "M5a_A1_80ms_minus_M0_ep12": _seed_inference([a - b for a, b in zip(a22["M5a_Plastic_3Area_PFC_A1_80ms"]["ep12_valid_rate"]["per_seed"], a22["M0_Reactive_Only"]["ep12_valid_rate"]["per_seed"])]),
    }

    return {
        "s_est_free_readout": True,
        "zero_u_ab_oracle_in_pfc": True,
        "dose_response": dose_res,
        "contrasts_p4_22": contrasts_22,
    }


def eval_p4_carrier_and_competence(
    seeds: list[int] | None = None,
    *,
    n_trials_part_a: int = 200,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds_use = list(DEV_SEEDS_8) if seeds is None else list(seeds)
    for s in seeds_use:
        guard_seed(s)
    part_a = run_part_a_competence_ladder(seeds_use, n_trials=n_trials_part_a)
    part_b = run_part_b_carrier_vs_information(seeds_use)
    return {
        "schema_version": "fixation_glo_p4_carrier_and_competence_v1",
        "seeds": seeds_use,
        "seed_2026_locked": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "s_est_free_readout": True,
        "part_a_autonomous_competence": part_a,
        "part_b_carrier_vs_information": part_b,
        "runtime_s": float(time.perf_counter() - t0),
    }
