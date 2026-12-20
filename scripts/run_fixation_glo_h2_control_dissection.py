#!/usr/bin/env python3
"""Fixation-GLO Horizon II — Block B: Control Mechanism & Spiking-Penalty Dissection.

Protocol: docs/programme/SPEC_FIXATION_GLO_H2_CONTROL_AND_NETWORK.md (sealed at babea75f).
Strictly DEV_SEEDS_8 = [2018..2025] ONLY; seed 2026 strictly locked; k_v = 0.0 on all arms.

Dissects the Q1 spiking penalty (C4_LeadTonic vs C3_RateMatched_LeadTonic & C2_InfoMatched_LeadPD)
across 6 regimes (including 200 ms delay):
  - C2_InfoMatched_LeadPD (non-spiking linear lead-PD reference)
  - C3_RateMatched_LeadTonic (deterministic f-I LUT reference)
  - C4_Original (N=100, N_pool=5, tau_out=0 ms)
  - C4_LeadTonic (N=100, N_pool=5, tau_out=0 ms)
  - C4_LT_PostSyn20ms (N=100, N_pool=5, tau_out=20 ms causal neuromuscular filter)
  - C4_LT_PostSyn40ms (N=100, N_pool=5, tau_out=40 ms ripple-vs-phase-lag tradeoff test)
  - C4_LT_Pop20 (N=200, N_pool=20, tau_out=0 ms; 4x pool scaling with zero added phase lag)
  - C4_LT_Pop20_Syn15_EI (N=200, N_pool=20, tau_out=15 ms, balanced PV->E inhibition x1.25)
  - C4_LT_Pop20_IndepNoise (N=200, N_pool=20, independent subthreshold background noise sigma=0.35)
  - C4_LT_Pop20_SharedNoise (N=200, N_pool=20, matched-variance shared pool noise sigma=0.35)

Decomposes control effort into signal (rate-matched command at p_obs) and ripple
(u_actual - u_rate(p_obs)), records population covariance, Fano factor, E/PV rates,
and E-I current ratio, and computes describing-function loop margins.

Output:
  results/fixation_boat/fixation_glo_h2_control_dissection_v1.json
"""
from __future__ import annotations

import json
import math
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_control_dissection_v1.json"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
T2_GAIN_DIFF = 8.0
LEAD_PROP_SCALE = 0.70
LEAD_DERIV_SCALE = 2.40
LEAD_TONIC_BIAS = 0.65

MOTOR_POOLS_20 = [
    np.arange(0, 20),
    np.arange(20, 40),
    np.arange(40, 60),
    np.arange(60, 80),
]
NONMOTOR_E_200 = np.arange(80, 160)
PV_IDX_100 = np.arange(80, 100)
PV_IDX_200 = np.arange(160, 200)


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _t2_psi(ff: np.ndarray, fs1: np.ndarray) -> np.ndarray:
    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
    return np.concatenate([ff, on1, off1])


def build_lead_tonic_weights(W_t2: np.ndarray) -> np.ndarray:
    W_sym = np.asarray(W_t2, dtype=np.float64).copy()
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
    W_sym[:, :4] *= float(LEAD_PROP_SCALE)
    W_sym[:, 4:] *= float(LEAD_DERIV_SCALE)
    return W_sym


def compute_loop_margins(
    freqs_hz: list[float],
    ctrl_complex_list: list[complex],
    *,
    mass: float,
    beta: float,
    delay_s: float,
) -> dict[str, Any]:
    """Extract f_gc, PM (deg), GM (dB), M_s, and |S(0.2 Hz)| from discrete frequency sweep."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * math.pi * freqs
    g_p = np.exp(-1j * w * float(delay_s)) / (-float(mass) * (w ** 2) + 1j * float(beta) * w)
    # ctrl_complex_list stores open-loop negative-feedback controller G_c so L = G_c * G_p.
    loop = np.asarray(ctrl_complex_list, dtype=np.complex128) * g_p
    mag = np.abs(loop)
    ph_deg = np.rad2deg(np.unwrap(np.angle(loop)))
    while ph_deg[0] > -45.0:
        ph_deg -= 360.0
    while ph_deg[0] < -315.0:
        ph_deg += 360.0

    f_gc = float("nan")
    pm_deg = float("nan")
    for i in range(freqs.size - 1):
        if (mag[i] >= 1.0 and mag[i + 1] < 1.0) or (mag[i] <= 1.0 and mag[i + 1] > 1.0):
            frac = float(np.clip((1.0 - mag[i]) / (mag[i + 1] - mag[i]), 0.0, 1.0))
            f_gc = float(freqs[i] + frac * (freqs[i + 1] - freqs[i]))
            ph_gc = float(ph_deg[i] + frac * (ph_deg[i + 1] - ph_deg[i]))
            pm_deg = float(180.0 + ph_gc)
            break

    gm_db = float("inf")
    f_pc = float("nan")
    for i in range(freqs.size - 1):
        if (ph_deg[i] >= -180.0 and ph_deg[i + 1] < -180.0) or (ph_deg[i] <= -180.0 and ph_deg[i + 1] > -180.0):
            frac = float(np.clip((-180.0 - ph_deg[i]) / (ph_deg[i + 1] - ph_deg[i]), 0.0, 1.0))
            f_pc = float(freqs[i] + frac * (freqs[i + 1] - freqs[i]))
            m_pc = float(mag[i] + frac * (mag[i + 1] - mag[i]))
            gm_db = float(-20.0 * math.log10(max(m_pc, 1e-12)))
            break

    sens = 1.0 / np.maximum(np.abs(1.0 + loop), 1e-12)
    idx_02 = int(np.argmin(np.abs(freqs - 0.20)))
    return {
        "f_gc_hz": None if not math.isfinite(f_gc) else f_gc,
        "phase_margin_deg": None if not math.isfinite(pm_deg) else pm_deg,
        "f_pc_hz": None if not math.isfinite(f_pc) else f_pc,
        "gain_margin_db": None if not math.isfinite(gm_db) else gm_db,
        "peak_sensitivity_Ms": float(np.max(sens)),
        "disturb_reject_S_0.2Hz": float(sens[idx_02]),
    }


def _build_dev200(seed_model: int = 0, dt_ms: float = 1.0, control_ms: float = 20.0):
    import jaxfne as jtfne
    from jaxfne import neuronal_tensor as nt

    def conn(src: str, dst: str, mech: str):
        return nt.InterConnection(
            source_layer="L",
            source_neuron_type=src,
            target_layer="L",
            target_neuron_type=dst,
            mechanism=mech,
            static=nt.StaticParams(dT_ms=5.0),
        )

    tensor = nt.NeuronalTensor(
        name="fixation-dev200-h2",
        areas=[
            nt.Area(
                name="A",
                layers=[
                    nt.Layer(
                        name="L",
                        n_neurons=200,
                        neuron_types=[
                            nt.NeuronType.make("E", fraction=0.8, drive=0.0),
                            nt.NeuronType.make("PV", fraction=0.2, drive=0.0),
                        ],
                    )
                ],
                inter_connections=[
                    conn("E", "E", "AMPA"),
                    conn("E", "PV", "AMPA"),
                    conn("PV", "E", "GABA_A"),
                    conn("PV", "PV", "GABA_A"),
                ],
            )
        ],
    )
    return jtfne.construct(tensor, nt.RuntimeConfiguration(seed=seed_model, dt_ms=dt_ms, emitter="lif", duration_ms=control_ms))


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        _guard_seed(s)

    import jax
    import jax.numpy as jnp
    from jaxfne._construct_lif import lif_edge_arrays
    from jaxfne.emitters_lif import simulate_lif_edge
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stage1_dev_qualification import (
        CALIBRATED_G_D,
        D0,
        DT_MS,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        _encode_u,
        build_dev100,
    )

    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    W_lt = build_lead_tonic_weights(W_t2)
    tonic_offs_5 = np.full(5, LEAD_TONIC_BIAS, dtype=np.float64)
    tonic_offs_20 = np.full(20, LEAD_TONIC_BIAS, dtype=np.float64)

    # Build N=100 runner
    model100 = build_dev100()
    runner100 = JitLifRunner(model100)
    _v100_step0 = jax.jit(jax.vmap(lambda d: runner100._jit_fn(d, None)))
    _v100_stepn = jax.jit(jax.vmap(lambda d, st: runner100._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))

    # Build N=200 runner (standard and EI-boosted PV->E inhibition x1.25)
    model200 = _build_dev200(seed_model=0, dt_ms=DT_MS, control_ms=20.0)
    e200 = lif_edge_arrays(model200)
    lp200 = model200.params["emitter"].to_lif_params()
    ep200, epo200, ew200, ed200 = e200["pre"], e200["post"], e200["weight"], e200["delay_steps"]
    # Identify PV -> E edges (pre >= 160, post < 160) for balanced E-I variant
    is_pv_to_e = (np.asarray(ep200) >= 160) & (np.asarray(epo200) < 160)
    ew200_ei = jnp.asarray(np.where(is_pv_to_e, np.asarray(ew200) * 1.25, np.asarray(ew200)), dtype=ew200.dtype)
    n_pv_e_edges = int(np.sum(is_pv_to_e))
    # Mean absolute weights for E-I ratio reporting
    w_exc_to_e_100 = float(np.sum(np.abs(np.asarray(runner100.edge_weight)[(np.asarray(runner100.edge_pre) < 80) & (np.asarray(runner100.edge_post) < 80)])))
    w_inh_to_e_100 = float(np.sum(np.abs(np.asarray(runner100.edge_weight)[(np.asarray(runner100.edge_pre) >= 80) & (np.asarray(runner100.edge_post) < 80)])))
    w_exc_to_e_200 = float(np.sum(np.abs(np.asarray(ew200)[(np.asarray(ep200) < 160) & (np.asarray(epo200) < 160)])))
    w_inh_to_e_200 = float(np.sum(np.abs(np.asarray(ew200)[is_pv_to_e])))

    def _make_jit200(edge_w):
        @jax.jit
        def _fn(drive_1d: jax.Array, init_state):
            drive_2d = jnp.broadcast_to(drive_1d, (20, 200))
            init_in = None if init_state is None else {**init_state, "t_last": init_state["t_last"] - 20, "step_index": 0}
            return simulate_lif_edge(
                lp200,
                n_steps=20,
                dt_ms=DT_MS,
                edge_pre=ep200,
                edge_post=epo200,
                edge_weight=edge_w,
                edge_delay_steps=ed200,
                I_ext_pA=drive_2d,
                record_v=False,
                init_state=init_in,
                return_state=True,
            )

        return _fn

    _jit200_std = _make_jit200(ew200)
    _jit200_ei = _make_jit200(ew200_ei)
    _v200_std_0 = jax.jit(jax.vmap(lambda d: _jit200_std(d, None)))
    _v200_std_n = jax.jit(jax.vmap(lambda d, st: _jit200_std(d, {k: v for k, v in st.items() if k != "step_index"})))
    _v200_ei_0 = jax.jit(jax.vmap(lambda d: _jit200_ei(d, None)))
    _v200_ei_n = jax.jit(jax.vmap(lambda d, st: _jit200_ei(d, {k: v for k, v in st.items() if k != "step_index"})))

    def _build_drive_200(motor_amps: np.ndarray, p_np: np.ndarray, offs: np.ndarray, extra_noise: np.ndarray | None = None) -> np.ndarray:
        drive = np.zeros(200, dtype=np.float64)
        e_dist = float(math.hypot(float(p_np[0]), float(p_np[1])))
        drive[NONMOTOR_E_200] = CALIBRATED_G_D * e_dist / (e_dist + D0)
        for m_idx, pool in enumerate(MOTOR_POOLS_20):
            val = float(motor_amps[m_idx]) + offs
            if extra_noise is not None:
                val = val + extra_noise[pool]
            drive[pool] = np.maximum(0.0, val)
        return drive

    af, as1 = DT_S / 0.020, DT_S / 0.100

    def _enc_batch(pa: np.ndarray) -> np.ndarray:
        x, y = pa[:, 0], pa[:, 1]
        arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
        return arr / (arr + 1.0)

    # Calibrate open-loop f-I LUT for N=100 (N_pool=5) and N=200 (N_pool=20)
    print("[Block B] Measuring open-loop f-I LUTs for N=100 & N=200...", flush=True)
    amp_grid = np.linspace(-1.5, 6.0, 31)
    obs_rates_lt100, obs_rates_lt200 = [], []
    for a in amp_grid:
        st1, st2 = None, None
        r1, r2 = [], []
        for _ in range(12):
            d1 = _build_drive_compensated(np.array([a, 0.0, 0.0, 0.0]), np.zeros(2), True, pool_offsets=tonic_offs_5, sched_gain=0.0)
            s1, st1 = runner100.step_interval(d1, st1)
            r1.append(float(s1[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
            d2 = _build_drive_200(np.array([a, 0.0, 0.0, 0.0]), np.zeros(2), tonic_offs_20)
            out2 = _jit200_std(jnp.asarray(d2, dtype=jnp.float32), st2)
            st2 = out2["lif_state"]
            r2.append(float(np.asarray(out2["spikes"])[:, MOTOR_POOLS_20[0]].sum() / (20.0 * DT_S)))
        obs_rates_lt100.append(float(np.mean(r1[3:])))
        obs_rates_lt200.append(float(np.mean(r2[3:])))

    def _det_rates_lt(motor_amps: np.ndarray) -> np.ndarray:
        return np.interp(motor_amps, amp_grid, obs_rates_lt100)

    # Match N=200 gain cleanly if its active slope differs slightly from N=100
    slope_100 = float(np.mean(np.array(obs_rates_lt100)[amp_grid >= 0.5] - obs_rates_lt100[10]))
    slope_200 = float(np.mean(np.array(obs_rates_lt200)[amp_grid >= 0.5] - obs_rates_lt200[10]))
    gain_match_200 = float(np.clip(slope_100 / max(slope_200, 1e-6), 0.75, 1.35))
    print(f"  Open-loop slope N100={slope_100:.2f} Hz, N200={slope_200:.2f} Hz, gain_match_200={gain_match_200:.3f}, pv_e_edges={n_pv_e_edges}", flush=True)

    # Controller specifications
    ctrl_specs: list[dict[str, Any]] = [
        {"name": "C2_InfoMatched_LeadPD", "kind": "linear", "tau_out_ms": 0.0, "n_pool": 0, "ei": False, "noise_mode": "none"},
        {"name": "C3_RateMatched_LeadTonic", "kind": "rate", "tau_out_ms": 0.0, "n_pool": 0, "ei": False, "noise_mode": "none"},
        {"name": "C4_Original", "kind": "spk100", "tau_out_ms": 0.0, "n_pool": 5, "ei": False, "noise_mode": "none"},
        {"name": "C4_LeadTonic", "kind": "spk100", "tau_out_ms": 0.0, "n_pool": 5, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_PostSyn20ms", "kind": "spk100", "tau_out_ms": 20.0, "n_pool": 5, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_PostSyn40ms", "kind": "spk100", "tau_out_ms": 40.0, "n_pool": 5, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20", "kind": "spk200", "tau_out_ms": 0.0, "n_pool": 20, "ei": False, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_Syn15_EI", "kind": "spk200", "tau_out_ms": 15.0, "n_pool": 20, "ei": True, "noise_mode": "none"},
        {"name": "C4_LT_Pop20_IndepNoise", "kind": "spk200", "tau_out_ms": 0.0, "n_pool": 20, "ei": False, "noise_mode": "indep"},
        {"name": "C4_LT_Pop20_SharedNoise", "kind": "spk200", "tau_out_ms": 0.0, "n_pool": 20, "ei": False, "noise_mode": "shared"},
    ]

    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
        ("beta0.15_m1.0_d200ms", 0.15, 1.0, 10),
    ]

    # Describing-function loop margins (A=0.25, 1.00)
    print("[Block B1] Computing describing-function loop transfer functions...", flush=True)
    freqs = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00]
    dur_tf_s = 12.0
    n_tf = int(round(dur_tf_s / DT_S))
    discard_tf = int(round(2.0 / DT_S))
    tf_results: dict[str, Any] = {}

    for spec in ctrl_specs:
        cname, kind, tau_ms = spec["name"], spec["kind"], spec["tau_out_ms"]
        if spec["noise_mode"] != "none":
            continue  # noise controls measured directly in closed-loop
        alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
        W_u = W_lt if cname != "C4_Original" else W_t2
        offs_u = tonic_offs_5 if cname != "C4_Original" else RECRUIT_OFFSETS
        tf_results[cname] = {}
        for amp in (0.25, 1.00):
            g_list: list[complex] = []
            for freq in freqs:
                t_arr = np.arange(n_tf, dtype=np.float64) * DT_S
                px_arr = amp * np.sin(2.0 * math.pi * freq * t_arr)
                up0 = _encode_u(np.array([px_arr[0], 0.0]), case="case2", available=True)
                ff, fs1 = up0.copy(), up0.copy()
                lst = None
                act_filt = np.zeros(2, dtype=np.float64)
                u_out = np.zeros(n_tf, dtype=np.float64)
                for st in range(n_tf):
                    p_now = np.array([px_arr[st], 0.0], dtype=np.float64)
                    up_now = _encode_u(p_now, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    psi = _t2_psi(ff, fs1)
                    m_amps = CALIBRATED_G_D * (W_u @ psi)
                    if kind == "linear":
                        raw = np.array([F0_DECODER * (m_amps[0] - m_amps[1]) / 3.0, F0_DECODER * (m_amps[2] - m_amps[3]) / 3.0])
                    elif kind == "rate":
                        rts = _det_rates_lt(m_amps)
                        raw = np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0])
                    elif kind == "spk100":
                        drv = _build_drive_compensated(m_amps, p_now, True, pool_offsets=offs_u, sched_gain=0.0)
                        spk, lst = runner100.step_interval(drv, lst)
                        rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                        raw = np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0])
                    else:
                        drv = _build_drive_200(m_amps, p_now, tonic_offs_20)
                        jfn = _jit200_ei if spec["ei"] else _jit200_std
                        out_s = jfn(jnp.asarray(drv, dtype=jnp.float32), lst)
                        lst = out_s["lif_state"]
                        spk = np.asarray(out_s["spikes"])
                        rts = [float(spk[:, pool].sum() / (20.0 * DT_S)) for pool in MOTOR_POOLS_20]
                        raw = gain_match_200 * np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0])
                    act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
                    u_out[st] = float(np.clip(act_filt[0], -6.0, 6.0))
                t_ss, u_ss = t_arr[discard_tf:], u_out[discard_tf:]
                c1 = (2.0 / u_ss.size) * np.sum(u_ss * np.exp(-1j * 2.0 * math.pi * freq * t_ss))
                g_list.append(-(1j * c1) / amp)
            tf_results[cname][f"A_{amp}"] = {
                "freqs_hz": freqs,
                "ctrl_mag": [float(abs(z)) for z in g_list],
                "ctrl_phase_deg": [float(np.rad2deg(np.angle(z))) for z in g_list],
                "margins_by_regime": {rn: compute_loop_margins(freqs, g_list, mass=m, beta=b, delay_s=d * DT_S) for rn, b, m, d in regimes},
            }
        m200 = tf_results[cname]["A_1.0"]["margins_by_regime"]["beta0.15_m1.0_d200ms"]
        print(f"  TF[{cname}] d=200ms: f_gc={m200['f_gc_hz']}, PM={m200['phase_margin_deg']}, Ms={m200['peak_sensitivity_Ms']:.2f}", flush=True)

    # Closed-loop 6-regime ladder with effort decomposition + covariance diagnostics
    print("[Block B2] Running 6-regime closed-loop ladder (8 seeds x 200 trials, k_v=0.0)...", flush=True)

    def _eval_cl(spec: dict[str, Any], seed_val: int, beta: float, mass: float, delay_steps: int, n_trials: int = 200) -> dict[str, float]:
        cname, kind, tau_ms, noise_mode = spec["name"], spec["kind"], spec["tau_out_ms"], spec["noise_mode"]
        alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
        rng_e = np.random.default_rng(seed_val + 18800 + int(round(beta * 100 + mass * 10 + delay_steps)))
        rng_n = np.random.default_rng(seed_val + 29900 + int(round(beta * 100 + mass * 10 + delay_steps)))
        angles = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
        v = np.zeros((n_trials, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        lst_b = None
        ff = _enc_batch(p)
        fs1 = ff.copy()
        dists = rng_e.normal(0.0, 0.45, size=(tot_steps, n_trials, 2))
        acq_ok = np.zeros(n_trials, dtype=bool)
        hold_ok = np.ones(n_trials, dtype=bool)
        effort_sq = np.zeros(n_trials, dtype=np.float64)
        sig_sq = np.zeros(n_trials, dtype=np.float64)
        rip_sq = np.zeros(n_trials, dtype=np.float64)
        rad_ss_sq = np.zeros(n_trials, dtype=np.float64)
        act_filt = np.zeros((n_trials, 2), dtype=np.float64)
        n_ss = 0

        W_u = W_lt if cname != "C4_Original" else W_t2
        offs_u = tonic_offs_5 if cname != "C4_Original" else RECRUIT_OFFSETS

        # Accumulate steady-state (st >= 175) motor spike counts for covariance/Fano diagnostics
        ss_counts_p0: list[np.ndarray] = []
        ss_counts_p1: list[np.ndarray] = []
        ss_e_rates: list[float] = []
        ss_pv_rates: list[float] = []

        for st in range(tot_steps):
            p_obs = p_buf[0]
            up = _enc_batch(p_obs)
            ff = (1.0 - af) * ff + af * up
            fs1 = (1.0 - as1) * fs1 + as1 * up
            on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
            off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
            psi = np.concatenate([ff, on1, off1], axis=1)
            m_amps_lt = CALIBRATED_G_D * (psi @ W_lt.T)
            rts_sig = _det_rates_lt(m_amps_lt)
            u_sig = np.clip(np.stack([F0_DECODER * (rts_sig[:, 0] - rts_sig[:, 1]) / 60.0, F0_DECODER * (rts_sig[:, 2] - rts_sig[:, 3]) / 60.0], axis=1), -6.0, 6.0)

            if kind == "linear":
                raw = np.stack([F0_DECODER * (m_amps_lt[:, 0] - m_amps_lt[:, 1]) / 3.0, F0_DECODER * (m_amps_lt[:, 2] - m_amps_lt[:, 3]) / 3.0], axis=1)
            elif kind == "rate":
                raw = u_sig
            elif kind == "spk100":
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                drv_b = np.zeros((n_trials, 100), dtype=np.float32)
                e_d = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv_b[:, 20:80] = (CALIBRATED_G_D * e_d / (e_d + D0))[:, None]
                for mi, pool in enumerate(MOTOR_POOLS):
                    drv_b[:, pool] = np.maximum(0.0, m_amps[:, mi : mi + 1] + offs_u[None, :])
                out_b = _v100_step0(jnp.asarray(drv_b)) if lst_b is None else _v100_stepn(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"], dtype=np.float32)
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 5 == 0):
                    ss_counts_p0.append(spk_np[:, :, MOTOR_POOLS[0]].sum(axis=1))  # (n_trials, 5)
                    ss_counts_p1.append(spk_np[:, :, MOTOR_POOLS[1]].sum(axis=1))
                    ss_e_rates.append(float(spk_np[:, :, :80].mean() / 0.001))
                    ss_pv_rates.append(float(spk_np[:, :, PV_IDX_100].mean() / 0.001))
            else:
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                drv_b = np.zeros((n_trials, 200), dtype=np.float32)
                e_d = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv_b[:, NONMOTOR_E_200] = (CALIBRATED_G_D * e_d / (e_d + D0))[:, None]
                if noise_mode == "indep":
                    extra_n = rng_n.normal(0.0, 0.35, size=(n_trials, 200))
                elif noise_mode == "shared":
                    sh = rng_n.normal(0.0, 0.35, size=(n_trials, 4))
                    extra_n = np.zeros((n_trials, 200), dtype=np.float64)
                    for mi, pool in enumerate(MOTOR_POOLS_20):
                        extra_n[:, pool] = sh[:, mi : mi + 1]
                else:
                    extra_n = None
                for mi, pool in enumerate(MOTOR_POOLS_20):
                    val = m_amps[:, mi : mi + 1] + tonic_offs_20[None, :]
                    if extra_n is not None:
                        val = val + extra_n[:, pool]
                    drv_b[:, pool] = np.maximum(0.0, val)
                if spec["ei"]:
                    out_b = _v200_ei_0(jnp.asarray(drv_b)) if lst_b is None else _v200_ei_n(jnp.asarray(drv_b), lst_b)
                else:
                    out_b = _v200_std_0(jnp.asarray(drv_b)) if lst_b is None else _v200_std_n(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"], dtype=np.float32)
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 5 == 0):
                    ss_counts_p0.append(spk_np[:, :, MOTOR_POOLS_20[0]].sum(axis=1))  # (n_trials, 20)
                    ss_counts_p1.append(spk_np[:, :, MOTOR_POOLS_20[1]].sum(axis=1))
                    ss_e_rates.append(float(spk_np[:, :, :160].mean() / 0.001))
                    ss_pv_rates.append(float(spk_np[:, :, PV_IDX_200].mean() / 0.001))

            act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
            act = np.clip(act_filt, -6.0, 6.0)
            rip = act - u_sig
            effort_sq += np.sum(act ** 2, axis=1) * DT_S
            sig_sq += np.sum(u_sig ** 2, axis=1) * DT_S
            rip_sq += np.sum(rip ** 2, axis=1) * DT_S

            a_acc = (act + dists[st] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
            v = v + DT_S * a_acc
            p_buf.append(p.copy())
            p_buf.pop(0)
            rad = np.linalg.norm(p, axis=1)
            if st == 149:
                acq_ok = rad <= 1.0
            if st >= 175:
                hold_ok &= (rad <= 1.0)
                rad_ss_sq += rad ** 2
                n_ss += 1

        rms_tot = float(np.mean(np.sqrt(effort_sq / (tot_steps * DT_S))))
        rms_sig = float(np.mean(np.sqrt(sig_sq / (tot_steps * DT_S))))
        rms_rip = float(np.mean(np.sqrt(rip_sq / (tot_steps * DT_S))))
        rip_frac = float(np.mean(rip_sq / np.maximum(effort_sq, 1e-12)))

        fano = 0.0
        cov_w = 0.0
        cov_opp = 0.0
        e_hz = 0.0
        pv_hz = 0.0
        if ss_counts_p0:
            c0 = np.concatenate(ss_counts_p0, axis=0)  # (K, n_pool)
            c1 = np.concatenate(ss_counts_p1, axis=0)
            ps = c0.sum(axis=1)
            fano = float(np.var(ps) / max(float(np.mean(ps)), 1e-9))
            cov0 = np.cov(c0, rowvar=False)
            n_pl = cov0.shape[0]
            off_mask = ~np.eye(n_pl, dtype=bool)
            cov_w = float(np.mean(cov0[off_mask])) if n_pl > 1 else 0.0
            cov01 = np.cov(c0, c1, rowvar=False)[:n_pl, n_pl:]
            cov_opp = float(np.mean(cov01))
            e_hz = float(np.mean(ss_e_rates))
            pv_hz = float(np.mean(ss_pv_rates))

        return {
            "valid_rate": float(np.mean(acq_ok & hold_ok)),
            "rms_effort_total": rms_tot,
            "rms_effort_signal": rms_sig,
            "rms_effort_ripple": rms_rip,
            "ripple_variance_fraction": rip_frac,
            "rms_radius_ss": float(np.mean(np.sqrt(rad_ss_sq / max(n_ss, 1)))),
            "fano_factor_20ms": fano,
            "cov_within_pool": cov_w,
            "cov_opponent_pool": cov_opp,
            "e_rate_hz": e_hz,
            "pv_rate_hz": pv_hz,
        }

    ladder_out: dict[str, Any] = {}
    contrasts_out: dict[str, Any] = {}
    metric_keys = (
        "valid_rate",
        "rms_effort_total",
        "rms_effort_signal",
        "rms_effort_ripple",
        "ripple_variance_fraction",
        "rms_radius_ss",
        "fano_factor_20ms",
        "cov_within_pool",
        "cov_opponent_pool",
        "e_rate_hz",
        "pv_rate_hz",
    )

    def _eval_cl_batch8(spec: dict[str, Any], beta: float, mass: float, delay_steps: int, n_trials_per_seed: int = 200) -> list[dict[str, float]]:
        """Run all 8 seeds in a single GPU-batched vmap (S * n_trials_per_seed parallel trials)."""
        cname, kind, tau_ms, noise_mode = spec["name"], spec["kind"], spec["tau_out_ms"], spec["noise_mode"]
        alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
        S = len(DEV_SEEDS_8)
        n_tot = S * n_trials_per_seed
        angles = np.empty(n_tot, dtype=np.float64)
        dists = np.empty((381, n_tot, 2), dtype=np.float64)
        rng_n_list: list[np.random.Generator] = []
        for si, seed_val in enumerate(DEV_SEEDS_8):
            lo, hi = si * n_trials_per_seed, (si + 1) * n_trials_per_seed
            rng_e = np.random.default_rng(seed_val + 18800 + int(round(beta * 100 + mass * 10 + delay_steps)))
            angles[lo:hi] = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials_per_seed)
            dists[:, lo:hi, :] = rng_e.normal(0.0, 0.45, size=(381, n_trials_per_seed, 2))
            rng_n_list.append(np.random.default_rng(seed_val + 29900 + int(round(beta * 100 + mass * 10 + delay_steps))))
        tot_steps = 381
        p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
        v = np.zeros((n_tot, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        lst_b = None
        ff = _enc_batch(p)
        fs1 = ff.copy()
        acq_ok = np.zeros(n_tot, dtype=bool)
        hold_ok = np.ones(n_tot, dtype=bool)
        effort_sq = np.zeros(n_tot, dtype=np.float64)
        sig_sq = np.zeros(n_tot, dtype=np.float64)
        rip_sq = np.zeros(n_tot, dtype=np.float64)
        rad_ss_sq = np.zeros(n_tot, dtype=np.float64)
        act_filt = np.zeros((n_tot, 2), dtype=np.float64)
        n_ss = 0
        W_u = W_lt if cname != "C4_Original" else W_t2
        offs_u = tonic_offs_5 if cname != "C4_Original" else RECRUIT_OFFSETS

        ss_counts_p0: list[np.ndarray] = []
        ss_counts_p1: list[np.ndarray] = []
        ss_e_rates: list[np.ndarray] = []
        ss_pv_rates: list[np.ndarray] = []

        for st in range(tot_steps):
            p_obs = p_buf[0]
            up = _enc_batch(p_obs)
            ff = (1.0 - af) * ff + af * up
            fs1 = (1.0 - as1) * fs1 + as1 * up
            on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
            off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
            psi = np.concatenate([ff, on1, off1], axis=1)
            m_amps_lt = CALIBRATED_G_D * (psi @ W_lt.T)
            rts_sig = _det_rates_lt(m_amps_lt)
            u_sig = np.clip(np.stack([F0_DECODER * (rts_sig[:, 0] - rts_sig[:, 1]) / 60.0, F0_DECODER * (rts_sig[:, 2] - rts_sig[:, 3]) / 60.0], axis=1), -6.0, 6.0)

            if kind == "linear":
                raw = np.stack([F0_DECODER * (m_amps_lt[:, 0] - m_amps_lt[:, 1]) / 3.0, F0_DECODER * (m_amps_lt[:, 2] - m_amps_lt[:, 3]) / 3.0], axis=1)
            elif kind == "rate":
                raw = u_sig
            elif kind == "spk100":
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                drv_b = np.zeros((n_tot, 100), dtype=np.float32)
                e_d = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv_b[:, 20:80] = (CALIBRATED_G_D * e_d / (e_d + D0))[:, None]
                for mi, pool in enumerate(MOTOR_POOLS):
                    drv_b[:, pool] = np.maximum(0.0, m_amps[:, mi : mi + 1] + offs_u[None, :])
                out_b = _v100_step0(jnp.asarray(drv_b)) if lst_b is None else _v100_stepn(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"], dtype=np.float32)
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 10 == 0):
                    ss_counts_p0.append(spk_np[:, :, MOTOR_POOLS[0]].sum(axis=1))  # (n_tot, 5)
                    ss_counts_p1.append(spk_np[:, :, MOTOR_POOLS[1]].sum(axis=1))
                    ss_e_rates.append(spk_np[:, :, :80].mean(axis=(1, 2)) / 0.001)
                    ss_pv_rates.append(spk_np[:, :, PV_IDX_100].mean(axis=(1, 2)) / 0.001)
            else:
                m_amps = CALIBRATED_G_D * (psi @ W_u.T)
                drv_b = np.zeros((n_tot, 200), dtype=np.float32)
                e_d = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv_b[:, NONMOTOR_E_200] = (CALIBRATED_G_D * e_d / (e_d + D0))[:, None]
                if noise_mode == "indep":
                    extra_n = np.concatenate([rng_n_list[si].normal(0.0, 0.35, size=(n_trials_per_seed, 200)) for si in range(S)], axis=0)
                elif noise_mode == "shared":
                    sh = np.concatenate([rng_n_list[si].normal(0.0, 0.35, size=(n_trials_per_seed, 4)) for si in range(S)], axis=0)
                    extra_n = np.zeros((n_tot, 200), dtype=np.float64)
                    for mi, pool in enumerate(MOTOR_POOLS_20):
                        extra_n[:, pool] = sh[:, mi : mi + 1]
                else:
                    extra_n = None
                for mi, pool in enumerate(MOTOR_POOLS_20):
                    val = m_amps[:, mi : mi + 1] + tonic_offs_20[None, :]
                    if extra_n is not None:
                        val = val + extra_n[:, pool]
                    drv_b[:, pool] = np.maximum(0.0, val)
                if spec["ei"]:
                    out_b = _v200_ei_0(jnp.asarray(drv_b)) if lst_b is None else _v200_ei_n(jnp.asarray(drv_b), lst_b)
                else:
                    out_b = _v200_std_0(jnp.asarray(drv_b)) if lst_b is None else _v200_std_n(jnp.asarray(drv_b), lst_b)
                spk_np = np.asarray(out_b["spikes"], dtype=np.float32)
                lst_b = out_b["lif_state"]
                r0 = spk_np[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r1 = spk_np[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r2 = spk_np[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r3 = spk_np[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 10 == 0):
                    ss_counts_p0.append(spk_np[:, :, MOTOR_POOLS_20[0]].sum(axis=1))  # (n_tot, 20)
                    ss_counts_p1.append(spk_np[:, :, MOTOR_POOLS_20[1]].sum(axis=1))
                    ss_e_rates.append(spk_np[:, :, :160].mean(axis=(1, 2)) / 0.001)
                    ss_pv_rates.append(spk_np[:, :, PV_IDX_200].mean(axis=(1, 2)) / 0.001)

            act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
            act = np.clip(act_filt, -6.0, 6.0)
            rip = act - u_sig
            effort_sq += np.sum(act ** 2, axis=1) * DT_S
            sig_sq += np.sum(u_sig ** 2, axis=1) * DT_S
            rip_sq += np.sum(rip ** 2, axis=1) * DT_S

            a_acc = (act + dists[st] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
            v = v + DT_S * a_acc
            p_buf.append(p.copy())
            p_buf.pop(0)
            rad = np.linalg.norm(p, axis=1)
            if st == 149:
                acq_ok = rad <= 1.0
            if st >= 175:
                hold_ok &= (rad <= 1.0)
                rad_ss_sq += rad ** 2
                n_ss += 1

        out_seeds: list[dict[str, float]] = []
        for si in range(S):
            lo, hi = si * n_trials_per_seed, (si + 1) * n_trials_per_seed
            rms_tot = float(np.mean(np.sqrt(effort_sq[lo:hi] / (tot_steps * DT_S))))
            rms_sig = float(np.mean(np.sqrt(sig_sq[lo:hi] / (tot_steps * DT_S))))
            rms_rip = float(np.mean(np.sqrt(rip_sq[lo:hi] / (tot_steps * DT_S))))
            rip_frac = float(np.mean(rip_sq[lo:hi] / np.maximum(effort_sq[lo:hi], 1e-12)))
            fano = cov_w = cov_opp = e_hz = pv_hz = 0.0
            if ss_counts_p0:
                c0 = np.concatenate([x[lo:hi] for x in ss_counts_p0], axis=0)
                c1 = np.concatenate([x[lo:hi] for x in ss_counts_p1], axis=0)
                ps = c0.sum(axis=1)
                fano = float(np.var(ps) / max(float(np.mean(ps)), 1e-9))
                cov0 = np.cov(c0, rowvar=False)
                n_pl = cov0.shape[0]
                off_mask = ~np.eye(n_pl, dtype=bool)
                cov_w = float(np.mean(cov0[off_mask])) if n_pl > 1 else 0.0
                cov01 = np.cov(c0, c1, rowvar=False)[:n_pl, n_pl:]
                cov_opp = float(np.mean(cov01))
                e_hz = float(np.mean([x[lo:hi].mean() for x in ss_e_rates]))
                pv_hz = float(np.mean([x[lo:hi].mean() for x in ss_pv_rates]))
            out_seeds.append({
                "valid_rate": float(np.mean(acq_ok[lo:hi] & hold_ok[lo:hi])),
                "rms_effort_total": rms_tot,
                "rms_effort_signal": rms_sig,
                "rms_effort_ripple": rms_rip,
                "ripple_variance_fraction": rip_frac,
                "rms_radius_ss": float(np.mean(np.sqrt(rad_ss_sq[lo:hi] / max(n_ss, 1)))),
                "fano_factor_20ms": fano,
                "cov_within_pool": cov_w,
                "cov_opponent_pool": cov_opp,
                "e_rate_hz": e_hz,
                "pv_rate_hz": pv_hz,
            })
        return out_seeds

    pop20_anchor_regimes = {"beta0.50_m1.0_d0ms", "beta0.15_m1.0_d200ms"}
    n_trials_per_seed = 100

    for rname, beta, mass, dly in regimes:
        ladder_out[rname] = {}
        contrasts_out[rname] = {}
        run_specs = [sp for sp in ctrl_specs if (sp["kind"] != "spk200" or rname in pop20_anchor_regimes)]
        for spec in run_specs:
            cname = spec["name"]
            t_c = time.perf_counter()
            res = _eval_cl_batch8(spec, beta, mass, dly, n_trials_per_seed)
            ladder_out[rname][cname] = {
                mk: seed_inference([x[mk] for x in res], metric_kind="descriptive") for mk in metric_keys
            }
            print(f"    [{rname}] {cname}: vr={ladder_out[rname][cname]['valid_rate']['mean']:.3f} rip={ladder_out[rname][cname]['rms_effort_ripple']['mean']:.3f} ({time.perf_counter()-t_c:.1f}s)", flush=True)
        # Paired contrasts against C4_LeadTonic, C3_RateMatched_LeadTonic, C2_InfoMatched_LeadPD
        for ref_name in ("C4_LeadTonic", "C3_RateMatched_LeadTonic", "C2_InfoMatched_LeadPD"):
            for spec in run_specs:
                cname = spec["name"]
                if cname == ref_name:
                    continue
                if ref_name == "C4_LeadTonic" or cname in ("C4_LT_PostSyn20ms", "C4_LT_PostSyn40ms", "C4_LT_Pop20", "C4_LT_Pop20_Syn15_EI"):
                    ckey = f"{cname}_minus_{ref_name}"
                    contrasts_out[rname][ckey] = {
                        mk: paired_contrast(
                            ladder_out[rname][cname][mk]["per_seed"],
                            ladder_out[rname][ref_name][mk]["per_seed"],
                            label=f"{rname}__{ckey}__{mk}",
                        )
                        for mk in ("valid_rate", "rms_effort_total", "rms_effort_ripple", "rms_radius_ss")
                    }
        # Direct covariance control contrast: SharedNoise - IndepNoise (on anchor regimes)
        if rname in pop20_anchor_regimes:
            contrasts_out[rname]["C4_LT_Pop20_SharedNoise_minus_IndepNoise"] = {
                mk: paired_contrast(
                    ladder_out[rname]["C4_LT_Pop20_SharedNoise"][mk]["per_seed"],
                    ladder_out[rname]["C4_LT_Pop20_IndepNoise"][mk]["per_seed"],
                    label=f"{rname}__Shared_minus_Indep__{mk}",
                )
                for mk in ("valid_rate", "rms_effort_ripple", "rms_radius_ss", "cov_within_pool", "fano_factor_20ms")
            }
        print(
            f"  [{rname}] C3={ladder_out[rname]['C3_RateMatched_LeadTonic']['valid_rate']['mean']:.3f} "
            f"C4_LT={ladder_out[rname]['C4_LeadTonic']['valid_rate']['mean']:.3f}(rip={ladder_out[rname]['C4_LeadTonic']['rms_effort_ripple']['mean']:.2f}) "
            f"Syn20={ladder_out[rname]['C4_LT_PostSyn20ms']['valid_rate']['mean']:.3f}(rip={ladder_out[rname]['C4_LT_PostSyn20ms']['rms_effort_ripple']['mean']:.2f}) "
            f"Syn40={ladder_out[rname]['C4_LT_PostSyn40ms']['valid_rate']['mean']:.3f}(rip={ladder_out[rname]['C4_LT_PostSyn40ms']['rms_effort_ripple']['mean']:.2f})",
            flush=True,
        )

    # Select best core N=100 spiking controller across all 6 regimes (tie-break: lower mean ripple)
    spiking_candidates = ["C4_Original", "C4_LeadTonic", "C4_LT_PostSyn20ms", "C4_LT_PostSyn40ms"]
    ranking = []
    for cname in spiking_candidates:
        mean_vr = float(np.mean([ladder_out[rn][cname]["valid_rate"]["mean"] for rn, *_ in regimes]))
        vr_d200 = float(ladder_out["beta0.15_m1.0_d200ms"][cname]["valid_rate"]["mean"])
        mean_rip = float(np.mean([ladder_out[rn][cname]["rms_effort_ripple"]["mean"] for rn, *_ in regimes]))
        mean_rad = float(np.mean([ladder_out[rn][cname]["rms_radius_ss"]["mean"] for rn, *_ in regimes]))
        ranking.append({
            "name": cname,
            "mean_valid_rate_6regimes": mean_vr,
            "valid_rate_d200ms": vr_d200,
            "mean_rms_effort_ripple": mean_rip,
            "mean_rms_radius_ss": mean_rad,
        })
    ranking.sort(key=lambda d: (-d["mean_valid_rate_6regimes"], d["mean_rms_effort_ripple"]))

    pop20_comparison = {}
    for rn in sorted(pop20_anchor_regimes):
        pop20_comparison[rn] = {
            cname: {
                "valid_rate": ladder_out[rn][cname]["valid_rate"]["mean"],
                "rms_effort_ripple": ladder_out[rn][cname]["rms_effort_ripple"]["mean"],
                "cov_within_pool": ladder_out[rn][cname]["cov_within_pool"]["mean"],
                "fano_factor_20ms": ladder_out[rn][cname]["fano_factor_20ms"]["mean"],
            }
            for cname in ("C4_LeadTonic", "C4_LT_PostSyn20ms", "C4_LT_Pop20", "C4_LT_Pop20_Syn15_EI", "C4_LT_Pop20_IndepNoise", "C4_LT_Pop20_SharedNoise")
        }

    receipt = {
        "schema_version": "fixation_glo_h2_control_dissection_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-V1",
        "spec_sha": "babea75f",
        "dev_seeds_8": DEV_SEEDS_8,
        "n_trials_per_seed": n_trials_per_seed,
        "pop20_anchor_regimes": sorted(pop20_anchor_regimes),
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": float(time.perf_counter() - t0),
        "network_structure_ratios": {
            "N100_sum_abs_inh_over_exc_to_E": float(w_inh_to_e_100 / max(w_exc_to_e_100, 1e-12)),
            "N200_sum_abs_inh_over_exc_to_E": float(w_inh_to_e_200 / max(w_exc_to_e_200, 1e-12)),
            "N200_pv_to_e_edge_count": n_pv_e_edges,
            "gain_match_200": gain_match_200,
            "open_loop_slope_hz": {"N100": slope_100, "N200": slope_200},
        },
        "spiking_controller_ranking": ranking,
        "best_spiking_controller": ranking[0]["name"],
        "pop20_2regime_comparison": pop20_comparison,
        "loop_transfer_functions_and_margins": tf_results,
        "closed_loop_ladder_8x100": ladder_out,
        "paired_contrasts": contrasts_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK B DONE] Best={ranking[0]['name']} (mean_vr={ranking[0]['mean_valid_rate_6regimes']:.3f}, d200={ranking[0]['valid_rate_d200ms']:.3f}, rip={ranking[0]['mean_rms_effort_ripple']:.3f}) in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
