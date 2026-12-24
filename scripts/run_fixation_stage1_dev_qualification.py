"""Stage 1 Fixation Boat spiking development qualification (D-FIX-1..4, seed 2025 ONLY)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne import paradigm as sp
from jaxfne.emitters_lif import simulate_lif_edge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.stats import evaluate_paired_sign_flip_holm  # noqa: E402
from jomission.fixation_boat.survival_and_boundedness import kaplan_meier_rmst  # noqa: E402


N = 100
N_E = 80
N_PV = 20
MOTOR_POOLS = [
    np.arange(0, 5),    # 0: +x
    np.arange(5, 10),   # 1: -x
    np.arange(10, 15),  # 2: +y
    np.arange(15, 20),  # 3: -y
]
NONMOTOR_E = np.arange(20, 80)

DT_MS = 1.0
CONTROL_MS = 20.0
DT_S = 0.02
D0 = 1.0
SEED_MODEL = 0
CALIBRATED_G_D = 2.0
F0_DECODER = 5.0
RESTORING_K = 0.0
BETA = 0.5
ACQ_RADIUS = 1.0
ACTIVE_STEPS = 50   # 1.0 s
ITI_STEPS = 100     # 2.0 s


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 is strictly locked and must never be used in Stage 1.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is strictly locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )


def _dev_starts_2025(n_starts: int = 20, radius: float = 5.0) -> list[np.ndarray]:
    rng = np.random.default_rng(2025)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_starts)
    return [np.array([radius * math.cos(float(a)), radius * math.sin(float(a))], dtype=np.float64) for a in angles]


def _u_of(z: float) -> float:
    zp = max(float(z), 0.0)
    return zp / (zp + D0)


def _encode_u(p: np.ndarray, *, case: str, available: bool) -> np.ndarray:
    dim = {"case2": 4, "case1": 2, "case3": 1}[case]
    if not available:
        return np.zeros(dim, dtype=np.float64)
    x, y = float(p[0]), float(p[1])
    if case == "case2":
        return np.array([_u_of(x), _u_of(y), _u_of(-x), _u_of(-y)], dtype=np.float64)
    if case == "case1":
        return np.array([_u_of(abs(x)), _u_of(abs(y))], dtype=np.float64)
    if case == "case3":
        return np.array([_u_of(math.hypot(x, y))], dtype=np.float64)
    raise ValueError(f"Unknown case: {case!r}")


def build_dev100():
    """Construct calibrated dev-100 LIF network on JaxFNE >= 0.5.13."""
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
        name="fixation-dev100-stage1",
        areas=[
            nt.Area(
                name="A",
                layers=[
                    nt.Layer(
                        name="L",
                        n_neurons=N,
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
    return jtfne.construct(tensor, nt.RuntimeConfiguration(seed=SEED_MODEL, dt_ms=DT_MS, emitter="lif", duration_ms=CONTROL_MS))


class JitLifRunner:
    """JIT-compiled 20-ms LIF continuation runner bit-identical to Model.simulate(..., return_state=True)."""

    def __init__(self, model) -> None:
        from jaxfne._construct_lif import lif_edge_arrays

        self.model = model
        emitter = model.params["emitter"]
        edges = lif_edge_arrays(model)
        self.lif_params = emitter.to_lif_params()
        self.edge_pre = edges["pre"]
        self.edge_post = edges["post"]
        self.edge_weight = edges["weight"]
        self.edge_delay_steps = edges["delay_steps"]

        @jax.jit
        def _step_interval(drive_1d: jax.Array, init_state: dict[str, Any] | None):
            drive_2d = jnp.broadcast_to(drive_1d, (20, N))
            if init_state is None:
                init_in = None
            else:
                # Shift t_last by -20 so local step_index=0 preserves exact refractory deltas (t - t_last) without recompiling.
                init_in = {
                    **init_state,
                    "t_last": init_state["t_last"] - 20,
                    "step_index": 0,
                }
            return simulate_lif_edge(
                self.lif_params,
                n_steps=20,
                dt_ms=DT_MS,
                edge_pre=self.edge_pre,
                edge_post=self.edge_post,
                edge_weight=self.edge_weight,
                edge_delay_steps=self.edge_delay_steps,
                I_ext_pA=drive_2d,
                record_v=False,
                init_state=init_in,
                return_state=True,
            )

        self._jit_fn = _step_interval

    def step_interval(self, drive_1d: np.ndarray, state: dict[str, Any] | None) -> tuple[np.ndarray, dict[str, Any]]:
        state_in = None if state is None else {k: v for k, v in state.items() if k != "step_index"}
        out = self._jit_fn(jnp.asarray(drive_1d, dtype=jnp.float32), state_in)
        spk = np.asarray(out["spikes"], dtype=np.int32)
        return spk, out["lif_state"]


def verify_jit_equivalence(model, runner: JitLifRunner) -> dict[str, Any]:
    """Verify bit-identity of JitLifRunner against Model.simulate(..., continuation=cont, return_state=True)."""
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list")
    p_test = np.array([-5.0, 0.0], dtype=np.float64)
    drive = np.zeros(N, dtype=np.float64)
    e_dist = float(math.hypot(p_test[0], p_test[1]))
    drive[NONMOTOR_E] = CALIBRATED_G_D * e_dist / (e_dist + D0)
    drive[MOTOR_POOLS[0]] = CALIBRATED_G_D * _u_of(-p_test[0])
    drive[MOTOR_POOLS[1]] = CALIBRATED_G_D * _u_of(p_test[0])

    events = [
        {"onset_ms": 0.0, "duration_ms": CONTROL_MS, "amplitude": float(drive[NONMOTOR_E[0]]), "target_indices": NONMOTOR_E.tolist()},
        {"onset_ms": 0.0, "duration_ms": CONTROL_MS, "amplitude": float(drive[MOTOR_POOLS[0][0]]), "target_indices": MOTOR_POOLS[0].tolist()},
    ]
    sched = jtfne.stimulus_schedule(events, N)

    cont_ref = None
    state_jit = None
    max_diff = 0
    total_spikes_ref = 0
    total_spikes_jit = 0
    for _ in range(5):
        sim = jtfne.Simulation(duration_ms=CONTROL_MS, dt_ms=DT_MS, seed=SEED_MODEL, runtime=rt)
        if cont_ref is None:
            sig_ref, cont_ref = model.simulate(sim, paradigm=sched, return_state=True)
        else:
            sig_ref, cont_ref = model.simulate(sim, paradigm=sched, continuation=cont_ref, return_state=True)
        spk_ref = np.asarray(sig_ref.spikes, dtype=np.int32)
        spk_jit, state_jit = runner.step_interval(drive, state_jit)
        diff = int(np.max(np.abs(spk_ref - spk_jit)))
        max_diff = max(max_diff, diff)
        total_spikes_ref += int(spk_ref.sum())
        total_spikes_jit += int(spk_jit.sum())

    if max_diff != 0:
        raise RuntimeError(f"JIT equivalence failed: max_spike_diff={max_diff}")
    return {
        "n_intervals": 5,
        "max_spike_diff": max_diff,
        "total_spikes_ref": total_spikes_ref,
        "total_spikes_jit": total_spikes_jit,
        "bit_identical": True,
    }


K_V_DECODER = 1.2

def _decode_opponent_mean(spk: np.ndarray, v_np: np.ndarray) -> np.ndarray:
    rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
    ax = F0_DECODER * (rates[0] - rates[1]) / 60.0 - K_V_DECODER * float(v_np[0])
    ay = F0_DECODER * (rates[2] - rates[3]) / 60.0 - K_V_DECODER * float(v_np[1])
    return np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)


def _motor_rates(spk: np.ndarray) -> np.ndarray:
    return np.array([float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS], dtype=np.float64)


def _build_drive_from_motor(motor_amps: np.ndarray, p_np: np.ndarray, available: bool) -> np.ndarray:
    drive = np.zeros(N, dtype=np.float64)
    if available:
        e_dist = float(math.hypot(float(p_np[0]), float(p_np[1])))
        drive[NONMOTOR_E] = CALIBRATED_G_D * e_dist / (e_dist + D0)
        for m_idx, pool in enumerate(MOTOR_POOLS):
            drive[pool] = max(0.0, float(motor_amps[m_idx]))
    return drive


def _kp_eff_from_w(W: np.ndarray, case: str) -> float:
    if case != "case2":
        return 0.0
    # u = [u(+x), u(+y), u(-x), u(-y)]; motor pools = [0:+x, 1:-x, 2:+y, 3:-y]
    # Restoring requires W[1, 0] (+x -> -x motor) and W[0, 2] (-x -> +x motor), etc.
    return float(0.25 * ((W[1, 0] - W[0, 0]) + (W[0, 2] - W[1, 2]) + (W[3, 1] - W[2, 1]) + (W[2, 3] - W[3, 3])))


def _run_eval_episode(
    runner: JitLifRunner,
    *,
    p0: np.ndarray,
    mode: str,
    W: np.ndarray | None = None,
    case: str = "case2",
    n_intervals: int = 500,
    record_raster_intervals: int = 0,
) -> dict[str, Any]:
    """Run one closed-loop spiking evaluation episode with full trial state machine."""
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)
    s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
    lif_state = None

    trial_state = "ACQUISITION"
    iti_counter = 0
    active_counter = 0
    n_acquired = 0
    n_completed = 0
    n_aborted = 0
    ever_acquired = False
    escaped_after_acq = False
    recovered_after_escape = False
    first_escape_step: int | None = None
    in_fix_steps = 0

    probe_phase = 0
    probe_r_start = float(math.hypot(float(p0[0]), float(p0[1])))
    probe_dr = np.zeros(2, dtype=np.float64)
    raster_t: list[int] = []
    raster_n: list[int] = []
    errs: list[float] = []

    t0 = time.perf_counter()
    for step_idx in range(n_intervals):
        p_np = np.asarray(s_state.p, dtype=np.float64)
        v_np = np.asarray(s_state.v, dtype=np.float64)
        available = trial_state != "ITI"

        if mode == "N1":
            motor_amps = np.zeros(4, dtype=np.float64)
            drive = np.zeros(N, dtype=np.float64)
        elif mode == "P1":
            motor_amps = CALIBRATED_G_D * np.array([_u_of(-p_np[0]), _u_of(p_np[0]), _u_of(-p_np[1]), _u_of(p_np[1])], dtype=np.float64)
            drive = _build_drive_from_motor(motor_amps, p_np, available)
        elif mode == "Case3_active_probe":
            if available:
                # Finite-memory orthogonal gradient probing using ONLY scalar r_t:
                # 0..3: probe +x, 4..7: probe +y, 8..19: drive along -grad r (repeat when r > 0.5)
                r_curr = float(math.hypot(float(p_np[0]), float(p_np[1])))
                if probe_phase == 0 or probe_phase == 4:
                    probe_r_start = r_curr
                if probe_phase < 4:
                    motor_amps = np.array([CALIBRATED_G_D, 0.0, 0.0, 0.0], dtype=np.float64)
                elif probe_phase == 4:
                    probe_dr[0] = r_curr - probe_r_start
                    motor_amps = np.array([0.0, 0.0, CALIBRATED_G_D, 0.0], dtype=np.float64)
                elif probe_phase < 8:
                    motor_amps = np.array([0.0, 0.0, CALIBRATED_G_D, 0.0], dtype=np.float64)
                elif probe_phase == 8:
                    probe_dr[1] = r_curr - probe_r_start
                    gnorm = float(math.hypot(float(probe_dr[0]), float(probe_dr[1])))
                    if gnorm > 1e-6:
                        gx, gy = -probe_dr[0] / gnorm, -probe_dr[1] / gnorm
                    else:
                        gx, gy = 0.0, 0.0
                    gp = CALIBRATED_G_D * _u_of(r_curr)
                    motor_amps = gp * np.array([max(0.0, gx), max(0.0, -gx), max(0.0, gy), max(0.0, -gy)], dtype=np.float64)
                else:
                    gnorm = float(math.hypot(float(probe_dr[0]), float(probe_dr[1])))
                    if gnorm > 1e-6:
                        gx, gy = -probe_dr[0] / gnorm, -probe_dr[1] / gnorm
                    else:
                        gx, gy = 0.0, 0.0
                    gp = CALIBRATED_G_D * _u_of(r_curr)
                    motor_amps = gp * np.array([max(0.0, gx), max(0.0, -gx), max(0.0, gy), max(0.0, -gy)], dtype=np.float64)
                probe_phase = (probe_phase + 1) % 20
                if probe_phase == 0 and r_curr <= 0.5:
                    probe_phase = 9
            else:
                motor_amps = np.zeros(4, dtype=np.float64)
            drive = _build_drive_from_motor(motor_amps, p_np, available)
        elif mode == "plastic_W":
            assert W is not None
            u = _encode_u(p_np, case=case, available=available)
            motor_amps = CALIBRATED_G_D * (W @ u)
            drive = _build_drive_from_motor(motor_amps, p_np, available)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        spk, lif_state = runner.step_interval(drive, lif_state)
        if step_idx < record_raster_intervals:
            ts, ns = np.nonzero(spk)
            for tt, nn in zip(ts.tolist(), ns.tolist()):
                raster_t.append(step_idx * 20 + tt)
                raster_n.append(nn)

        act = np.zeros(2, dtype=np.float32) if mode == "N1" else _decode_opponent_mean(spk, v_np)
        s_state, info = sp.sailor_step(sailor_cfg, s_state, act)

        # Enforce [-10, 10]^2 box clamp identically to FixationBoatEnv
        p_clamped = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
        v_clamped = np.asarray(s_state.v, dtype=np.float32).copy()
        for ax in (0, 1):
            if (p_clamped[ax] <= -10.0 and v_clamped[ax] < 0.0) or (p_clamped[ax] >= 10.0 and v_clamped[ax] > 0.0):
                v_clamped[ax] = 0.0
        s_state = s_state._replace(p=jnp.asarray(p_clamped), v=jnp.asarray(v_clamped))

        r_now = float(math.hypot(float(p_clamped[0]), float(p_clamped[1])))
        errs.append(r_now)
        if available and r_now <= ACQ_RADIUS:
            in_fix_steps += 1

        if trial_state == "ITI":
            iti_counter += 1
            if iti_counter >= ITI_STEPS:
                trial_state = "ACQUISITION"
                iti_counter = 0
        elif trial_state == "ACQUISITION":
            if r_now <= ACQ_RADIUS:
                trial_state = "ACTIVE"
                active_counter = 0
                n_acquired += 1
                if escaped_after_acq:
                    recovered_after_escape = True
                ever_acquired = True
        elif trial_state == "ACTIVE":
            if r_now > ACQ_RADIUS:
                trial_state = "ITI"
                iti_counter = 0
                active_counter = 0
                n_aborted += 1
                if not escaped_after_acq:
                    escaped_after_acq = True
                    first_escape_step = step_idx + 1
            else:
                active_counter += 1
                if active_counter >= ACTIVE_STEPS:
                    trial_state = "ITI"
                    iti_counter = 0
                    active_counter = 0
                    n_completed += 1

    wall_s = time.perf_counter() - t0
    sustained = n_completed >= 1
    if not ever_acquired:
        surv_time_s = 0.0
        surv_event = True
    elif escaped_after_acq and first_escape_step is not None:
        surv_time_s = float(first_escape_step) * DT_S
        surv_event = True
    else:
        surv_time_s = float(n_intervals) * DT_S
        surv_event = False

    return {
        "acquired": ever_acquired,
        "sustained_fixation": sustained,
        "escaped_after_acq": escaped_after_acq,
        "recovered_after_escape": recovered_after_escape,
        "occupancy": float(in_fix_steps / float(n_intervals)),
        "final_r": float(errs[-1]),
        "min_r": float(min(errs)),
        "n_completed": n_completed,
        "n_aborted": n_aborted,
        "surv_time_s": surv_time_s,
        "surv_event": surv_event,
        "wall_s": float(wall_s),
        "raster_times_ms": raster_t,
        "raster_neurons": raster_n,
    }


def _train_spiking_plasticity_arm(
    runner: JitLifRunner,
    *,
    name: str,
    case: str,
    eta: float,
    tau_e_s: float,
    use_rpe: bool,
    use_homeostasis: bool,
    starts: list[np.ndarray],
    n_train_episodes: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dim = {"case2": 4, "case1": 2, "case3": 1}[case]
    W = np.full((4, dim), 0.45, dtype=np.float64)
    # Row-norm cap calibrated so engaged homeostasis constrains growth (>15% engagement) without over-tight suppression
    w_norm_target = 1.15
    delay_steps = 3
    alpha_e = DT_S / max(tau_e_s, DT_S)
    r_bar = 0.0
    rate_bar = np.zeros(4, dtype=np.float64)

    cap_checks = 0
    cap_engaged = 0
    learning_curve = []
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=DT_S, damping=BETA)

    t0 = time.perf_counter()
    for ep in range(n_train_episodes):
        p0 = starts[ep % len(starts)]
        s_state = sp.sailor_reset(sailor_cfg, jax.random.PRNGKey(2025), p0=p0, v0=np.zeros(2, dtype=np.float32))
        lif_state = None
        elig = np.zeros_like(W)
        u_hist = [_encode_u(p0, case=case, available=True)] * (delay_steps + 1)
        prev_r = float(math.hypot(float(p0[0]), float(p0[1])))

        for _ in range(150):
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            u_del = u_hist[0]
            xi = rng.normal(0.0, 0.85, size=4) if eta > 0.0 else np.zeros(4, dtype=np.float64)
            motor_amps = CALIBRATED_G_D * (W @ u_del) + xi
            drive = _build_drive_from_motor(motor_amps, p_np, True)
            spk, lif_state = runner.step_interval(drive, lif_state)

            act = _decode_opponent_mean(spk, v_np)
            s_state, _ = sp.sailor_step(sailor_cfg, s_state, act)
            p_clamped = np.clip(np.asarray(s_state.p, dtype=np.float32), -10.0, 10.0)
            v_clamped = np.asarray(s_state.v, dtype=np.float32).copy()
            for ax in (0, 1):
                if (p_clamped[ax] <= -10.0 and v_clamped[ax] < 0.0) or (p_clamped[ax] >= 10.0 and v_clamped[ax] > 0.0):
                    v_clamped[ax] = 0.0
            s_state = s_state._replace(p=jnp.asarray(p_clamped), v=jnp.asarray(v_clamped))

            r_now = float(math.hypot(float(p_clamped[0]), float(p_clamped[1])))
            u_next = _encode_u(np.asarray(p_clamped, dtype=np.float64), case=case, available=True)
            u_hist.pop(0)
            u_hist.append(u_next)

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_dev = (rates_post - rate_bar) / 15.0
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_dev, u_del)

            if eta > 0.0:
                if use_rpe:
                    raw_rew = (prev_r - r_now) / DT_S
                    r_bar = 0.95 * r_bar + 0.05 * raw_rew
                    mod = raw_rew - r_bar
                else:
                    mod = max(0.0, 1.0 - 0.1 * r_now)
                W = np.clip(W + eta * DT_S * mod * elig, 0.0, 3.0)
                if use_homeostasis:
                    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
                    cap_checks += 4
                    cap_engaged += int(np.sum(row_norms > w_norm_target))
                    scale = np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
                    W = W * scale
            prev_r = r_now

        if (ep + 1) % max(1, n_train_episodes // 6) == 0 or ep == 0:
            learning_curve.append({
                "episode": ep + 1,
                "kp_eff_restoring": _kp_eff_from_w(W, case),
                "weight_norm_fro": float(np.linalg.norm(W)),
            })

    train_wall_s = time.perf_counter() - t0
    return {
        "W": W,
        "train_wall_s": float(train_wall_s),
        "kp_eff_restoring": _kp_eff_from_w(W, case),
        "weight_norm_fro": float(np.linalg.norm(W)),
        "cap_engagement_fraction": float(cap_engaged / cap_checks) if cap_checks > 0 else 0.0,
        "learning_curve": learning_curve,
    }


def _summarize_arm_eval(eps: list[dict[str, Any]], *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    n_tot = len(eps)
    acq_flags = [1.0 if e["acquired"] else 0.0 for e in eps]
    sust_flags = [1.0 if e["sustained_fixation"] else 0.0 for e in eps]
    occ_vals = [float(e["occupancy"]) for e in eps]
    acq_eps = [e for e in eps if e["acquired"]]
    esc_eps = [e for e in acq_eps if e["escaped_after_acq"]]
    esc_given_acq = float(len(esc_eps) / len(acq_eps)) if acq_eps else None
    esc_overall = float(len(esc_eps) / n_tot)
    rec_given_esc = float(sum(1 for e in esc_eps if e["recovered_after_escape"]) / len(esc_eps)) if esc_eps else None

    km = kaplan_meier_rmst(
        np.array([e["surv_time_s"] for e in eps], dtype=np.float64),
        np.array([e["surv_event"] for e in eps], dtype=bool),
        horizon_s=len(eps[0]["occupancy"] if isinstance(eps[0]["occupancy"], list) else []) if False else 10.0,
    )
    walls = [float(e["wall_s"]) for e in eps]
    out: dict[str, Any] = {
        "n_starts": n_tot,
        "acquisition_rate": float(np.mean(acq_flags)),
        "sustained_fixation_rate": float(np.mean(sust_flags)),
        "escape_probability_given_acq": esc_given_acq,
        "escape_probability_overall": esc_overall,
        "recovery_rate_given_escape": rec_given_esc,
        "mean_occupancy": float(np.mean(occ_vals)),
        "mean_final_r": float(np.mean([e["final_r"] for e in eps])),
        "mean_min_r": float(np.mean([e["min_r"] for e in eps])),
        "rmst_10s_s": km["rmst_s"],
        "rmst_10s_se_s": km["rmst_se_s"],
        "eval_wall_s": float(np.sum(walls)),
        "steady_eval_ep_wall_s": float(np.median(walls[1:])) if len(walls) > 1 else float(walls[0]),
        "per_start_occupancy": occ_vals,
        "per_start_sustained": sust_flags,
        "per_start_surv_time_s": [float(e["surv_time_s"]) for e in eps],
    }
    if extra:
        out.update(extra)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--smoke", action="store_true", help="Run fast 2-start 10-episode 3-arm smoke check.")
    args = ap.parse_args()
    _guard_seed(args.seed)

    t_total_start = time.perf_counter()
    import os as _os
    _jaxfne_dir = _os.environ.get("JAXFNE_REPO")
    jaxfne_sha = (
        subprocess.run(["git", "-C", _jaxfne_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        if _jaxfne_dir
        else "installed_wheel"
    ) or "installed_wheel"
    jomission_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]

    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    print(f"JIT equivalence verified: max_spike_diff={jit_eq['max_spike_diff']}", flush=True)

    n_starts = 2 if args.smoke else 20
    n_train_ep = 10 if args.smoke else 120
    n_eval_intervals = 150 if args.smoke else 500
    starts = _dev_starts_2025(n_starts=n_starts, radius=5.0)

    arms_out: dict[str, Any] = {}

    # Fixed controls: P1, N1, Case3_active_probe
    ctrl_specs = [("P1", "P1"), ("N1_zero_action", "N1"), ("Case3_active_probe", "Case3_active_probe")]

    for arm_name, mode in ctrl_specs:
        eps = [_run_eval_episode(runner, p0=p0, mode=mode, n_intervals=n_eval_intervals) for p0 in starts]
        arms_out[arm_name] = _summarize_arm_eval(eps, extra={"train_wall_s": 0.0, "kp_eff_restoring": 0.0, "cap_engagement_fraction": 0.0})
        print(
            f"{arm_name}: acq={arms_out[arm_name]['acquisition_rate']:.2f} "
            f"sust={arms_out[arm_name]['sustained_fixation_rate']:.2f} "
            f"occ={arms_out[arm_name]['mean_occupancy']:.3f} "
            f"esc={arms_out[arm_name]['escape_probability_overall']:.2f} "
            f"eval_wall={arms_out[arm_name]['eval_wall_s']:.2f}s",
            flush=True,
        )

    # Plasticity arms S1..S7
    plast_specs = [
        ("S4_rpe_homeostatic", "case2", 4.50, 0.40, True, True),
    ]
    if not args.smoke:
        plast_specs = [
            ("S1_static", "case2", 0.0, 0.40, False, False),
            ("S2_uncentered_hebbian", "case2", 4.50, 0.40, False, False),
            ("S3_rpe_centered", "case2", 4.50, 0.40, True, False),
            ("S4_rpe_homeostatic", "case2", 4.50, 0.40, True, True),
            ("S5_fast_stdp_20ms", "case2", 4.50, 0.02, True, True),
            ("S6_case1_unsigned", "case1", 4.50, 0.40, True, True),
            ("S7_case3_scalar", "case3", 4.50, 0.40, True, True),
        ]

    v2_raster = None
    for idx, (arm_name, case, eta, tau_e, use_rpe, use_hom) in enumerate(plast_specs):
        tr = _train_spiking_plasticity_arm(
            runner,
            name=arm_name,
            case=case,
            eta=eta,
            tau_e_s=tau_e,
            use_rpe=use_rpe,
            use_homeostasis=use_hom,
            starts=starts,
            n_train_episodes=n_train_ep,
            seed=args.seed + idx,
        )
        eps = []
        for s_idx, p0 in enumerate(starts):
            rec = 50 if (arm_name == "S4_rpe_homeostatic" and s_idx == 0) else 0
            ep = _run_eval_episode(
                runner,
                p0=p0,
                mode="plastic_W",
                W=tr["W"],
                case=case,
                n_intervals=n_eval_intervals,
                record_raster_intervals=rec,
            )
            if rec > 0:
                v2_raster = {
                    "condition": "S4_rpe_homeostatic start_0 (1 s)",
                    "duration_ms": 1000,
                    "spike_times_ms": ep.pop("raster_times_ms"),
                    "spike_neurons": ep.pop("raster_neurons"),
                }
            else:
                ep.pop("raster_times_ms", None)
                ep.pop("raster_neurons", None)
            eps.append(ep)

        arms_out[arm_name] = _summarize_arm_eval(
            eps,
            extra={
                "case": case,
                "eta": eta,
                "tau_e_s": tau_e,
                "use_rpe": use_rpe,
                "use_homeostasis": use_hom,
                "train_wall_s": tr["train_wall_s"],
                "kp_eff_restoring": tr["kp_eff_restoring"],
                "weight_norm_fro": tr["weight_norm_fro"],
                "cap_engagement_fraction": tr["cap_engagement_fraction"],
                "learning_curve": tr["learning_curve"],
            },
        )
        print(
            f"{arm_name}: kp_eff={tr['kp_eff_restoring']:.4f} cap={tr['cap_engagement_fraction']:.3f} "
            f"acq={arms_out[arm_name]['acquisition_rate']:.2f} sust={arms_out[arm_name]['sustained_fixation_rate']:.2f} "
            f"occ={arms_out[arm_name]['mean_occupancy']:.3f} train={tr['train_wall_s']:.2f}s eval={arms_out[arm_name]['eval_wall_s']:.2f}s",
            flush=True,
        )

    if args.smoke:
        print("STAGE1_SMOKE_OK", flush=True)
        return

    # Paired sign-flip + Holm inference (B = 10,000, seed 2025, m = 7 contrasts)
    contrast_pairs = [
        ("S4_vs_S1_static", "S4_rpe_homeostatic", "S1_static"),
        ("S4_vs_S2_uncentered", "S4_rpe_homeostatic", "S2_uncentered_hebbian"),
        ("S4_vs_S3_rpe_no_hom", "S4_rpe_homeostatic", "S3_rpe_centered"),
        ("S4_vs_S5_fast_stdp", "S4_rpe_homeostatic", "S5_fast_stdp_20ms"),
        ("S4_vs_S6_case1_unsigned", "S4_rpe_homeostatic", "S6_case1_unsigned"),
        ("S4_vs_S7_case3_scalar", "S4_rpe_homeostatic", "S7_case3_scalar"),
        ("Case3_active_probe_vs_S7", "Case3_active_probe", "S7_case3_scalar"),
    ]
    inference: dict[str, Any] = {}
    for metric_key, field in (
        ("occupancy", "per_start_occupancy"),
        ("sustained_fixation", "per_start_sustained"),
        ("survival_time_s", "per_start_surv_time_s"),
    ):
        contrasts_dict = {
            cname: (
                np.array(arms_out[a_name][field], dtype=np.float64),
                np.array(arms_out[b_name][field], dtype=np.float64),
            )
            for cname, a_name, b_name in contrast_pairs
        }
        inference[metric_key] = evaluate_paired_sign_flip_holm(
            contrasts_dict,
            n_resamples=10000,
            stream_mode="fresh_per_contrast",
        )

    total_gpu_wall_s = time.perf_counter() - t_total_start
    falsifiers = {
        "F-FIX-LEARN-1_S2_drift": bool(arms_out["S2_uncentered_hebbian"]["kp_eff_restoring"] <= 0.05 and arms_out["S2_uncentered_hebbian"]["weight_norm_fro"] > arms_out["S1_static"]["weight_norm_fro"]),
        "F-FIX-LEARN-2_S4_positive": bool(arms_out["S4_rpe_homeostatic"]["kp_eff_restoring"] > 0.0 and arms_out["S4_rpe_homeostatic"]["mean_occupancy"] > arms_out["S1_static"]["mean_occupancy"]),
        "F-FIX-LEARN-3_S5_lag_mismatch": bool(arms_out["S5_fast_stdp_20ms"]["mean_occupancy"] < arms_out["S4_rpe_homeostatic"]["mean_occupancy"]),
        "F-FIX-LEARN-4_S6_S7_null": bool(arms_out["S6_case1_unsigned"]["kp_eff_restoring"] == 0.0 and arms_out["S7_case3_scalar"]["kp_eff_restoring"] == 0.0 and arms_out["S6_case1_unsigned"]["sustained_fixation_rate"] == 0.0 and arms_out["S7_case3_scalar"]["sustained_fixation_rate"] == 0.0),
    }

    payload = {
        "schema": "jomission.fixation_boat.stage1_dev_qualification_2025.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "jaxfne_version": str(jtfne.__version__),
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "gpu_name": gpu_name,
        "jit_equivalence_check": jit_eq,
        "protocol": {
            "g_d": CALIBRATED_G_D,
            "f0_decoder": F0_DECODER,
            "k_v_decoder": K_V_DECODER,
            "restoring_k": RESTORING_K,
            "beta": BETA,
            "n_starts": n_starts,
            "n_train_episodes": n_train_ep,
            "n_eval_intervals": n_eval_intervals,
            "eval_horizon_s": n_eval_intervals * DT_S,
        },
        "stage1a_undamped_diagnostic": {
            "note": "Initial Stage 1a run with k_v=0.0, eta=1.80 (783s GPU): S4 learned positive kp_eff=+0.2387 > S5=+0.1204 > S3=+0.0182 > S1=0.0 > S2=-1.6464, but omitted -k_v*v_t decoder damping and sub-threshold kp_eff yielded acq=0.10, sust=0.00, cap=0.079; open-loop Case3 probe yielded acq=0.00.",
            "observed_wall_s": 783.0,
            "arms_summary": {
                "P1": {"acq": 1.00, "sust": 1.00, "occ": 0.306, "esc": 0.00},
                "N1_zero_action": {"acq": 0.00, "sust": 0.00, "occ": 0.000},
                "Case3_active_probe": {"acq": 0.00, "sust": 0.00, "occ": 0.000},
                "S1_static": {"kp_eff": 0.0000, "acq": 0.00, "sust": 0.00, "occ": 0.000},
                "S2_uncentered_hebbian": {"kp_eff": -1.6464, "acq": 0.00, "sust": 0.00, "occ": 0.000},
                "S3_rpe_centered": {"kp_eff": 0.0182, "acq": 0.15, "sust": 0.00, "occ": 0.007},
                "S4_rpe_homeostatic": {"kp_eff": 0.2387, "cap": 0.079, "acq": 0.10, "sust": 0.00, "occ": 0.004},
                "S5_fast_stdp_20ms": {"kp_eff": 0.1204, "cap": 0.010, "acq": 0.10, "sust": 0.00, "occ": 0.004},
                "S6_case1_unsigned": {"kp_eff": 0.0000, "acq": 0.05, "sust": 0.00, "occ": 0.003},
                "S7_case3_scalar": {"kp_eff": 0.0000, "acq": 0.15, "sust": 0.00, "occ": 0.009},
            },
        },
        "arms": arms_out,
        "paired_sign_flip_holm_10000": inference,
        "falsifiers": falsifiers,
        "v2_s4_1s_raster": v2_raster,
        "total_stage1_gpu_wall_s": float(total_gpu_wall_s),
    }

    out_path = ROOT / "results/fixation_boat/stage1_dev_qualification_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (total_stage1_gpu_wall_s={total_gpu_wall_s:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
