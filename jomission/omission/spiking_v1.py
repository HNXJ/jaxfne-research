"""Spiking omission circuit, lineage OM-SPK-1 (OPEN-86). Sealed plan: docs/subprojects/omission/SEAL_OM_SPK_1.md.

Poisson afferents (felt force A/B, cue A/B) -> slow synaptic memory -> recurrent LIF E/PV population
-> one plastic linear readout of the predicted force -> boat. Feedback control of the boat is analytic.
No context label, slot index or omission flag reaches the circuit. No empirical omission data are used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.paradigm import omission_protocol as op

ARMS: dict[str, dict[str, float]] = {
    "cue_and_force": {"cue": 1.0, "force": 1.0, "memory": 1.0},
    "force_only": {"cue": 0.0, "force": 1.0, "memory": 1.0},
    "cue_only": {"cue": 1.0, "force": 0.0, "memory": 1.0},
    "cue_and_force_no_memory": {"cue": 1.0, "force": 1.0, "memory": 0.0},
}
N_TRAIN_BLOCKS, N_TEST_BLOCKS = 16, 4


@dataclass(frozen=True)
class SpikingConfig:
    n_e: int = 400
    n_pv: int = 100
    n_aff: int = 100  # per afferent group
    aff_base_hz: float = 5.0
    aff_gain_hz: float = 60.0
    latency_ms: float = 50.0  # felt force and cue, and the error signal of the readout
    taus_s: tuple[float, float, float] = tuple(t * 1031.0 / 600.0 for t in (0.80, 1.60, 2.50))  # type: ignore[assignment]
    tau_ctx_s: float = 12.0
    # LIF constants of jomission.fixation_boat.glo_full288 (mV, ms; conductances relative to leak)
    tau_m_ms: float = 20.0
    e_rest: float = -59.0
    e_inh: float = -80.0
    v_th: float = -50.0
    v_reset: float = -65.0
    ref_ms: float = 2.0
    tau_ampa_ms: float = 5.0
    tau_gaba_ms: float = 5.0
    bg_n: int = 10  # background inputs per cell
    bg_hz: float = 60.0  # each
    bg_g: float = 0.05
    p_conn: float = 0.2
    g_ee: float = 0.004
    g_epv: float = 0.03
    # Set on intact trials with build seed 0, for E 1-20 Hz and PV 10-50 Hz in every arm (first values: 0.06, 0.10, 0.10).
    g_pve: float = 0.16
    enc_bias: float = 0.03
    enc_gain: float = 0.07
    tau_read_ms: float = 30.0
    read_unit_hz: float = 10.0  # a readout trace of 1 means this rate
    eta: float = 0.1  # normalised delta rule, 1/s; at 5.0 each block overwrote the other context
    kp: float = 4.0
    kd: float = 3.0
    beta: float = 0.5


def _bank_lambda(p: op.OmissionProtocol, c: SpikingConfig) -> np.ndarray:
    """Phase bank of ``omission_protocol.phase_bank`` in complex form."""
    w = 2.0 * np.pi / (p.soa_ms / 1000.0)
    a, b, s = (1.0 / t for t in c.taus_s)
    return np.array([-a + 1j * w, -b + 0.5j * w, -s, -s + 0.25j * w])


def evidence(p: op.OmissionProtocol, seq: str, context: str) -> np.ndarray:
    """(trial + ITI, 4): felt force A, B and cue A, B, each scaled to a peak of 1."""
    unit = op.trial_force(op.replace(p, force=True), seq)
    peak = p.impulse * np.pi / (2.0 * p.on_ms / 1000.0)
    f = np.stack([unit @ op.V_FORCE["A"], unit @ op.V_FORCE["B"]], axis=1) / peak
    x = np.hstack([f, op.trial_cue(op.replace(p, cue=True), seq, context)])
    return np.vstack([x, np.zeros((round(p.iti_ms / p.dt_ms), 4))])


def slow_scale(p: op.OmissionProtocol, c: SpikingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of the noise-free slow states over one intact block of each context. Fixed by the
    protocol alone: no seed, no omission, no simulated output."""
    dt = p.dt_ms / 1000.0
    x = np.concatenate([np.tile(evidence(p, ctx, ctx), (p.block_trials, 1)) for ctx in p.contexts])
    dec, dctx = np.exp(_bank_lambda(p, c) * dt), math.exp(-dt / c.tau_ctx_s)
    z, k, out = np.zeros(4, complex), 0.0, np.empty((len(x), 8))
    for i, (a, b) in enumerate(x[:, :2]):
        z, k = dec * z + dt * (a + b), dctx * k + dt * b
        out[i] = [*z.real, z.imag[0], z.imag[1], z.imag[3], k]
    return out.mean(axis=0), out.std(axis=0)


def wire(c: SpikingConfig, seed: int) -> dict[str, jnp.ndarray]:
    """Fixed random weights. Encoders are unit vectors over 8 slow states and 2 cue channels."""
    rng = np.random.default_rng([seed, 2])

    def conn(n_pre: int, n_post: int, g: float) -> np.ndarray:
        return (rng.random((n_pre, n_post)) < c.p_conn) * rng.uniform(0.5, 1.5, (n_pre, n_post)) * g

    enc = rng.normal(size=(c.n_e, 10))
    enc /= np.linalg.norm(enc, axis=1, keepdims=True)
    w = {"enc": enc * math.sqrt(10.0), "ee": conn(c.n_e, c.n_e, c.g_ee), "epv": conn(c.n_e, c.n_pv, c.g_epv),
         "pve": conn(c.n_pv, c.n_e, c.g_pve)}
    return {k: jnp.asarray(v, jnp.float32) for k, v in w.items()}


def initial_state(p: op.OmissionProtocol, c: SpikingConfig) -> dict[str, jnp.ndarray]:
    n, lag = c.n_e + c.n_pv, round(c.latency_ms / p.dt_ms)
    f0 = partial(jnp.zeros, dtype=jnp.float32)
    return {
        "v": jnp.full(n, c.v_reset, jnp.float32), "ref": jnp.zeros(n, jnp.int32), "ga": f0(n), "gi": f0(c.n_e),
        "z": jnp.zeros(4, jnp.complex64), "ctx": f0(()), "r": f0(c.n_e), "x": f0(2), "xv": f0(2),
        "W": f0((2, c.n_e + 1)), "sense": f0((lag, 4)), "err": f0((lag, 2)), "r_hist": f0((lag, c.n_e + 1)),
    }


def _trial(p: op.OmissionProtocol, c: SpikingConfig, w: dict[str, jnp.ndarray], scale: tuple[Any, Any],
           record: bool, arm: dict[str, jnp.ndarray], st: dict[str, jnp.ndarray], xs: tuple[Any, ...]
           ) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    ev, plastic, key = xs
    dt_ms, dt = p.dt_ms, p.dt_ms / 1000.0
    n = c.n_e + c.n_pv
    peak = p.impulse * math.pi / (2.0 * p.on_ms / 1000.0)
    va, vb = (jnp.asarray(op.V_FORCE[k], jnp.float32) for k in "AB")
    dec = jnp.asarray(np.exp(_bank_lambda(p, c) * dt), jnp.complex64)
    mu, sd = (jnp.asarray(s, jnp.float32) for s in scale)
    d_ampa, d_gaba, d_read = (math.exp(-dt_ms / t) for t in (c.tau_ampa_ms, c.tau_gaba_ms, c.tau_read_ms))
    ref_steps = max(1, round(c.ref_ms / dt_ms))
    gate = jnp.stack([arm["force"], arm["force"], arm["cue"], arm["cue"]])
    n_mod = arm["force"] + arm["cue"]
    s4 = jnp.zeros(ev.shape[0]).at[: p.times_ms().size].set(jnp.asarray(p.slot_mask(4), jnp.float32))

    def step(s: dict[str, jnp.ndarray], inp: tuple[Any, ...]) -> tuple[dict[str, jnp.ndarray], Any]:
        x_now, k, in_s4 = inp
        k1, k2 = jax.random.split(k)
        x_now = x_now * gate
        force = peak * (x_now[0] * va + x_now[1] * vb)

        # Afferent spikes after the latency, decoded per group as rate above baseline.
        lam = (c.aff_base_hz + c.aff_gain_hz * s["sense"][0]) * dt * c.n_aff
        count = jax.random.poisson(k1, lam, (4,)).astype(jnp.float32)
        e = (count / (c.n_aff * dt) - c.aff_base_hz) / c.aff_gain_hz * gate
        a, b = (e[0] + e[2]) / n_mod, (e[1] + e[3]) / n_mod
        z = (dec * s["z"] + dt * (a + b)) * arm["memory"]
        ctx = (math.exp(-dt / c.tau_ctx_s) * s["ctx"] + dt * b) * arm["memory"]
        slow = jnp.concatenate([z.real, z.imag[jnp.array([0, 1, 3])], ctx[None]])
        feat = jnp.concatenate([(slow - mu) / sd * arm["memory"], s["sense"][0][2:]])

        # LIF E and PV cells, exact-exponential conductance update.
        drive = jnp.maximum(0.0, c.enc_bias + c.enc_gain * (w["enc"] @ feat))
        bg = c.bg_g * jax.random.poisson(k2, c.bg_n * c.bg_hz * dt, (n,)).astype(jnp.float32)
        ga = s["ga"] * d_ampa + bg
        gi = s["gi"] * d_gaba
        g_exc = ga.at[: c.n_e].add(drive)
        g_inh = jnp.zeros(n).at[: c.n_e].set(gi)
        g_tot = 1.0 + g_exc + g_inh
        v_inf = (c.e_rest + g_inh * c.e_inh) / g_tot  # excitatory reversal 0 mV
        v = v_inf + (s["v"] - v_inf) * jnp.exp(-g_tot * dt_ms / c.tau_m_ms)
        free = s["ref"] == 0
        v = jnp.where(free, v, c.v_reset)
        sp = free & (v >= c.v_th)
        v = jnp.where(sp, c.v_reset, v)
        ref = jnp.where(sp, ref_steps, jnp.maximum(0, s["ref"] - 1))
        sp_f = sp.astype(jnp.float32)
        se, si = sp_f[: c.n_e], sp_f[c.n_e:]
        ga = ga + jnp.concatenate([se @ w["ee"], se @ w["epv"]])
        gi = gi + si @ w["pve"]

        # Readout, command and plant.
        r = d_read * s["r"] + (1.0 - d_read) * se / dt / c.read_unit_hz
        r1 = jnp.append(r, 1.0)
        pred = s["W"] @ r1
        raw = -(c.kp * s["x"] + c.kd * s["xv"]) - pred
        u = jnp.clip(raw, -p.u_max, p.u_max)
        xv = s["xv"] + dt * (-c.beta * s["xv"] + u + force)
        x = s["x"] + dt * xv

        # Delta rule on the felt error, which arrives one latency later with its own presynaptic trace.
        old = s["r_hist"][0]
        W = s["W"] + plastic * c.eta * dt * jnp.outer(s["err"][0], old) / (1.0 + old @ old)
        new = {
            "v": v, "ref": ref, "ga": ga, "gi": gi, "z": z, "ctx": ctx, "r": r, "x": x, "xv": xv, "W": W,
            "sense": jnp.vstack([s["sense"][1:], x_now]), "err": jnp.vstack([s["err"][1:], force - pred]),
            "r_hist": jnp.vstack([s["r_hist"][1:], r1]),
        }
        sat = jnp.any(jnp.abs(raw) > p.u_max).astype(jnp.float32)
        summ = (u * in_s4 * dt, sat * in_s4, se.mean(), si.mean(), jnp.sum((force - pred) ** 2), jnp.sum(force**2),
                ctx * in_s4, jnp.abs(x).max(), pred * in_s4 * dt)
        return new, (summ, (sp, u, pred, force, x) if record else None)

    keys = jax.random.split(key, ev.shape[0])
    st, (summ, rec) = jax.lax.scan(step, st, (ev, keys, s4))
    imp, sat, re_, ri, err, f2, ctx, xm, pr = summ
    n4, e2 = s4.sum(), jnp.stack([err, f2])
    w50 = round(50.0 / dt_ms)

    def peak50(r: jnp.ndarray) -> jnp.ndarray:
        """Highest population rate in any 50 ms window, which a trial mean hides."""
        cs = jnp.cumsum(jnp.pad(r, (1, 0)))
        return (cs[w50:] - cs[:-w50]).max() / (w50 * dt)

    i4, p4 = imp.sum(axis=0), pr.sum(axis=0)
    out = {
        "E": jnp.stack([-va @ i4, -vb @ i4]), "P": jnp.stack([va @ p4, vb @ p4]),  # P: part of E from the prediction
        "sat_slot4": sat.sum() / n4,
        "rate_e_hz": re_.mean() / dt, "rate_pv_hz": ri.mean() / dt,
        "peak_e_hz": peak50(re_), "peak_pv_hz": peak50(ri),
        "err2": err.sum(), "force2": f2.sum(), "err2_slot4": (e2[0] * s4).sum(), "force2_slot4": (e2[1] * s4).sum(),
        "ctx_slot4": ctx.sum() / n4, "max_abs_x": xm.max(),
        "W_norm": jnp.linalg.norm(st["W"]),
    }
    if record:
        out |= dict(zip(("spikes", "u", "pred", "force", "x"), rec))
    return st, out


def run_trials(p: op.OmissionProtocol, c: SpikingConfig, trials: list[tuple[str, str]], plastic: list[bool],
               *, wiring_seed: int, arms: list[str], record: bool = False,
               state: Any = None) -> tuple[Any, dict[str, np.ndarray]]:
    """Run ``(sequence, context)`` trials for each arm in parallel. The context only draws the cue of a
    force-only omission; it never reaches the circuit. Returned arrays have shape (arm, trial, ...)."""
    kinds = list(dict.fromkeys(trials))
    table = jnp.asarray(np.stack([evidence(p, s, k) for s, k in kinds]), jnp.float32)
    which = jnp.asarray([kinds.index(t) for t in trials])
    w, scale = wire(c, wiring_seed), slow_scale(p, c)
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(wiring_seed), 3), len(trials))
    flags = {k: jnp.asarray([ARMS[a][k] for a in arms], jnp.float32) for k in ("cue", "force", "memory")}
    if state is None:
        state = jax.tree_util.tree_map(lambda v: jnp.broadcast_to(v, (len(arms), *v.shape)), initial_state(p, c))

    @jax.jit
    @partial(jax.vmap, in_axes=(0, 0))
    def go(arm: dict[str, jnp.ndarray], st: dict[str, jnp.ndarray]) -> Any:
        def body(s: Any, xs: Any) -> Any:
            i, pl, k = xs
            return _trial(p, c, w, scale, record, arm, s, (table[i], pl, k))
        return jax.lax.scan(body, st, (which, jnp.asarray(plastic, jnp.float32), keys))

    st, out = go(flags, state)
    return st, {k: np.asarray(v) for k, v in out.items()}


def session(p: op.OmissionProtocol, seed: int) -> tuple[list[tuple[str, str]], list[bool], list[str]]:
    """Trials, plasticity flags and phase labels: 16 training blocks, 4 test blocks, 1 random control."""
    blocks = op.generate_blocks(p, N_TRAIN_BLOCKS + N_TEST_BLOCKS, seed=seed)
    trials = [(s, b[0]) for b in blocks for s in b]
    phase = ["train" if i < N_TRAIN_BLOCKS else "test" for i, b in enumerate(blocks) for _ in b]
    control = op.generate_control_block(p, seed=seed)
    trials += [(s, "AAAA") for s in control]  # the label is unused: control omissions remove cue and force
    phase += ["control"] * len(control)
    return trials, [ph == "train" for ph in phase], phase


def summarise(p: op.OmissionProtocol, c: SpikingConfig, seed: int, trials: list[tuple[str, str]], phase: list[str],
              arms: list[str], out: dict[str, np.ndarray]) -> dict[str, Any]:
    ph, seqs, ctx = np.array(phase), np.array([t[0] for t in trials]), np.array([t[1] for t in trials])
    omitted = np.array([s[3] == "O" for s in seqs])
    res: dict[str, Any] = {"seed": seed, "protocol": asdict(p), "config": asdict(c), "arms": {}}
    for i, arm in enumerate(arms):
        E = out["E"][i]
        M = {k: E[(ph == "test") & omitted & (ctx == k)] for k in p.contexts}
        (aa, bb) = (M[k] for k in p.contexts)
        test = ph == "test"

        def left(m: np.ndarray, part: str) -> float | None:
            """Squared error over squared push, summed over the trials ``m``."""
            den = out["force2" + part][i][m].sum()
            return float(out["err2" + part][i][m].sum() / den) if den > 0 else None

        res["arms"][arm] = {
            "M": [aa.mean(axis=0).tolist(), bb.mean(axis=0).tolist()],
            "M_trial_sd": [aa.std(axis=0, ddof=1).tolist(), bb.std(axis=0, ddof=1).tolist()],
            "n_omitted_per_context": [len(aa), len(bb)],
            "prediction_only": prediction_differences(out["P"][i], (ph == "test") & omitted, ctx, p.contexts),
            "d_A": float(aa[:, 0].mean() - bb[:, 0].mean()), "d_B": float(bb[:, 1].mean() - aa[:, 1].mean()),
            "control_E": E[(ph == "control") & omitted].mean(axis=0).tolist(),
            "control_ctx_slot4": out["ctx_slot4"][i][(ph == "control") & omitted].tolist(),
            "rate_e_hz": [float(out["rate_e_hz"][i][test].min()), float(out["rate_e_hz"][i][test].max())],
            "rate_pv_hz": [float(out["rate_pv_hz"][i][test].min()), float(out["rate_pv_hz"][i][test].max())],
            "sat_slot4_mean": float(out["sat_slot4"][i][test].mean()),
            "max_abs_x_test": float(out["max_abs_x"][i][test].max()),
            "intact_residual_by_block": [
                left((np.arange(len(ph)) // p.block_trials == b) & ~omitted, "")
                for b in range(N_TRAIN_BLOCKS + N_TEST_BLOCKS)
            ],
            # Frozen test blocks, intact trials: [whole trial, slot 4] per context.
            "test_residual": {k: [left(test & ~omitted & (ctx == k), part) for part in ("", "_slot4")] for k in p.contexts},
            "peak_50ms_hz": [float(out[k][i][test].max()) for k in ("peak_e_hz", "peak_pv_hz")],
            "W_norm_end_train": float(out["W_norm"][i][ph == "train"][-1]),
            "W_norm_end": float(out["W_norm"][i][-1]),
            "finite": bool(all(np.isfinite(v[i]).all() for v in out.values())),
        }
        res["arms"][arm]["stop"] = stop_rules(arm, res["arms"][arm])
    return res


def prediction_differences(P: np.ndarray, m: np.ndarray, ctx: np.ndarray, contexts: tuple[str, ...]) -> dict[str, Any]:
    """``M`` and its two differences for the predicted force alone, without the feedback left from slots 1-3."""
    a, b = (P[m & (ctx == k)].mean(axis=0) for k in contexts)
    return {"M": [a.tolist(), b.tolist()], "d_A": float(a[0] - b[0]), "d_B": float(b[1] - a[1])}


def stop_rules(arm: str, r: dict[str, Any]) -> list[str]:
    """Names of the sealed stop rules met by one arm; empty means none."""
    hit = []
    if not r["finite"]:
        hit.append("S1 non-finite value")
    if not (0.5 <= r["rate_e_hz"][0] and r["rate_e_hz"][1] <= 30.0 and 5.0 <= r["rate_pv_hz"][0] and r["rate_pv_hz"][1] <= 80.0):
        hit.append("S2 rate outside E 0.5-30 or PV 5-80 Hz")
    if r["sat_slot4_mean"] > 0.05:
        hit.append("S3 command at its bound for over 5% of slot 4")
    if not ARMS[arm]["memory"]:
        sd, n = np.array(r["M_trial_sd"]), r["n_omitted_per_context"]
        se = np.sqrt(sd[0] ** 2 / n[0] + sd[1] ** 2 / n[1])
        if abs(r["d_A"]) > 3.0 * se[0] or abs(r["d_B"]) > 3.0 * se[1]:
            hit.append("S4 context difference without memory")
    elif ARMS[arm]["force"] and not all(v is not None and v < 0.5 for k in r["test_residual"].values() for v in k):
        hit.append("S5 push not learned in a context or in slot 4")
    if r["W_norm_end"] != r["W_norm_end_train"]:
        hit.append("S6 weights moved after training")
    return hit
