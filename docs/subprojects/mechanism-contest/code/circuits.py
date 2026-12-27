"""Hidden circuits of the mechanism contest: many small E-I networks run side by side in jaxfne's AdEx kernel.

One call simulates a batch of circuits as one network without connections between the circuits. Every circuit has its
own weights, adaptation, drive, delay and wiring. The inhibitory time constant is a property of a receptor in the
kernel, so each circuit gets its own inhibitory receptor.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jaxfne.emitters_adex import make_adex_params, simulate_adex

N_E, N_I = 320, 80
N = N_E + N_I
OBS_E, OBS_I = 100, 25  # recorded cells per circuit
P_CONN = 0.2
DT_MS = 0.1
CHUNK_MS = 250.0  # one trial half: current on, or off
TAU_E_MS = 5.0
PARAMS = ("w_ee", "w_ei", "w_ie", "w_ii", "b_pA", "tau_i_ms", "delay_ms", "ext_hz")  # w_ei: E onto I; w_ie: I onto E
MECHANISMS = ("none", "w_ee", "w_ei", "w_ie", "w_ii", "b_pA", "tau_i_ms", "delay_ms")


def wiring(seed: int):
    """Random pairs with probability P_CONN, no self-connection; (pre, post, uniform draw for the delay)."""
    rng = np.random.default_rng([seed, 1])
    mask = rng.random((N, N)) < P_CONN
    np.fill_diagonal(mask, False)
    post, pre = np.nonzero(mask)
    return pre.astype(np.int32), post.astype(np.int32), rng.random(pre.size)


def run_batch(circuits: list[dict], protocol: list[tuple[float, float]], noise_seed: int) -> np.ndarray:
    """Simulate ``circuits`` under ``protocol`` = [(pA into E, pA into I), ...], one entry per 250 ms.

    Each circuit is a dict with the keys of ``PARAMS`` and ``wiring_seed``; an optional ``ext_i_hz`` gives the inhibitory cells a
    background rate of their own. Returns the spike counts of the recorded cells in
    1 ms bins, uint8 ``[circuit, chunk, ms, cell]``; the first OBS_E cells are excitatory.
    """
    n_c = len(circuits)
    pre, post, weight, receptor, delay = [], [], [], [], []
    for c, p in enumerate(circuits):
        a, b, u = wiring(p["wiring_seed"])
        exc_pre, exc_post = a < N_E, b < N_E
        w = np.where(exc_pre, np.where(exc_post, p["w_ee"], p["w_ei"]), np.where(exc_post, p["w_ie"], p["w_ii"]))
        pre.append(a + c * N)
        post.append(b + c * N)
        weight.append(w)
        receptor.append(np.where(exc_pre, 0, 1 + c))
        delay.append(np.maximum(1, np.rint(p["delay_ms"] * (0.5 + u) / DT_MS)))
    labels = (["E"] * N_E + ["PV"] * N_I) * n_c
    params = make_adex_params(labels)
    is_e = np.tile(np.arange(N) < N_E, n_c)
    b_vec = np.where(is_e, np.repeat([p["b_pA"] for p in circuits], N), 0.0)
    params = params._replace(**{f: jnp.asarray(getattr(params, f), jnp.float32) for f in params._fields if f != "labels"})
    params = params._replace(b_pA=jnp.asarray(b_vec, jnp.float32))
    ext_hz = np.where(is_e, np.repeat([p["ext_hz"] for p in circuits], N),
                      np.repeat([p.get("ext_i_hz", p["ext_hz"]) for p in circuits], N)).astype(np.float32)
    n_steps = int(round(CHUNK_MS / DT_MS))
    fixed = dict(
        n_steps=n_steps, dt_ms=DT_MS,
        edge_pre=np.concatenate(pre).astype(np.int32), edge_post=np.concatenate(post).astype(np.int32),
        edge_weight_nS=np.concatenate(weight).astype(np.float32), edge_receptor=np.concatenate(receptor).astype(np.int32),
        edge_delay_steps=np.concatenate(delay).astype(np.int32),
        receptor_reversal_mV=(0.0,) + (-80.0,) * n_c, receptor_tau_ms=(TAU_E_MS,) + tuple(p["tau_i_ms"] for p in circuits),
        decay="exp", extm_targets=np.arange(N * n_c, dtype=np.int32), extm_lambda=ext_hz * DT_MS * 1e-3,
        extm_weight_nS=1.0, extm_receptor=np.zeros(N * n_c, np.int32), extm_delay_steps=np.ones(N * n_c, np.int32),
        extm_entry_sizes=(N * n_c,), return_state=True)
    seen = np.concatenate([np.r_[np.arange(OBS_E), N_E + np.arange(OBS_I)] + c * N for c in range(n_c)])
    per_ms = int(round(1.0 / DT_MS))

    def counts(spikes):
        s = spikes[:, seen].reshape(-1, per_ms, seen.size)
        return s.sum(axis=1).astype(jnp.uint8)

    key = jax.random.PRNGKey(noise_seed)[None]
    first = simulate_adex(params, I_ext_pA=current(protocol[0], is_e), key=key, **fixed)
    # The kernel compares the sizes in the state as Python numbers, so they stay outside the compiled function.
    sizes = {k: v for k, v in first["state"].items() if isinstance(v, int)}
    state = {k: v for k, v in first["state"].items() if k not in sizes}
    out = [counts(first["spikes"])]

    @jax.jit
    def step(state, current_pA):
        r = simulate_adex(params, I_ext_pA=current_pA, key=key, state={**state, **sizes}, **fixed)
        return {k: r["state"][k] for k in state}, counts(r["spikes"])

    for pair in protocol[1:]:
        state, k = step(state, current(pair, is_e))
        out.append(np.asarray(k))
    x = np.stack([np.asarray(k) for k in out])  # chunk, ms, circuit * cell
    return x.reshape(len(protocol), x.shape[1], n_c, -1).transpose(2, 0, 1, 3)


def current(pair, is_e):
    return jnp.asarray(np.where(is_e, pair[0], pair[1]), jnp.float32)
