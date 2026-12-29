"""Lineage OM-SPK-2 (OPEN-86): the OM-SPK-1 circuit with a falling learning rate, and a control that learns the two
contexts mixed. Plan: docs/subprojects/omission/PLAN_OM_SPK_2.md.

Both learning orders share wiring, noise, omission places and the test trials; only the order of the fourth events
during learning differs. No empirical omission data are used.
"""
from __future__ import annotations

from functools import partial
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

from jomission.omission import spiking_v1 as m
from jomission.paradigm import omission_protocol as op

CONDITIONS: dict[str, tuple[str, str]] = {  # name: (learning order, arm of OM-SPK-1)
    "blocks/force_only": ("blocks", "force_only"),
    "mixed/force_only": ("mixed", "force_only"),
    "blocks/cue_and_force": ("blocks", "cue_and_force"),
    "mixed/cue_and_force": ("mixed", "cue_and_force"),
    "blocks/no_memory": ("blocks", "cue_and_force_no_memory"),
}
TESTED = ("blocks/force_only", "mixed/force_only")  # the claims rest on these two
N_TRAIN_BLOCKS, N_TEST_BLOCKS = 32, 4
ETA_FIRST = 0.5  # 1/s in the first pair of blocks; pair k (from 1) learns at ETA_FIRST / k
Trials = list[tuple[str, str]]


def schedules(p: op.OmissionProtocol, seed: int) -> tuple[dict[str, Trials], list[float], list[str]]:
    """Trials for each learning order, learning rate (1/s) per trial and phase labels.

    ``mixed`` shuffles the delivered fourth events over the whole training phase, so the recent past says nothing
    about the next trial. Omission places and all trials after training are those of ``blocks``.
    """
    seqs = op.generate_blocks(p, N_TRAIN_BLOCKS + N_TEST_BLOCKS, seed=seed)
    blocks = [(s, b[0]) for b in seqs for s in b]
    n = N_TRAIN_BLOCKS * p.block_trials
    fourth = [s[3] for s, _ in blocks[:n] if s[3] != "O"]
    shuffled = iter(np.random.default_rng([seed, 4]).permutation(fourth).tolist())
    mixed = [(s, ctx) if s[3] == "O" else ("AAA" + (k := next(shuffled)), "AAA" + k) for s, ctx in blocks[:n]] + blocks[n:]
    control = [(s, "AAAA") for s in op.generate_control_block(p, seed=seed)]  # the label is unused
    rate = [ETA_FIRST / (1 + i // (2 * p.block_trials)) for i in range(n)]
    n_test = len(blocks) - n
    return ({"blocks": blocks + control, "mixed": mixed + control}, rate + [0.0] * (n_test + len(control)),
            ["train"] * n + ["test"] * n_test + ["control"] * len(control))


def intact_only(orders: dict[str, Trials], p: op.OmissionProtocol) -> dict[str, Trials]:
    """The same schedules without omissions or control block, for the check before the first seed.

    After blocks an omitted trial becomes its context's intact trial; in mixed training, A and B in turn.
    """
    n = (N_TRAIN_BLOCKS + N_TEST_BLOCKS) * p.block_trials
    res = {}
    for name, trials in orders.items():
        turn, out = 0, []
        for i, (s, ctx) in enumerate(trials[:n]):
            if s[3] == "O" and name == "mixed" and i < N_TRAIN_BLOCKS * p.block_trials:
                ctx, turn = p.contexts[turn], 1 - turn
            out.append((ctx, ctx) if s[3] == "O" else (s, ctx))
        res[name] = out
    return res


def check_limits(p: op.OmissionProtocol, orders: dict[str, Trials], conditions: list[str], out: dict[str, np.ndarray]) -> dict[str, Any]:
    """Rates, saturation and errors on the frozen blocks of an intact-only session, and the limits missed."""
    test = np.arange(len(orders["blocks"])) >= N_TRAIN_BLOCKS * p.block_trials
    ctx = np.array([t[1] for t in orders["blocks"]])
    res = {}
    for i, name in enumerate(conditions):
        err = {k: [float(out["err2" + q][i][test & (ctx == k)].sum() / out["force2" + q][i][test & (ctx == k)].sum())
                   for q in ("", "_slot4")] for k in p.contexts}
        e, pv, sat = out["rate_e_hz"][i][test], out["rate_pv_hz"][i][test], float(out["sat_slot4"][i][test].mean())
        miss = []
        if not all(np.isfinite(v[i]).all() for v in out.values()):
            miss.append("S1")
        if not (0.5 <= e.min() and e.max() <= 30.0 and 5.0 <= pv.min() and pv.max() <= 80.0):
            miss.append("S2")
        if sat > 0.05:
            miss.append("S3")
        if not all(v < 0.5 for k in err.values() for v in (k[:1] if CONDITIONS[name][0] == "mixed" else k)):
            miss.append("S5")
        res[name] = {"error": err, "rate_e_hz": [float(e.min()), float(e.max())], "rate_pv_hz": [float(pv.min()), float(pv.max())],
                     "sat_slot4_mean": sat, "missed": miss}
    return res


def run(p: op.OmissionProtocol, c: m.SpikingConfig, orders: dict[str, Trials], rate: list[float], *, wiring_seed: int,
        conditions: list[str]) -> tuple[Any, dict[str, np.ndarray]]:
    """``spiking_v1.run_trials`` with one trial list per condition and a learning rate per trial.

    Returns the final state and arrays of shape (condition, trial, ...). The model's plasticity flag multiplies ``c.eta``, so it carries the rate.
    """
    kinds = list(dict.fromkeys(t for o in orders.values() for t in o))
    table = jnp.asarray(np.stack([m.evidence(p, s, k) for s, k in kinds]), jnp.float32)
    which = jnp.asarray([[kinds.index(t) for t in orders[CONDITIONS[k][0]]] for k in conditions])
    w, scale = m.wire(c, wiring_seed), m.slow_scale(p, c)
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(wiring_seed), 3), which.shape[1])
    learn = jnp.asarray(np.array(rate) / c.eta, jnp.float32)
    flags = {f: jnp.asarray([m.ARMS[CONDITIONS[k][1]][f] for k in conditions], jnp.float32) for f in ("cue", "force", "memory")}

    @jax.jit
    @partial(jax.vmap, in_axes=(0, 0))
    def go(arm: dict[str, jnp.ndarray], idx: jnp.ndarray) -> Any:
        def body(s: Any, xs: Any) -> Any:
            i, pl, k = xs
            return m._trial(p, c, w, scale, False, arm, s, (table[i], pl, k))
        return jax.lax.scan(body, m.initial_state(p, c), (idx, learn, keys))

    st, out = go(flags, which)
    return st, {k: np.asarray(v) for k, v in out.items()}


def summarise(p: op.OmissionProtocol, c: m.SpikingConfig, seed: int, orders: dict[str, Trials], phase: list[str],
              conditions: list[str], out: dict[str, np.ndarray]) -> dict[str, Any]:
    """Per condition: the OM-SPK-1 summary, the measures of the predicted force and the stop rules met."""
    res = {}
    for i, name in enumerate(conditions):
        order, arm = CONDITIONS[name]
        trials = orders[order]
        r = m.summarise(p, c, seed, trials, phase, [arm], {k: v[i: i + 1] for k, v in out.items()})["arms"][arm]
        aa, bb = r["prediction_only"]["M"]
        r |= {"s_A": aa[0] - bb[0], "s_B": bb[1] - aa[1], "c_A": aa[0] - aa[1], "c_B": bb[1] - bb[0]}
        # Per block, over intact trials. OM-SPK-1 has fewer blocks, so its list is replaced.
        intact = np.array([s[3] != "O" for s, _ in trials])[: (N_TRAIN_BLOCKS + N_TEST_BLOCKS) * p.block_trials].reshape(-1, p.block_trials)
        e, f = ((out[k][i][: intact.size].reshape(intact.shape) * intact).sum(axis=1) for k in ("err2", "force2"))
        r["intact_residual_by_block"] = (e / f).tolist()
        hit = [h for h in r["stop"] if not h.startswith(("S4", "S5"))]
        # Mixed learning cannot know the fourth push in advance, so only its whole-trial error is limited.
        parts = slice(0, 1) if order == "mixed" else slice(0, 2)
        if m.ARMS[arm]["memory"] and not all(v < 0.5 for k in r["test_residual"].values() for v in k[parts]):
            hit.append("S5 push not learned")
        r["stop"] = hit
        res[name] = r
    return res


def sign_flip(x: np.ndarray) -> dict[str, Any]:
    """Mean over seeds, 95% t interval and the exact two-sided sign-flip p."""
    x = np.asarray(x, float)
    n = len(x)
    flips = np.abs(np.array(list(product((1.0, -1.0), repeat=n))) @ x / n)
    half = float(student_t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    mean = float(x.mean())
    return {"mean": mean, "ci95": [mean - half, mean + half], "p": float((flips >= abs(mean) - 1e-12).mean()), "values": x.tolist()}


def claims(per_seed: list[dict[str, Any]], first: list[str], alpha: float = 0.05) -> dict[str, Any]:
    """The two sealed claims on the push-only arm, and every measure of every condition for description.

    A claim needs all its parts, so its p is the largest of theirs (1 if a mean is not positive) and needs no
    correction. Claim 2 contains claim 1, so it cannot hold alone. ``first`` is the context each seed learned first.
    """
    def col(name: str, key: str) -> np.ndarray:
        return np.array([s[name][key] for s in per_seed])

    b, x = TESTED
    parts = {k: sign_flip(col(b, k)) for k in ("s_A", "s_B", "c_A", "c_B")}
    parts |= {f"{k}_minus_mixed": sign_flip(col(b, k) - col(x, k)) for k in ("s_A", "s_B")}
    need = {"learned_context_effect": ["s_A", "s_B", "s_A_minus_mixed", "s_B_minus_mixed"]}
    need["right_direction"] = [*need["learned_context_effect"], "c_A", "c_B"]
    leak = {k: sign_flip(col("blocks/no_memory", k)) for k in ("s_A", "s_B")}
    leaked = any(v["p"] <= 0.02 for v in leak.values())
    stops = sorted({f"{k}: {h}" for s in per_seed for k in TESTED for h in s[k]["stop"]})
    res: dict[str, Any] = {"parts": parts, "leak_check": leak, "leak_found": leaked, "stop": stops, "claims": {}}
    for claim, keys in need.items():
        p = max(parts[k]["p"] if parts[k]["mean"] > 0 else 1.0 for k in keys)
        res["claims"][claim] = {"p": p, "supported": bool(p <= alpha and not leaked and not stops)}
    keys = ("s_A", "s_B", "c_A", "c_B", "d_A", "d_B")

    def described(x: np.ndarray) -> dict[str, Any]:
        return sign_flip(x) | {"mean_by_first_context": {k: float(x[np.array(first) == k].mean()) for k in sorted(set(first))}}

    res["described"] = {n: {k: described(col(n, k)) for k in keys} for n in CONDITIONS}
    res["blocks_minus_mixed"] = {arm: {k: described(col(f"blocks/{arm}", k) - col(f"mixed/{arm}", k)) for k in keys}
                                 for arm in ("force_only", "cue_and_force")}
    return res
