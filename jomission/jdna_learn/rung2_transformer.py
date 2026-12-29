"""Stage 2 — Rung 2 Flagship AI Proof: Frozen 4-Layer Causal JAX Transformer.

Evaluates ``jdna-learn`` ("Decompress and Fit") as an unsupervised Hebbian
neurotransmitter attention co-processor attached to a **frozen** 4-layer
causal Transformer ``F`` (``L_F = 4, d_model = 32, n_heads = 4, d_ff = 64,
vocab_size = 16, W = 16``) on a strictly causal beyond-window (``T = 320 >> W``)
continual associative-binding stream:

- Block 1 (``0..80``):   Binding permutation ``pi_A``
- Block 2 (``80..160``): Shift to orthogonal permutation ``pi_B``
- Block 3 (``160..240``): ``pi_B`` + 3x residual-stream gain perturbation +
                          predictable runs interleaved with rare oddballs
- Block 4 (``240..320``): Revisit ``pi_A`` (tests cascade retention/reinstatement)

**Strict causal predict-then-observe protocol:**
At every token ``t``, logits are computed from history ``<= t`` and cortical
state ``s_t`` ONLY, scored against ``y_t``, and ONLY AFTER scoring is the local
error ``e_t = onehot(y_t) - softmax(logits_t)`` passed to update ``s_{t+1}``.
Zero backpropagation through ``F`` occurs at test time.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from .rung1_benchmark import DEV_SEEDS_8, _exact_sign_flip_p, _summary_stats

VOCAB_SIZE = 16
D_MODEL = 32
N_HEADS = 4
D_FF = 64
N_LAYERS = 4
CTX_WINDOW = 16


def _layer_norm(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / jnp.sqrt(var + eps) + beta


def init_transformer_params(seed: int) -> dict[str, Any]:
    """Initialize 4-layer causal Pre-LN Transformer parameters."""
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], scale: float) -> jnp.ndarray:
        return jnp.asarray(rng.normal(0.0, scale, shape), dtype=jnp.float32)

    layers = []
    for _ in range(N_LAYERS):
        layers.append(
            {
                "ln1_g": jnp.ones((D_MODEL,), dtype=jnp.float32),
                "ln1_b": jnp.zeros((D_MODEL,), dtype=jnp.float32),
                "wqkv": _w((D_MODEL, 3 * D_MODEL), 0.35 / math.sqrt(D_MODEL)),
                "wo": _w((D_MODEL, D_MODEL), 0.35 / math.sqrt(D_MODEL)),
                "ln2_g": jnp.ones((D_MODEL,), dtype=jnp.float32),
                "ln2_b": jnp.zeros((D_MODEL,), dtype=jnp.float32),
                "w1": _w((D_MODEL, D_FF), 0.35 / math.sqrt(D_MODEL)),
                "b1": jnp.zeros((D_FF,), dtype=jnp.float32),
                "w2": _w((D_FF, D_MODEL), 0.35 / math.sqrt(D_FF)),
                "b2": jnp.zeros((D_MODEL,), dtype=jnp.float32),
            }
        )
    return {
        "tok_emb": _w((VOCAB_SIZE, D_MODEL), 0.35),
        "pos_emb": _w((CTX_WINDOW, D_MODEL), 0.15),
        "layers": tuple(layers),
        "ln_f_g": jnp.ones((D_MODEL,), dtype=jnp.float32),
        "ln_f_b": jnp.zeros((D_MODEL,), dtype=jnp.float32),
        "head": _w((D_MODEL, VOCAB_SIZE), 0.35 / math.sqrt(D_MODEL)),
    }


def transformer_forward_taps(
    params: dict[str, Any],
    tokens: jnp.ndarray,
    *,
    layer_gains: tuple[float, float, float, float] | None = None,
    alpha_l: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    eps_mult_clip: float = 0.35,
    delta_logits: jnp.ndarray | None = None,
    res_scale: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run causal 4-layer Transformer over window ``tokens`` (length <= CTX_WINDOW).

    Returns ``(logits_last, tap_h1_last, tap_h3_last)``.
    """
    seq_len = tokens.shape[0]
    h = params["tok_emb"][tokens] + params["pos_emb"][:seq_len]
    h = h * res_scale

    head_dim = D_MODEL // N_HEADS
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))

    tap_h1 = h[-1]
    tap_h3 = h[-1]
    for l_idx, lp in enumerate(params["layers"]):
        g_mult = 1.0
        if layer_gains is not None:
            g_mult = 1.0 + jnp.clip(alpha_l[l_idx] * layer_gains[l_idx], -eps_mult_clip, eps_mult_clip)

        xn = _layer_norm(h, lp["ln1_g"], lp["ln1_b"])
        qkv = xn @ lp["wqkv"]
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, N_HEADS, head_dim).transpose(1, 0, 2)
        att = (q @ k.transpose(0, 2, 1)) / math.sqrt(float(head_dim))
        att = jnp.where(causal_mask[None, :, :], att, -1e9)
        att = jax.nn.softmax(att, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(seq_len, D_MODEL)
        h = h + g_mult * (out @ lp["wo"])

        xn2 = _layer_norm(h, lp["ln2_g"], lp["ln2_b"])
        ff = jax.nn.gelu(xn2 @ lp["w1"] + lp["b1"]) @ lp["w2"] + lp["b2"]
        h = h + g_mult * ff

        if l_idx == 1:
            tap_h1 = h[-1]
        elif l_idx == 3:
            tap_h3 = h[-1]

    hf = _layer_norm(h[-1], params["ln_f_g"], params["ln_f_b"])
    logits = hf @ params["head"]
    if delta_logits is not None:
        logits = logits + delta_logits
    return logits, tap_h1, tap_h3


def pretrain_transformer(seed: int, n_steps: int = 45) -> dict[str, Any]:
    """Briefly pretrain ``F`` on general next-token copying/in-context lookup within W=16.

    After this returns, ``F`` is 100% frozen for the entire Rung 2 evaluation.
    """
    params = init_transformer_params(seed)
    rng = np.random.default_rng(seed + 777)

    # Synthetic in-context batches: pair (key, val) appears inside window W=16 and is queried at end.
    batch_size = 16
    toks_np = np.zeros((n_steps, batch_size, CTX_WINDOW), dtype=np.int32)
    tgts_np = np.zeros((n_steps, batch_size), dtype=np.int32)
    for s in range(n_steps):
        for b in range(batch_size):
            seq = rng.integers(0, VOCAB_SIZE, size=(CTX_WINDOW,))
            pos_k = int(rng.integers(0, CTX_WINDOW - 3))
            q_key = int(seq[pos_k])
            val = int(seq[pos_k + 1])
            seq[-1] = q_key
            toks_np[s, b] = seq
            tgts_np[s, b] = val

    toks_all = jnp.asarray(toks_np)
    tgts_all = jnp.asarray(tgts_np)

    def loss_fn(p, b_toks, b_tgts):
        def single(t_seq):
            lg, _, _ = transformer_forward_taps(p, t_seq)
            return lg
        lgs = jax.vmap(single)(b_toks)
        logp = jax.nn.log_softmax(lgs, axis=-1)
        return -jnp.mean(logp[jnp.arange(b_tgts.shape[0]), b_tgts])

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    lr = 0.08
    for s in range(n_steps):
        _, grads = grad_fn(params, toks_all[s], tgts_all[s])
        params = jax.tree_util.tree_map(lambda w, g: w - lr * jnp.clip(g, -2.0, 2.0), params, grads)
    return params


def verify_transformer_zero_harm(params: dict[str, Any], tokens: jnp.ndarray) -> dict[str, float]:
    """Theorem 1 part (a): exact identity at alpha_l = 0 for both two-tap and all-layer modes."""
    lg0, _, _ = transformer_forward_taps(params, tokens)
    lg_sub, _, _ = transformer_forward_taps(
        params,
        tokens,
        layer_gains=(0.9, -0.7, 0.8, -0.6),
        alpha_l=(0.0, 0.0, 0.0, 0.0),
        delta_logits=jnp.zeros((VOCAB_SIZE,), dtype=jnp.float32),
    )
    diff = float(jnp.max(jnp.abs(lg0 - lg_sub)))
    return {"max_abs_diff": diff, "exact_identity": float(diff == 0.0)}


def compute_transformer_series_spectral_radius(
    params: dict[str, Any],
    alpha_l: tuple[float, float, float, float] = (0.08, 0.08, 0.08, 0.08),
    eps_mult_clip: float = 0.35,
    l_phi: float = 0.22,
) -> dict[str, Any]:
    """Theorem 1 part (b): spectral radius rho(Gamma) < 1 for all-4-layer coupling."""
    # Bound residual-block Lipschitz gain from wo/w2 spectral norms (conservatively scaled).
    block_gains = []
    for lp in params["layers"]:
        s_wo = float(np.linalg.svd(np.asarray(lp["wo"]), compute_uv=False)[0])
        s_w2 = float(np.linalg.svd(np.asarray(lp["w2"]), compute_uv=False)[0])
        block_gains.append(0.35 * (s_wo + s_w2))
    gamma = np.zeros((N_LAYERS + 1, N_LAYERS + 1), dtype=np.float64)
    for i in range(N_LAYERS):
        if i > 0:
            gamma[i, i - 1] = 1.0 + min(abs(alpha_l[i]), eps_mult_clip) * block_gains[i] * 0.2
        gamma[i, N_LAYERS] = abs(alpha_l[i]) * block_gains[i] * l_phi
    gamma[N_LAYERS, N_LAYERS - 1] = l_phi
    rho = float(np.max(np.abs(np.linalg.eigvals(gamma))))
    return {
        "block_gains": block_gains,
        "alpha_l": list(alpha_l),
        "spectral_radius_gamma": rho,
        "is_iss_stable": bool(rho < 1.0),
    }


def _generate_beyond_window_stream(seed: int, t_total: int = 320) -> dict[str, np.ndarray]:
    """4-block beyond-window (T=320 >> W=16) associative key->value stream.

    Notice the key-value rule is NOT repeated inside the 16-token context window,
    forcing bare frozen ``F`` to rely on stale guesses while stateful nodes adapt.
    """
    rng = np.random.default_rng(seed + 101)
    pi_a = rng.permutation(VOCAB_SIZE).astype(np.int32)
    pi_b = rng.permutation(VOCAB_SIZE).astype(np.int32)
    # Guarantee pi_b differs substantially from pi_a
    while np.mean(pi_a == pi_b) > 0.15:
        pi_b = rng.permutation(VOCAB_SIZE).astype(np.int32)

    keys = np.zeros((t_total,), dtype=np.int32)
    targets = np.zeros((t_total,), dtype=np.int32)
    blocks = np.zeros((t_total,), dtype=np.int32)
    res_scales = np.ones((t_total,), dtype=np.float32)
    is_oddball = np.zeros((t_total,), dtype=np.float32)

    pred_key = int(rng.integers(0, VOCAB_SIZE))
    for t in range(t_total):
        if t < 80:
            b, pi, rsc = 0, pi_a, 1.0
            k = int(rng.integers(0, VOCAB_SIZE))
        elif t < 160:
            b, pi, rsc = 1, pi_b, 1.0
            k = int(rng.integers(0, VOCAB_SIZE))
        elif t < 240:
            b, pi, rsc = 2, pi_b, 3.0
            if (t % 16) in (0, 1):
                k = int(rng.integers(0, VOCAB_SIZE))
                is_oddball[t] = 1.0
            else:
                k = pred_key
        else:
            b, pi, rsc = 3, pi_a, 1.0
            k = int(rng.integers(0, VOCAB_SIZE))
        keys[t] = k
        targets[t] = int(pi[k])
        blocks[t] = b
        res_scales[t] = rsc

    # Build strictly causal rolling windows of length CTX_WINDOW ending at current query token k_t.
    windows = np.zeros((t_total, CTX_WINDOW), dtype=np.int32)
    for t in range(t_total):
        start = max(0, t - CTX_WINDOW + 1)
        seg = keys[start : t + 1]
        windows[t, CTX_WINDOW - len(seg) :] = seg

    return {
        "windows": windows,
        "keys": keys,
        "targets": targets,
        "blocks": blocks,
        "res_scales": res_scales,
        "is_oddball": is_oddball,
    }


def _precompute_frozen_taps(
    params: dict[str, Any],
    windows: jnp.ndarray,
    res_scales: jnp.ndarray,
    *,
    layer_gains: tuple[float, float, float, float] | None = None,
    alpha_l: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (base_logits, tap_h1, tap_h3) across all T steps (strictly causal per window)."""
    fn = jax.jit(
        jax.vmap(
            lambda w, rs: transformer_forward_taps(
                params, w, layer_gains=layer_gains, alpha_l=alpha_l, res_scale=rs
            )
        )
    )
    return fn(windows, res_scales)


def _run_deltanet_b2_r2(
    base_logits: jnp.ndarray,
    tap_h1: jnp.ndarray,
    targets: jnp.ndarray,
    *,
    eta: float = 1.6,
    lam: float = 0.96,
) -> dict[str, np.ndarray]:
    """Non-strawman single-timescale continuous DeltaNet on (h_1, logits) taps."""
    # Use projected 16-d key feature from tap_h1 (strictly causal, zero lookahead)
    def step_fn(w_fast, item):
        lg0, h1, tgt = item
        feat = jnp.tanh(h1[:VOCAB_SIZE])
        logits = lg0 + (w_fast @ feat)
        probs = jax.nn.softmax(logits)
        logp = jax.nn.log_softmax(logits)
        ce = -logp[tgt]
        acc = (jnp.argmax(logits) == tgt).astype(jnp.float32)
        # Observe token AFTER scoring (strict causal predict-then-observe)
        err = jax.nn.one_hot(tgt, VOCAB_SIZE) - probs
        denom = jnp.sum(feat * feat) + 0.35
        w_next = lam * (w_fast + (eta / denom) * jnp.outer(err, feat))
        w_next = jnp.clip(w_next, -4.5, 4.5)
        return w_next, (ce, acc, jnp.asarray(1.0, dtype=jnp.float32))

    _, (ce, acc, wr) = jax.lax.scan(
        step_fn,
        jnp.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=jnp.float32),
        (base_logits, tap_h1, targets),
    )
    return {"ce": np.asarray(ce), "acc": np.asarray(acc), "wr": np.asarray(wr)}


def _run_cortical_r2(
    base_logits: jnp.ndarray,
    tap_h1: jnp.ndarray,
    targets: jnp.ndarray,
    cfg: CorticalRunConfig,
    seed: int,
) -> dict[str, Any]:
    """Strict causal predict-then-observe loop using jdna-learn cortical node."""
    st0 = init_cortical_state(cfg, seed=seed)

    def step_fn(st, item):
        lg0, h1, tgt = item
        feat = jnp.tanh(h1[:VOCAB_SIZE])
        h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
        x_eff = (feat / h_scale) * (0.65 + 0.35 * st.stp_x)
        eff_slow = (
            st.g_slow * st.z_slow
            if (cfg.enable_cascade and cfg.enable_reinstatement)
            else (st.z_slow if cfg.enable_cascade else 0.0)
        )
        w_eff = st.w_fast + eff_slow
        logits = lg0 + (w_eff @ x_eff)
        probs = jax.nn.softmax(logits)
        logp = jax.nn.log_softmax(logits)
        ce = -logp[tgt]
        acc = (jnp.argmax(logits) == tgt).astype(jnp.float32)

        # Observe true token ONLY AFTER scoring (strict causal boundary)
        err = jax.nn.one_hot(tgt, VOCAB_SIZE) - probs
        st_next, diag = run_cortical_step(st, feat, err, cfg)
        return st_next, (
            ce,
            acc,
            diag["active_write"],
            diag["mean_sp_in"],
            diag["stdp_coinc"],
        )

    _, out = jax.lax.scan(step_fn, st0, (base_logits, tap_h1, targets))
    ce, acc, wr, sp_in, coinc = [np.asarray(v) for v in out]
    return {
        "ce": ce,
        "acc": acc,
        "wr": wr,
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
    }


def _block_metrics_r2(
    ce: np.ndarray,
    acc: np.ndarray,
    wr: np.ndarray,
    blocks: np.ndarray,
    is_oddball: np.ndarray,
) -> dict[str, float]:
    b3 = blocks == 2
    b3_pred = b3 & (is_oddball < 0.5)
    b3_odd = b3 & (is_oddball >= 0.5)
    return {
        "ce_overall": float(np.mean(ce)),
        "acc_overall": float(np.mean(acc)),
        "acc_b1_bindA": float(np.mean(acc[blocks == 0])),
        "acc_b2_bindB": float(np.mean(acc[blocks == 1])),
        "acc_b3_shock_odd": float(np.mean(acc[b3])),
        "acc_b4_revisitA_all": float(np.mean(acc[blocks == 3])),
        "acc_b4_revisitA_first20": float(np.mean(acc[240:260])),
        "ce_b4_revisitA_first20": float(np.mean(ce[240:260])),
        "write_rate_b3_pred_only": float(np.mean(wr[b3_pred])),
        "write_rate_b3_oddball_only": float(np.mean(wr[b3_odd])),
    }


def run_rung2_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run complete Rung 2 frozen 4-layer Transformer suite across dev seeds."""
    arms = (
        "B0_frozen_F",
        "B1_static_adapter",
        "B2_deltanet",
        "B3_rate_PR",
        "N_ctx_twotap",
        "N_ctx_alllayer",
        "N_ctx_no_osc",
        "N_ctx_no_H",
        "N_ctx_no_cascade",
        "N_ctx_no_PR",
    )
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {
        a: []
        for a in (
            "B3_rate_PR",
            "N_ctx_twotap",
            "N_ctx_alllayer",
            "N_ctx_no_osc",
            "N_ctx_no_H",
            "N_ctx_no_cascade",
            "N_ctx_no_PR",
        )
    }

    # Pretrain frozen Transformer once on seed[0] and inspect Theorem 1 bounds.
    f0 = pretrain_transformer(seeds[0], n_steps=45)
    s0 = _generate_beyond_window_stream(seeds[0])
    lg0_s0, h1_s0, _ = _precompute_frozen_taps(f0, jnp.asarray(s0["windows"]), jnp.asarray(s0["res_scales"]))

    # Grid-tune B2 DeltaNet transparently on seed[0] (non-strawman).
    best_b2 = (1.6, 0.96)
    best_b2_ce = float("inf")
    for eta, lam in ((0.8, 0.95), (1.4, 0.96), (2.2, 0.95), (3.0, 0.94), (4.0, 0.92)):
        r = _run_deltanet_b2_r2(lg0_s0, h1_s0, jnp.asarray(s0["targets"]), eta=eta, lam=lam)
        val = float(np.mean(r["ce"]))
        if val < best_b2_ce:
            best_b2_ce = val
            best_b2 = (eta, lam)

    base_kw = dict(
        n_substeps=20,
        n_pops=VOCAB_SIZE,
        n_in=VOCAB_SIZE,
        n_out=VOCAB_SIZE,
        lr_fast=2.8,
        lr_consol=0.07,
        fast_homeo_alpha=0.55,
        pr_silence_thresh=0.22,
        pr_silence_slope=12.0,
        enable_reinstatement=True,
        lambda_fast=0.95,
    )
    cfg_map = {
        "B3_rate_PR": CorticalRunConfig(mode="rate", **base_kw),
        "N_ctx_twotap": CorticalRunConfig(mode="spiking", **base_kw),
        "N_ctx_alllayer": CorticalRunConfig(mode="spiking", **base_kw),
        "N_ctx_no_osc": CorticalRunConfig(mode="spiking_scrambled", **base_kw),
        "N_ctx_no_H": CorticalRunConfig(mode="spiking", enable_homeostasis=False, **base_kw),
        "N_ctx_no_cascade": CorticalRunConfig(mode="spiking", enable_cascade=False, **base_kw),
        "N_ctx_no_PR": CorticalRunConfig(mode="spiking", enable_pr_feedback=False, **base_kw),
    }

    for seed in seeds:
        st_data = _generate_beyond_window_stream(seed)
        wins = jnp.asarray(st_data["windows"])
        rsc = jnp.asarray(st_data["res_scales"])
        tgts = jnp.asarray(st_data["targets"])
        blocks = st_data["blocks"]
        odd = st_data["is_oddball"]

        # Standard two-tap frozen Transformer forward pass
        base_lg, tap_h1, _ = _precompute_frozen_taps(f0, wins, rsc)
        # All-4-layer modulated forward pass under Theorem 1 rho(Gamma) < 1
        all_lg, all_h1, _ = _precompute_frozen_taps(
            f0,
            wins,
            rsc,
            layer_gains=(0.6, -0.4, 0.5, -0.3),
            alpha_l=(0.08, 0.08, 0.08, 0.08),
        )

        # B0 bare frozen Transformer
        logp0 = np.asarray(jax.nn.log_softmax(base_lg, axis=-1))
        ce0 = -logp0[np.arange(len(tgts)), st_data["targets"]]
        acc0 = (np.argmax(np.asarray(base_lg), axis=-1) == st_data["targets"]).astype(np.float32)
        per_arm_rows["B0_frozen_F"].append(_block_metrics_r2(ce0, acc0, np.zeros(len(ce0)), blocks, odd))

        # B1 static residual adapter fit on Block 1 only
        feat_b1 = np.tanh(np.asarray(tap_h1[:80, :VOCAB_SIZE]))
        oh_b1 = np.eye(VOCAB_SIZE, dtype=np.float32)[st_data["targets"][:80]]
        p0_b1 = np.asarray(jax.nn.softmax(base_lg[:80], axis=-1))
        res_b1 = oh_b1 - p0_b1
        w_stat = (res_b1.T @ feat_b1) @ np.linalg.inv(feat_b1.T @ feat_b1 + 1.0 * np.eye(VOCAB_SIZE, dtype=np.float32))
        feat_all = np.tanh(np.asarray(tap_h1[:, :VOCAB_SIZE]))
        lg1 = np.asarray(base_lg) + (feat_all @ w_stat.T) * 2.5
        logp1 = np.asarray(jax.nn.log_softmax(jnp.asarray(lg1), axis=-1))
        ce1 = -logp1[np.arange(len(tgts)), st_data["targets"]]
        acc1 = (np.argmax(lg1, axis=-1) == st_data["targets"]).astype(np.float32)
        per_arm_rows["B1_static_adapter"].append(_block_metrics_r2(ce1, acc1, np.zeros(len(ce1)), blocks, odd))

        # B2 tuned DeltaNet
        r_b2 = _run_deltanet_b2_r2(base_lg, tap_h1, tgts, eta=best_b2[0], lam=best_b2[1])
        per_arm_rows["B2_deltanet"].append(_block_metrics_r2(r_b2["ce"], r_b2["acc"], r_b2["wr"], blocks, odd))

        # Cortical arms
        for name, cfg in cfg_map.items():
            lg_use = all_lg if name == "N_ctx_alllayer" else base_lg
            h1_use = all_h1 if name == "N_ctx_alllayer" else tap_h1
            res = _run_cortical_r2(lg_use, h1_use, tgts, cfg, seed)
            per_arm_rows[name].append(_block_metrics_r2(res["ce"], res["acc"], res["wr"], blocks, odd))
            per_arm_bio[name].append({"mean_sp_in": res["mean_sp_in"], "mean_stdp_coinc": res["mean_stdp_coinc"]})

    metric_keys = list(per_arm_rows["B0_frozen_F"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys}
        if arm in per_arm_bio:
            for bk in ("mean_sp_in", "mean_stdp_coinc"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        d = np.array([r[metric] for r in per_arm_rows[a]]) - np.array([r[metric] for r in per_arm_rows[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_twotap_minus_B0_acc": _contrast("N_ctx_twotap", "B0_frozen_F", "acc_overall"),
        "N_ctx_twotap_minus_B0_ce": _contrast("N_ctx_twotap", "B0_frozen_F", "ce_overall"),
        "N_ctx_twotap_minus_B2_acc": _contrast("N_ctx_twotap", "B2_deltanet", "acc_overall"),
        "N_ctx_twotap_minus_B2_revisitA_first20_acc": _contrast("N_ctx_twotap", "B2_deltanet", "acc_b4_revisitA_first20"),
        "N_ctx_twotap_minus_B3_acc": _contrast("N_ctx_twotap", "B3_rate_PR", "acc_overall"),
        "N_ctx_twotap_minus_no_osc_acc": _contrast("N_ctx_twotap", "N_ctx_no_osc", "acc_overall"),
        "N_ctx_twotap_minus_no_osc_stdp_coinc": {
            **_summary_stats([
                a["mean_stdp_coinc"] - b["mean_stdp_coinc"]
                for a, b in zip(per_arm_bio["N_ctx_twotap"], per_arm_bio["N_ctx_no_osc"])
            ]),
            "p_sign_flip": _exact_sign_flip_p(np.array([
                a["mean_stdp_coinc"] - b["mean_stdp_coinc"]
                for a, b in zip(per_arm_bio["N_ctx_twotap"], per_arm_bio["N_ctx_no_osc"])
            ])),
        },
        "N_ctx_twotap_minus_no_cascade_revisitA_first20_acc": _contrast("N_ctx_twotap", "N_ctx_no_cascade", "acc_b4_revisitA_first20"),
        "N_ctx_twotap_minus_no_PR_write_rate_b3_pred": _contrast("N_ctx_twotap", "N_ctx_no_PR", "write_rate_b3_pred_only"),
        "N_ctx_alllayer_minus_twotap_acc": _contrast("N_ctx_alllayer", "N_ctx_twotap", "acc_overall"),
    }

    th1_zero = verify_transformer_zero_harm(f0, jnp.asarray(s0["windows"][0]))
    th1_ser = compute_transformer_series_spectral_radius(f0)

    return {
        "schema": "jomission.jdna_learn.stage2_rung2_transformer.v1",
        "architecture": {
            "n_layers": N_LAYERS,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "d_ff": D_FF,
            "vocab_size": VOCAB_SIZE,
            "context_window_W": CTX_WINDOW,
            "stream_length_T": 320,
        },
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "theorem1_checks": {"zero_harm_identity": th1_zero, "series_spectral_radius": th1_ser},
        "summary": summary,
        "paired_contrasts": contrasts,
    }
