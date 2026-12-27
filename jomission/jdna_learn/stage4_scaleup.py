"""Stage 4 — Scale-Up Validation: Frozen 6-Layer Transformer (d=64, W=32, vocab=32) + 10-6-100k Codec.

Tests two independent scale axes of ``jdna-learn`` ("Decompress and Fit"):
1. **Host-model scale-up (`F_large`)**: Frozen 6-layer causal Pre-LN JAX Transformer
   (``L_F = 6, d_model = 64, n_heads = 4, d_ff = 128, vocab = 32, W = 32, T = 400``)
   on a strictly causal beyond-window (``T = 400 >> W = 32``) 4-block associative
   key->value stream with 3x residual-stream perturbation and ``pi_A`` revisit.
2. **Biological codec scale-up (`10-6-100k`)**: Zero-materialization decompression of
   ``JDNA(A=10, L=6, N=100,000)`` verifying ``< 2 KB`` genome, ``> 1e7`` compression
   ratio vs dense ``W``, exact Dale's law via ``evaluate_edge_block``, zero NaN/Inf,
   and zero self-loops.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .codec import canonical_genome, decompress_scaffold, evaluate_edge_block, expected_memory_accounting
from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from .rung1_benchmark import DEV_SEEDS_8, _exact_sign_flip_p, _summary_stats

LARGE_VOCAB_SIZE = 32
LARGE_D_MODEL = 64
LARGE_N_HEADS = 4
LARGE_D_FF = 128
LARGE_N_LAYERS = 6
LARGE_CTX_WINDOW = 32
LARGE_T_TOTAL = 400


def _layer_norm(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / jnp.sqrt(var + eps) + beta


def init_large_transformer_params(seed: int) -> dict[str, Any]:
    """Initialize 6-layer causal Pre-LN Transformer (d=64, W=32, vocab=32)."""
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], scale: float) -> jnp.ndarray:
        return jnp.asarray(rng.normal(0.0, scale, shape), dtype=jnp.float32)

    layers = []
    for _ in range(LARGE_N_LAYERS):
        layers.append(
            {
                "ln1_g": jnp.ones((LARGE_D_MODEL,), dtype=jnp.float32),
                "ln1_b": jnp.zeros((LARGE_D_MODEL,), dtype=jnp.float32),
                "wqkv": _w((LARGE_D_MODEL, 3 * LARGE_D_MODEL), 0.35 / math.sqrt(LARGE_D_MODEL)),
                "wo": _w((LARGE_D_MODEL, LARGE_D_MODEL), 0.35 / math.sqrt(LARGE_D_MODEL)),
                "ln2_g": jnp.ones((LARGE_D_MODEL,), dtype=jnp.float32),
                "ln2_b": jnp.zeros((LARGE_D_MODEL,), dtype=jnp.float32),
                "w1": _w((LARGE_D_MODEL, LARGE_D_FF), 0.35 / math.sqrt(LARGE_D_MODEL)),
                "b1": jnp.zeros((LARGE_D_FF,), dtype=jnp.float32),
                "w2": _w((LARGE_D_FF, LARGE_D_MODEL), 0.35 / math.sqrt(LARGE_D_FF)),
                "b2": jnp.zeros((LARGE_D_MODEL,), dtype=jnp.float32),
            }
        )
    return {
        "tok_emb": _w((LARGE_VOCAB_SIZE, LARGE_D_MODEL), 0.35),
        "pos_emb": _w((LARGE_CTX_WINDOW, LARGE_D_MODEL), 0.15),
        "layers": tuple(layers),
        "ln_f_g": jnp.ones((LARGE_D_MODEL,), dtype=jnp.float32),
        "ln_f_b": jnp.zeros((LARGE_D_MODEL,), dtype=jnp.float32),
        "head": _w((LARGE_D_MODEL, LARGE_VOCAB_SIZE), 0.35 / math.sqrt(LARGE_D_MODEL)),
    }


def large_transformer_forward_taps(
    params: dict[str, Any],
    tokens: jnp.ndarray,
    *,
    layer_gains: tuple[float, ...] | None = None,
    alpha_l: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    eps_mult_clip: float = 0.35,
    delta_logits: jnp.ndarray | None = None,
    res_scale: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run causal 6-layer Transformer over window ``tokens`` (length <= LARGE_CTX_WINDOW)."""
    seq_len = tokens.shape[0]
    h = params["tok_emb"][tokens] + params["pos_emb"][:seq_len]
    h = h * res_scale

    head_dim = LARGE_D_MODEL // LARGE_N_HEADS
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))

    tap_h2 = h[-1]
    tap_h5 = h[-1]
    for l_idx, lp in enumerate(params["layers"]):
        g_mult = 1.0
        if layer_gains is not None:
            g_mult = 1.0 + jnp.clip(alpha_l[l_idx] * layer_gains[l_idx], -eps_mult_clip, eps_mult_clip)

        xn = _layer_norm(h, lp["ln1_g"], lp["ln1_b"])
        qkv = xn @ lp["wqkv"]
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(seq_len, LARGE_N_HEADS, head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, LARGE_N_HEADS, head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, LARGE_N_HEADS, head_dim).transpose(1, 0, 2)
        att = (q @ k.transpose(0, 2, 1)) / math.sqrt(float(head_dim))
        att = jnp.where(causal_mask[None, :, :], att, -1e9)
        att = jax.nn.softmax(att, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(seq_len, LARGE_D_MODEL)
        h = h + g_mult * (out @ lp["wo"])

        xn2 = _layer_norm(h, lp["ln2_g"], lp["ln2_b"])
        ff = jax.nn.gelu(xn2 @ lp["w1"] + lp["b1"]) @ lp["w2"] + lp["b2"]
        h = h + g_mult * ff

        if l_idx == 2:
            tap_h2 = h[-1]
        elif l_idx == 5:
            tap_h5 = h[-1]

    hf = _layer_norm(h[-1], params["ln_f_g"], params["ln_f_b"])
    logits = hf @ params["head"]
    if delta_logits is not None:
        logits = logits + delta_logits
    return logits, tap_h2, tap_h5


def pretrain_large_transformer(seed: int, n_steps: int = 30) -> dict[str, Any]:
    """Briefly pretrain ``F_large`` on in-context lookup inside W=32; then freeze 100%."""
    params = init_large_transformer_params(seed)
    rng = np.random.default_rng(seed + 1777)

    batch_size = 12
    toks_np = np.zeros((n_steps, batch_size, LARGE_CTX_WINDOW), dtype=np.int32)
    tgts_np = np.zeros((n_steps, batch_size), dtype=np.int32)
    for s in range(n_steps):
        for b in range(batch_size):
            seq = rng.integers(0, LARGE_VOCAB_SIZE, size=(LARGE_CTX_WINDOW,))
            pos_k = int(rng.integers(0, LARGE_CTX_WINDOW - 3))
            q_key = int(seq[pos_k])
            val = int(seq[pos_k + 1])
            seq[-1] = q_key
            toks_np[s, b] = seq
            tgts_np[s, b] = val

    toks_all = jnp.asarray(toks_np)
    tgts_all = jnp.asarray(tgts_np)

    def loss_fn(p, b_toks, b_tgts):
        def single(t_seq):
            lg, _, _ = large_transformer_forward_taps(p, t_seq)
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


def verify_large_transformer_zero_harm(params: dict[str, Any], tokens: jnp.ndarray) -> dict[str, float]:
    """Theorem 1 part (a) on 6-layer ``F_large``: exact identity at ``alpha_l = 0``."""
    lg0, _, _ = large_transformer_forward_taps(params, tokens)
    lg_sub, _, _ = large_transformer_forward_taps(
        params,
        tokens,
        layer_gains=(0.9, -0.7, 0.8, -0.6, 0.5, -0.4),
        alpha_l=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        delta_logits=jnp.zeros((LARGE_VOCAB_SIZE,), dtype=jnp.float32),
    )
    diff = float(jnp.max(jnp.abs(lg0 - lg_sub)))
    return {"max_abs_diff": diff, "exact_identity": float(diff == 0.0)}


def compute_large_transformer_series_spectral_radius(
    params: dict[str, Any],
    alpha_l: tuple[float, ...] = (0.08, 0.08, 0.08, 0.08, 0.08, 0.08),
    eps_mult_clip: float = 0.35,
    l_phi: float = 0.22,
) -> dict[str, Any]:
    """Theorem 1 part (b) on 6-layer ``F_large``: spectral radius ``rho(Gamma) < 1``."""
    block_gains = []
    for lp in params["layers"]:
        s_wo = float(np.linalg.svd(np.asarray(lp["wo"]), compute_uv=False)[0])
        s_w2 = float(np.linalg.svd(np.asarray(lp["w2"]), compute_uv=False)[0])
        block_gains.append(0.35 * (s_wo + s_w2))
    gamma = np.zeros((LARGE_N_LAYERS + 1, LARGE_N_LAYERS + 1), dtype=np.float64)
    for i in range(LARGE_N_LAYERS):
        if i > 0:
            gamma[i, i - 1] = 1.0 + min(abs(alpha_l[i]), eps_mult_clip) * block_gains[i] * 0.2
        gamma[i, LARGE_N_LAYERS] = abs(alpha_l[i]) * block_gains[i] * l_phi
    gamma[LARGE_N_LAYERS, LARGE_N_LAYERS - 1] = l_phi
    rho = float(np.max(np.abs(np.linalg.eigvals(gamma))))
    return {
        "n_layers": LARGE_N_LAYERS,
        "block_gains": block_gains,
        "alpha_l": list(alpha_l),
        "spectral_radius_gamma": rho,
        "is_iss_stable": bool(rho < 1.0),
    }


def generate_large_stream(seed: int, t_total: int = LARGE_T_TOTAL) -> dict[str, np.ndarray]:
    """4-block beyond-window (T=400 >> W=32) associative key->value stream."""
    rng = np.random.default_rng(seed + 404)
    pi_a = rng.permutation(LARGE_VOCAB_SIZE).astype(np.int32)
    pi_b = rng.permutation(LARGE_VOCAB_SIZE).astype(np.int32)
    while np.mean(pi_a == pi_b) > 0.12:
        pi_b = rng.permutation(LARGE_VOCAB_SIZE).astype(np.int32)

    keys = np.zeros((t_total,), dtype=np.int32)
    targets = np.zeros((t_total,), dtype=np.int32)
    blocks = np.zeros((t_total,), dtype=np.int32)
    res_scales = np.ones((t_total,), dtype=np.float32)
    is_oddball = np.zeros((t_total,), dtype=np.float32)

    pred_key = int(rng.integers(0, LARGE_VOCAB_SIZE))
    b_len = t_total // 4
    for t in range(t_total):
        if t < b_len:
            b, pi, rsc = 0, pi_a, 1.0
            k = int(rng.integers(0, LARGE_VOCAB_SIZE))
        elif t < 2 * b_len:
            b, pi, rsc = 1, pi_b, 1.0
            k = int(rng.integers(0, LARGE_VOCAB_SIZE))
        elif t < 3 * b_len:
            b, pi, rsc = 2, pi_b, 3.0
            if (t % 20) in (0, 1):
                k = int(rng.integers(0, LARGE_VOCAB_SIZE))
                is_oddball[t] = 1.0
            else:
                k = pred_key
        else:
            b, pi, rsc = 3, pi_a, 1.0
            k = int(rng.integers(0, LARGE_VOCAB_SIZE))
        keys[t] = k
        targets[t] = int(pi[k])
        blocks[t] = b
        res_scales[t] = rsc

    # Build strictly causal rolling windows ending at keys[t] (zero target leakage!).
    windows = np.zeros((t_total, LARGE_CTX_WINDOW), dtype=np.int32)
    pad = np.zeros((LARGE_CTX_WINDOW - 1,), dtype=np.int32)
    stream = np.concatenate([pad, keys])
    for t in range(t_total):
        windows[t] = stream[t : t + LARGE_CTX_WINDOW]

    return {
        "windows": windows,
        "targets": targets,
        "blocks": blocks,
        "res_scales": res_scales,
        "is_oddball": is_oddball,
    }


def _precompute_large_taps(
    params: dict[str, Any],
    windows: jnp.ndarray,
    res_scales: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    def _one(w, r):
        return large_transformer_forward_taps(params, w, res_scale=r)
    return jax.jit(jax.vmap(_one))(windows, res_scales)


def _run_deltanet_b2_large(
    base_logits: jnp.ndarray,
    tap_h2: jnp.ndarray,
    targets: jnp.ndarray,
    eta: float,
    lam: float,
) -> dict[str, np.ndarray]:
    w0 = jnp.zeros((LARGE_VOCAB_SIZE, LARGE_VOCAB_SIZE), dtype=jnp.float32)

    def step_fn(w, item):
        lg0, h2, tgt = item
        feat = jnp.tanh(h2[:LARGE_VOCAB_SIZE])
        logits = lg0 + (w @ feat)
        probs = jax.nn.softmax(logits)
        logp = jax.nn.log_softmax(logits)
        ce = -logp[tgt]
        acc = (jnp.argmax(logits) == tgt).astype(jnp.float32)
        err = jax.nn.one_hot(tgt, LARGE_VOCAB_SIZE) - probs
        dw = (eta / (jnp.sum(feat * feat) + 0.25)) * jnp.outer(err, feat)
        w_next = jnp.clip(lam * (w + dw), -3.5, 3.5)
        return w_next, (ce, acc, jnp.asarray(1.0, dtype=jnp.float32))

    _, out = jax.lax.scan(step_fn, w0, (base_logits, tap_h2, targets))
    ce, acc, wr = [np.asarray(v) for v in out]
    return {"ce": ce, "acc": acc, "wr": wr}


def _run_cortical_large(
    base_logits: jnp.ndarray,
    tap_h2: jnp.ndarray,
    targets: jnp.ndarray,
    cfg: CorticalRunConfig,
    seed: int,
) -> dict[str, Any]:
    st0 = init_cortical_state(cfg, seed=seed)

    def step_fn(st, item):
        lg0, h2, tgt = item
        feat = jnp.tanh(h2[:LARGE_VOCAB_SIZE])
        h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
        x_eff = (feat / h_scale) * (0.65 + 0.35 * st.stp_x)
        eff_slow = (
            st.g_slow * st.z_slow
            if (cfg.enable_cascade and cfg.enable_reinstatement)
            else (st.z_slow if cfg.enable_cascade else 0.0)
        )
        logits = lg0 + ((st.w_fast + eff_slow) @ x_eff)
        probs = jax.nn.softmax(logits)
        logp = jax.nn.log_softmax(logits)
        ce = -logp[tgt]
        acc = (jnp.argmax(logits) == tgt).astype(jnp.float32)
        err = jax.nn.one_hot(tgt, LARGE_VOCAB_SIZE) - probs
        st_next, diag = run_cortical_step(st, feat, err, cfg)
        return st_next, (ce, acc, diag["active_write"], diag["mean_sp_in"], diag["stdp_coinc"])

    _, out = jax.lax.scan(step_fn, st0, (base_logits, tap_h2, targets))
    ce, acc, wr, sp_in, coinc = [np.asarray(v) for v in out]
    return {
        "ce": ce,
        "acc": acc,
        "wr": wr,
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
    }


def _block_metrics_large(
    ce: np.ndarray,
    acc: np.ndarray,
    wr: np.ndarray,
    blocks: np.ndarray,
    is_oddball: np.ndarray,
) -> dict[str, float]:
    b0 = blocks == 0
    b1 = blocks == 1
    b2_pred = (blocks == 2) & (is_oddball < 0.5)
    b3 = blocks == 3
    rev25 = np.where(blocks == 3)[0][:25]
    return {
        "ce_overall": float(np.mean(ce)),
        "acc_overall": float(np.mean(acc)),
        "acc_b0": float(np.mean(acc[b0])),
        "acc_b1": float(np.mean(acc[b1])),
        "acc_b2_pred": float(np.mean(acc[b2_pred])),
        "acc_b3_revisit": float(np.mean(acc[b3])),
        "acc_rev25": float(np.mean(acc[rev25])),
        "write_overall": float(np.mean(wr)),
        "write_b2_pred": float(np.mean(wr[b2_pred])),
    }


def verify_codec_10_6_100k(seed: int = 12018, n_sample_edges: int = 8192) -> dict[str, Any]:
    """Zero-materialization decompression and Dale-law check for ``JDNA(10, 6, 100k)``."""
    g = canonical_genome(10, 6, 100_000, seed=seed, name="jdna_learn_pr_10_6_100k")
    sc = decompress_scaffold(g, materialize_dense=False)
    mem = expected_memory_accounting(g)
    meta = {
        "area_id": sc.area_id,
        "layer_id": sc.layer_id,
        "type_id": sc.type_id,
        "coord_r": sc.coord_r,
        "dale_sign": sc.dale_sign,
    }
    rng = np.random.default_rng(seed + 100_000)
    post_idx = rng.integers(0, g.n_neurons, size=(n_sample_edges,), dtype=np.int32)
    pre_idx = rng.integers(0, g.n_neurons, size=(n_sample_edges,), dtype=np.int32)
    w = evaluate_edge_block(meta, g, post_idx, pre_idx)
    dale_ok = bool(np.all(w * sc.dale_sign[pre_idx] >= -1e-7))
    finite_ok = bool(np.all(np.isfinite(w)))
    self_loop_mask = post_idx == pre_idx
    no_self_loops = bool(np.all(w[self_loop_mask] == 0.0)) if np.any(self_loop_mask) else True
    return {
        **mem,
        "w_dense_materialized": bool(sc.w_dense is not None),
        "n_sample_edges": int(n_sample_edges),
        "nonzero_sample_edges": int(np.sum(w != 0.0)),
        "dale_law_ok": dale_ok,
        "all_finite": finite_ok,
        "no_self_loops": no_self_loops,
    }


def run_stage4_scaleup_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run Stage 4 scale-up suite on frozen 6-layer ``F_large`` + ``10-6-100k`` codec."""
    arms = (
        "B0_frozen_F_large",
        "B2_deltanet",
        "B3_rate_PR",
        "N_ctx_ctc_d2",
        "N_ctx_ctc_d2_no_osc",
        "N_ctx_ctc_d2_no_PR",
    )
    bio_arms = ("B3_rate_PR", "N_ctx_ctc_d2", "N_ctx_ctc_d2_no_osc", "N_ctx_ctc_d2_no_PR")
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {a: [] for a in bio_arms}

    f_large = pretrain_large_transformer(seeds[0], n_steps=30)
    s0 = generate_large_stream(seeds[0])
    lg0_s0, h2_s0, _ = _precompute_large_taps(f_large, jnp.asarray(s0["windows"]), jnp.asarray(s0["res_scales"]))

    best_b2 = (3.0, 0.94)
    best_b2_ce = float("inf")
    for eta, lam in ((1.2, 0.95), (2.2, 0.95), (3.2, 0.94), (4.5, 0.93)):
        r = _run_deltanet_b2_large(lg0_s0, h2_s0, jnp.asarray(s0["targets"]), eta=eta, lam=lam)
        val = float(np.mean(r["ce"]))
        if val < best_b2_ce:
            best_b2_ce = val
            best_b2 = (eta, lam)

    base_kw = dict(
        n_substeps=20,
        n_pops=LARGE_VOCAB_SIZE,
        n_in=LARGE_VOCAB_SIZE,
        n_out=LARGE_VOCAB_SIZE,
        lr_fast=3.6,
        lr_consol=0.07,
        fast_homeo_alpha=0.55,
        pr_silence_thresh=0.22,
        pr_silence_slope=12.0,
        enable_reinstatement=True,
        lambda_fast=0.95,
        ctc_delay_steps=2,
    )
    cfg_map = {
        "B3_rate_PR": CorticalRunConfig(mode="rate", **base_kw),
        "N_ctx_ctc_d2": CorticalRunConfig(mode="spiking_ctc_delayed", **base_kw),
        "N_ctx_ctc_d2_no_osc": CorticalRunConfig(mode="spiking_ctc_delayed_scrambled", **base_kw),
        "N_ctx_ctc_d2_no_PR": CorticalRunConfig(mode="spiking_ctc_delayed", enable_pr_feedback=False, **base_kw),
    }

    for seed in seeds:
        st_data = generate_large_stream(seed)
        wins = jnp.asarray(st_data["windows"])
        rsc = jnp.asarray(st_data["res_scales"])
        tgts = jnp.asarray(st_data["targets"])
        blocks = st_data["blocks"]
        odd = st_data["is_oddball"]

        base_lg, tap_h2, _ = _precompute_large_taps(f_large, wins, rsc)

        logp0 = np.asarray(jax.nn.log_softmax(base_lg, axis=-1))
        ce0 = -logp0[np.arange(len(tgts)), st_data["targets"]]
        acc0 = (np.argmax(np.asarray(base_lg), axis=-1) == st_data["targets"]).astype(np.float32)
        per_arm_rows["B0_frozen_F_large"].append(_block_metrics_large(ce0, acc0, np.zeros(len(ce0)), blocks, odd))

        r_b2 = _run_deltanet_b2_large(base_lg, tap_h2, tgts, eta=best_b2[0], lam=best_b2[1])
        per_arm_rows["B2_deltanet"].append(_block_metrics_large(r_b2["ce"], r_b2["acc"], r_b2["wr"], blocks, odd))

        for name, cfg in cfg_map.items():
            res = _run_cortical_large(base_lg, tap_h2, tgts, cfg, seed)
            per_arm_rows[name].append(_block_metrics_large(res["ce"], res["acc"], res["wr"], blocks, odd))
            per_arm_bio[name].append({"mean_sp_in": res["mean_sp_in"], "mean_stdp_coinc": res["mean_stdp_coinc"]})

    metric_keys = list(per_arm_rows["B0_frozen_F_large"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys}
        if arm in per_arm_bio:
            for bk in ("mean_sp_in", "mean_stdp_coinc"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        d = np.array([r[metric] for r in per_arm_rows[a]]) - np.array([r[metric] for r in per_arm_rows[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    def _bio_contrast(a: str, b: str, key: str) -> dict[str, float]:
        d = np.array([x[key] for x in per_arm_bio[a]]) - np.array([x[key] for x in per_arm_bio[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_ctc_d2_minus_B0_acc": _contrast("N_ctx_ctc_d2", "B0_frozen_F_large", "acc_overall"),
        "N_ctx_ctc_d2_minus_B0_ce": _contrast("N_ctx_ctc_d2", "B0_frozen_F_large", "ce_overall"),
        "N_ctx_ctc_d2_minus_B2_acc": _contrast("N_ctx_ctc_d2", "B2_deltanet", "acc_overall"),
        "N_ctx_ctc_d2_minus_B2_write_b2_pred": _contrast("N_ctx_ctc_d2", "B2_deltanet", "write_b2_pred"),
        "N_ctx_ctc_d2_minus_no_osc_acc": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_d2_no_osc", "acc_overall"),
        "N_ctx_ctc_d2_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc_d2", "N_ctx_ctc_d2_no_osc", "mean_stdp_coinc"),
        "N_ctx_ctc_d2_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc_d2", "N_ctx_ctc_d2_no_osc", "mean_sp_in"),
        "N_ctx_ctc_d2_minus_no_PR_write_b2_pred": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_d2_no_PR", "write_b2_pred"),
        "N_ctx_ctc_d2_minus_no_PR_acc": _contrast("N_ctx_ctc_d2", "N_ctx_ctc_d2_no_PR", "acc_overall"),
    }

    return {
        "schema": "jomission.jdna_learn.stage4_scaleup.v1",
        "model_config": {
            "n_layers": LARGE_N_LAYERS,
            "d_model": LARGE_D_MODEL,
            "n_heads": LARGE_N_HEADS,
            "d_ff": LARGE_D_FF,
            "vocab_size": LARGE_VOCAB_SIZE,
            "ctx_window": LARGE_CTX_WINDOW,
            "t_total": LARGE_T_TOTAL,
        },
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "theorem1_checks": {
            "zero_harm_identity": verify_large_transformer_zero_harm(f_large, jnp.asarray(s0["windows"][0])),
            "series_spectral_radius": compute_large_transformer_series_spectral_radius(f_large),
        },
        "codec_10_6_100k": verify_codec_10_6_100k(seed=int(seeds[0])),
        "summary": summary,
        "paired_contrasts": contrasts,
    }
