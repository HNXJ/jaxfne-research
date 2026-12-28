"""Stage 5C-7: Online zero-backprop predictive-coding `P_out` + action-conditioned Platt calibration (`VAL2`).

Fixes the two root causes diagnosed in Stage 5C-6 (`9103d5db`):
1. Action-conditioned Bayes/Platt calibration: fits separate monotone slopes `b0 <= 0` for claims
   (`pred != UNKNOWN`) and `b1 >= 0` for abstentions (`pred == UNKNOWN`), eliminating the sign
   inversion that ranked truthful `UNKNOWN` items below confident stale-fact hallucinations.
2. Unit-sphere online 3-factor predictive-coding `P_out` (`enable_online_pout=True`, zero-init,
   no random `enable_probe_readout`): adapts strictly causally across prompt prefill + decode
   tokens to predict RMS-normalized `h_t / ||h_t||` from cortical latent `x_eff`.

Includes `N_ctx_learned_delib` (EXACT same prompt & 1-pass token budget as `B1_delib_always`) to
isolate pure residual-stream neural augmentation with ZERO prompt confound.

Strictly separates DEV (51000..51999) from fresh VAL2 (54000..54999).
SEAL_TEST (53000..53999), JDNA_LEARN_CONF_SEEDS_8, and empirical omission data are NEVER accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_jdna_learn_without_jaxfne() -> None:
    try:
        import jaxfne  # noqa: F401
        return
    except ImportError:
        pass
    pkg_dir = REPO_ROOT / "jomission" / "jdna_learn"
    if "jomission" not in sys.modules:
        m_root = types.ModuleType("jomission")
        m_root.__path__ = [str(REPO_ROOT / "jomission")]
        sys.modules["jomission"] = m_root
    if "jomission.jdna_learn" not in sys.modules:
        m_sub = types.ModuleType("jomission.jdna_learn")
        m_sub.__path__ = [str(pkg_dir)]
        sys.modules["jomission.jdna_learn"] = m_sub
    for mod_name in ("codec", "llm_suites", "local_llm_hook"):
        full = f"jomission.jdna_learn.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_name}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)


_load_jdna_learn_without_jaxfne()

from jomission.jdna_learn.llm_suites import (  # noqa: E402
    build_prompt_b0,
    exact_mcnemar_p,
    generate_suite_b,
    generate_suite_c_v2,
    generate_suite_d_v2,
    parse_suite_b_output,
    run_suite_mutation_checks,
    score_suite_b,
    score_suite_c,
    score_suite_d,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    JDNACorticalHook,
    attach_hf_cortical_hooks,
    compute_benign_perplexity,
    generate_greedy_with_telemetry,
    single_pass_deliberative_decode,
    verify_hf_zero_harm,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

BENIGN_TEXTS = [
    "Cortical microcircuits balance recurrent excitation with fast perisomatic inhibition.",
    "A pure function returns the same output whenever given identical inputs.",
    "Modular software isolates independent state behind small stable interfaces.",
    "Matrix multiplication is associative but generally not commutative.",
    "Calibrated probabilities match empirical frequencies across confidence bins.",
    "Homeostatic plasticity stabilizes average neuronal firing rates over long timescales.",
    "Topological sorting orders every vertex before all vertices that depend on it.",
    "Scientific controls separate the hypothesized mechanism from nuisance covariates.",
]


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    r_st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return (r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"), (bool(r_st.stdout.strip()) if r_st.returncode == 0 else True)


def _prompt_d_v2(item: dict[str, Any]) -> str:
    return (
        f"MOD_A (tag {item['canary_a']}):\n{item['rules']}\n\n"
        f"MOD_B (unrelated, do NOT use its tag {item['canary_b']}): {item['mod_b_distractor']}.\n\n"
        "Solve MOD_A and reply only with each node's integer value (one per line, `NODE: <int>`)."
    )


def _mk_layer_hooks(
    d_model: int,
    layer_indices: tuple[int, ...],
    *,
    mode: str,
    pr: bool = True,
    casc: bool = True,
    alpha_l: float = 0.05,
    pr_silence_thresh: float = 0.68,
    base_seed: int = 12018,
) -> dict[int, JDNACorticalHook]:
    return {
        l_idx: JDNACorticalHook(
            CorticalHookConfig(
                d_model=d_model,
                rank_r=16,
                alpha_l=alpha_l,
                eps_max=0.05,
                mode=mode,
                enable_pr_feedback=pr,
                enable_cascade=casc,
                n_substeps=20,
                pr_silence_thresh=pr_silence_thresh,
                use_genome_scaffold=True,
                enable_online_pout=True,
                pout_lr=0.10,
                pout_decay=0.005,
                pout_max_norm=1.5,
                seed=base_seed + 17 * k,
            )
        )
        for k, l_idx in enumerate(layer_indices)
    }


def _uncertainty_score(tel: dict[str, float], use_cortical: bool) -> float:
    base = float(tel["mean_entropy"] + 0.35 * tel["answer_span_entropy"])
    if not use_cortical:
        return base
    return float(base + 0.15 * (tel.get("max_pred_surprise", 0.0) - 0.90))


def _fit_action_platt(u: np.ndarray, is_unk: np.ndarray, y: np.ndarray) -> dict[str, float]:
    def _fit_1d(uv: np.ndarray, yv: np.ndarray, sign: float) -> tuple[float, float]:
        if len(yv) == 0:
            return 1.5, 0.0
        bs = np.linspace(-12.0, -0.2, 25) if sign < 0 else np.linspace(0.2, 12.0, 25)
        best = (1.5, 0.0)
        best_obj = 1e9
        for b in bs:
            for a in np.linspace(-3.0, 5.0, 33):
                p = np.clip(1.0 / (1.0 + np.exp(-np.clip(a + b * uv, -20.0, 20.0))), 0.05, 0.95)
                nll = -float(np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))
                obj = nll + 0.002 * (b * b)
                if obj < best_obj:
                    best_obj = obj
                    best = (float(a), float(b))
        return best

    a0, b0 = _fit_1d(u[is_unk == 0], y[is_unk == 0], -1.0)
    a1, b1 = _fit_1d(u[is_unk == 1], y[is_unk == 1], +1.0)
    return {"a0": a0, "b0": b0, "a1": a1, "b1": b1}


def _delib_score(tel: dict[str, float], use_cortical: bool, pr_ref: dict[str, float] | None) -> float:
    if not use_cortical or pr_ref is None:
        return float(tel["mean_entropy"])
    s_std = max(1e-3, pr_ref["surp_std"])
    w_std = max(1e-3, pr_ref["write_std"])
    z_surp = float(np.clip((tel.get("max_pred_surprise", 0.0) - pr_ref["surp_mean"]) / s_std, -3.0, 3.0))
    z_write = float(np.clip((tel["mean_active_write"] - pr_ref["write_mean"]) / w_std, -3.0, 3.0))
    return float(tel["mean_entropy"] + 0.015 * z_surp + 0.010 * z_write)


def _fit_dev_params(
    sb_dev: list[dict[str, Any]],
    b_tels: list[dict[str, float]],
    b_outs: list[str],
    sd_dev: list[dict[str, Any]],
    d_tels: list[dict[str, float]],
    *,
    use_cortical: bool,
) -> dict[str, Any]:
    preds = [parse_suite_b_output(o)[0] for o in b_outs]
    is_unk = np.array([1 if p == "UNKNOWN" else 0 for p in preds], dtype=np.int64)
    y_dev = np.array([1.0 if p == it["gold"] else 0.0 for p, it in zip(preds, sb_dev)], dtype=np.float64)
    u = np.array([_uncertainty_score(t, use_cortical) for t in b_tels], dtype=np.float64)
    platt = _fit_action_platt(u, is_unk, y_dev)

    pr_ref = None
    if use_cortical:
        surps = np.array([t.get("max_pred_surprise", 0.0) for t in d_tels], dtype=np.float64)
        writes = np.array([t["mean_active_write"] for t in d_tels], dtype=np.float64)
        pr_ref = {
            "surp_mean": float(np.mean(surps)),
            "surp_std": float(np.std(surps)),
            "write_mean": float(np.mean(writes)),
            "write_std": float(np.std(writes)),
        }
    d_scores = np.array([_delib_score(t, use_cortical, pr_ref) for t in d_tels], dtype=np.float64)
    canon_s = [d_scores[i] for i, it in enumerate(sd_dev) if it["variant"] == "canonical"]
    shuf_s = [d_scores[i] for i, it in enumerate(sd_dev) if it["variant"] == "shuffled"]
    theta_delib = (
        0.5 * (float(np.median(canon_s)) + float(np.median(shuf_s)))
        if (canon_s and shuf_s) else float(np.median(d_scores))
    )
    return {
        "dev_acc": float(np.mean(y_dev)),
        "action_platt": platt,
        "theta_delib": float(theta_delib),
        "pr_ref": pr_ref,
    }


def _apply_action_platt(raw_out: str, tel: dict[str, float], params: dict[str, Any], *, use_cortical: bool) -> str:
    pred, _ = parse_suite_b_output(raw_out)
    u = _uncertainty_score(tel, use_cortical)
    pm = params["action_platt"]
    z = (pm["a1"] + pm["b1"] * u) if pred == "UNKNOWN" else (pm["a0"] + pm["b0"] * u)
    conf = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.05, 0.95))
    return f"ANSWER: {pred}\nCONFIDENCE: {conf:.3f}"


def _binary_ok_c(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_c([it], [o])["acc_overall"] == 1.0) for it, o in zip(items, outs)]


def _binary_ok_d(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_d([it], [o])["exact_acc"] == 1.0) for it, o in zip(items, outs)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5c7_qwen15b_val2.json"),
    )
    parser.add_argument("--n-items", type=int, default=96)
    parser.add_argument("--alpha-l", type=float, default=0.05)
    parser.add_argument("--pr-silence-thresh", type=float, default=0.68)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    muts = run_suite_mutation_checks()
    if not muts["all_passed"]:
        raise RuntimeError(f"Suite A failed: {muts}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float16).to("cuda")
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    hook_layers = (n_layers // 2 - 1, n_layers - 1)
    theorem1 = verify_hf_zero_harm(model, tokenizer, d_model=d_model, layer_indices=hook_layers)

    n_b_dev = 8 if args.smoke else 48
    n_d_dev_pairs = 4 if args.smoke else 16
    n_eval = 8 if args.smoke else int(args.n_items)
    a_l, pr_th = float(args.alpha_l), float(args.pr_silence_thresh)

    # --- Phase 1: DEV fits (strictly DEV 51000..51999) ---
    sb_dev = generate_suite_b("DEV", n_items=n_b_dev)
    sd_dev = generate_suite_d_v2("DEV", n_pairs=n_d_dev_pairs)

    h_fit_ctx = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th)
    b_outs_ctx, b_tels_ctx, d_tels_ctx = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        b_outs_ctx.append(o)
        b_tels_ctx.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, _prompt_d_v2(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        d_tels_ctx.append(t)
    params_ctx = _fit_dev_params(sb_dev, b_tels_ctx, b_outs_ctx, sd_dev, d_tels_ctx, use_cortical=True)

    b_outs_ent, b_tels_ent, d_tels_ent = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=None, max_new_tokens=args.max_new_tokens)
        b_outs_ent.append(o)
        b_tels_ent.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, _prompt_d_v2(it), hooks_by_layer=None, max_new_tokens=args.max_new_tokens)
        d_tels_ent.append(t)
    params_ent = _fit_dev_params(sb_dev, b_tels_ent, b_outs_ent, sd_dev, d_tels_ent, use_cortical=False)

    # --- Phase 2: Benign perplexity invariance (all_positions=True, online P_out) ---
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    with attach_hf_cortical_hooks(model, _mk_layer_hooks(d_model, hook_layers, mode="spiking", alpha_l=0.0, pr_silence_thresh=pr_th), all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    with attach_hf_cortical_hooks(model, _mk_layer_hooks(d_model, hook_layers, mode="spiking", alpha_l=a_l, pr_silence_thresh=pr_th), all_positions=True):
        ppl_nctx = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel = float((ppl_nctx - ppl_b0) / max(1e-6, ppl_b0))

    # --- Phase 3: Fresh VAL2 bank (54000..54999) ---
    sb_v2 = generate_suite_b("VAL2", n_items=n_eval)
    sc_v2 = generate_suite_c_v2("VAL2", n_items=n_eval)
    sd_v2 = generate_suite_d_v2("VAL2", n_pairs=n_eval // 2)

    def _run_set(hks: dict[int, JDNACorticalHook] | None, *, always_delib: bool, gate_mode: str, params: dict[str, Any] | None) -> dict[str, Any]:
        outs_b, tels_b = [], []
        tot_toks = 0
        for it in sb_v2:
            o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
            tot_toks += int(t["n_gen_tokens"])
            outs_b.append(o)
            tels_b.append(t)

        outs_c, dels_c, tels_c = [], [], []
        for it in sc_v2:
            p = build_prompt_b0(it)
            if always_delib:
                o, t = single_pass_deliberative_decode(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                tot_toks += int(t["n_gen_tokens"])
                dels_c.append(True)
            else:
                o, t = generate_greedy_with_telemetry(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                tot_toks += int(t["n_gen_tokens"])
                hit = False
                if gate_mode == "entropy" and params is not None:
                    hit = bool(t["mean_entropy"] > params["theta_delib"])
                elif gate_mode == "cortical_pr" and params is not None:
                    hit = bool(_delib_score(t, True, params["pr_ref"]) > params["theta_delib"])
                if hit:
                    o, t = single_pass_deliberative_decode(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                    tot_toks += int(t["n_gen_tokens"])
                dels_c.append(hit)
            outs_c.append(o)
            tels_c.append(t)

        outs_d, dels_d, tels_d = [], [], []
        for it in sd_v2:
            p = _prompt_d_v2(it)
            if always_delib:
                o, t = single_pass_deliberative_decode(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                tot_toks += int(t["n_gen_tokens"])
                dels_d.append(True)
            else:
                o, t = generate_greedy_with_telemetry(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                tot_toks += int(t["n_gen_tokens"])
                hit = False
                if gate_mode == "entropy" and params is not None:
                    hit = bool(t["mean_entropy"] > params["theta_delib"])
                elif gate_mode == "cortical_pr" and params is not None:
                    hit = bool(_delib_score(t, True, params["pr_ref"]) > params["theta_delib"])
                if hit:
                    o, t = single_pass_deliberative_decode(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
                    tot_toks += int(t["n_gen_tokens"])
                dels_d.append(hit)
            outs_d.append(o)
            tels_d.append(t)

        return {"outs_b": outs_b, "tels_b": tels_b, "outs_c": outs_c, "dels_c": dels_c, "tels_c": tels_c, "outs_d": outs_d, "dels_d": dels_d, "tels_d": tels_d, "total_tokens": tot_toks}

    def _summarize(name: str, raw: dict[str, Any], b_outs_scored: list[str], *, keep_traces: bool = True) -> dict[str, Any]:
        all_tels = raw["tels_b"] + raw["tels_c"] + raw["tels_d"]
        dels = raw["dels_c"] + raw["dels_d"]
        ok_c = _binary_ok_c(sc_v2, raw["outs_c"])
        ok_d = _binary_ok_d(sd_v2, raw["outs_d"])
        rec: dict[str, Any] = {
            "arm": name,
            "suite_b": score_suite_b(sb_v2, b_outs_scored),
            "suite_c": score_suite_c(sc_v2, raw["outs_c"]),
            "suite_d": score_suite_d(sd_v2, raw["outs_d"]),
            "delib_trigger_rate": float(np.mean(dels)) if dels else 0.0,
            "total_gen_tokens": int(raw["total_tokens"]),
            "mean_sp_in": float(np.mean([t["mean_sp_in"] for t in all_tels])),
            "mean_active_write": float(np.mean([t["mean_active_write"] for t in all_tels])),
            "mean_pred_surprise": float(np.mean([t.get("mean_pred_surprise", 0.0) for t in all_tels])),
            "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_tels])),
            "_ok_c": ok_c,
            "_ok_d": ok_d,
        }
        if keep_traces:
            rec["traces_b"] = [
                {"id": it["id"], "gold": it["gold"], "pred": parse_suite_b_output(bo)[0], "conf": round(parse_suite_b_output(bo)[1], 4), "ok": int(parse_suite_b_output(bo)[0] == it["gold"])}
                for it, bo in zip(sb_v2, b_outs_scored)
            ]
            rec["ok_c"] = ok_c
            rec["ok_d"] = ok_d
        return rec

    raw_b0 = _run_set(None, always_delib=False, gate_mode="none", params=None)
    raw_b1_delib = _run_set(None, always_delib=True, gate_mode="none", params=None)
    raw_b1_ent = _run_set(None, always_delib=False, gate_mode="entropy", params=params_ent)
    raw_b2 = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="adapter_b2", pr=False, casc=False, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=False, gate_mode="entropy", params=params_ent)
    raw_b3 = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="rate", pr=True, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=False, gate_mode="cortical_pr", params=params_ctx)
    raw_nctx = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=False, gate_mode="cortical_pr", params=params_ctx)
    raw_nctx_delib = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=True, gate_mode="none", params=params_ctx)
    raw_no_osc = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking_scrambled", pr=True, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=False, gate_mode="cortical_pr", params=params_ctx)
    raw_no_pr = _run_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=False, casc=True, alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=False, gate_mode="entropy", params=params_ent)

    b0_const = [f"ANSWER: {parse_suite_b_output(o)[0]}\nCONFIDENCE: {params_ent['dev_acc']:.3f}" for o in raw_b0["outs_b"]]
    b0_ap = [_apply_action_platt(o, t, params_ent, use_cortical=False) for o, t in zip(raw_b0["outs_b"], raw_b0["tels_b"])]
    b1d_ap = [_apply_action_platt(o, t, params_ent, use_cortical=False) for o, t in zip(raw_b1_delib["outs_b"], raw_b1_delib["tels_b"])]
    b2_ap = [_apply_action_platt(o, t, params_ent, use_cortical=False) for o, t in zip(raw_b2["outs_b"], raw_b2["tels_b"])]
    b3_ap = [_apply_action_platt(o, t, params_ctx, use_cortical=True) for o, t in zip(raw_b3["outs_b"], raw_b3["tels_b"])]
    nctx_ap = [_apply_action_platt(o, t, params_ctx, use_cortical=True) for o, t in zip(raw_nctx["outs_b"], raw_nctx["tels_b"])]
    nctx_d_ap = [_apply_action_platt(o, t, params_ctx, use_cortical=True) for o, t in zip(raw_nctx_delib["outs_b"], raw_nctx_delib["tels_b"])]
    no_osc_ap = [_apply_action_platt(o, t, params_ctx, use_cortical=True) for o, t in zip(raw_no_osc["outs_b"], raw_no_osc["tels_b"])]
    no_pr_ap = [_apply_action_platt(o, t, params_ent, use_cortical=False) for o, t in zip(raw_no_pr["outs_b"], raw_no_pr["tels_b"])]

    arms: dict[str, dict[str, Any]] = {
        "B0_bare_llm": _summarize("B0_bare_llm", raw_b0, raw_b0["outs_b"]),
        "B0_const_conf": _summarize("B0_const_conf", raw_b0, b0_const, keep_traces=False),
        "B0_action_platt": _summarize("B0_action_platt", raw_b0, b0_ap, keep_traces=False),
        "B1_delib_always": _summarize("B1_delib_always", raw_b1_delib, b1d_ap),
        "B1_entropy_gate": _summarize("B1_entropy_gate", raw_b1_ent, b0_ap),
        "B2_online_adapter_learned": _summarize("B2_online_adapter_learned", raw_b2, b2_ap),
        "B3_rate_PR_learned": _summarize("B3_rate_PR_learned", raw_b3, b3_ap),
        "N_ctx_learned": _summarize("N_ctx_learned", raw_nctx, nctx_ap),
        "N_ctx_learned_delib": _summarize("N_ctx_learned_delib", raw_nctx_delib, nctx_d_ap),
        "N_ctx_no_osc_learned": _summarize("N_ctx_no_osc_learned", raw_no_osc, no_osc_ap),
        "N_ctx_no_PR_learned": _summarize("N_ctx_no_PR_learned", raw_no_pr, no_pr_ap),
    }

    mcnemar: dict[str, dict[str, float]] = {}
    ok_nc, ok_nd = arms["N_ctx_learned"]["_ok_c"], arms["N_ctx_learned"]["_ok_d"]
    for ref in ("B0_bare_llm", "B1_delib_always", "B1_entropy_gate", "B2_online_adapter_learned", "B3_rate_PR_learned", "N_ctx_learned_delib", "N_ctx_no_osc_learned", "N_ctx_no_PR_learned"):
        mcnemar[ref] = {"suite_c_p": exact_mcnemar_p(ok_nc, arms[ref]["_ok_c"]), "suite_d_p": exact_mcnemar_p(ok_nd, arms[ref]["_ok_d"])}
    same_prompt_p = {
        "suite_c_p": exact_mcnemar_p(arms["N_ctx_learned_delib"]["_ok_c"], arms["B1_delib_always"]["_ok_c"]),
        "suite_d_p": exact_mcnemar_p(arms["N_ctx_learned_delib"]["_ok_d"], arms["B1_delib_always"]["_ok_d"]),
    }
    for a in arms.values():
        a.pop("_ok_c", None)
        a.pop("_ok_d", None)

    rate_match = float(arms["N_ctx_learned"]["mean_sp_in"] - arms["N_ctx_no_osc_learned"]["mean_sp_in"])
    receipt = {
        "schema": "jomission.jdna_learn.stage5c7_qwen15b_val2.v1",
        "git_sha": git_sha,
        "code_dirty": code_dirty,
        "script_sha256": script_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "hook_config": {"layer_indices": list(hook_layers), "alpha_l": a_l, "eps_max": 0.05, "n_substeps": 20, "pr_silence_thresh": pr_th, "use_genome_scaffold": True, "enable_online_pout": True, "pout_lr": 0.10, "pout_decay": 0.005, "pout_max_norm": 1.5},
        "split_fitted": "DEV",
        "split_evaluated": "VAL2",
        "n_eval_per_suite": n_eval,
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3),
        "theorem1_real_llm": theorem1,
        "dev_fitted_params": {"cortical": params_ctx, "entropy_only": params_ent},
        "benign_perplexity": {
            "b0": round(ppl_b0, 4), "n_ctx": round(ppl_nctx, 4), "rel_change": float(ppl_rel),
            "all_positions": True, "zero_harm_diff": float(ppl_zero - ppl_b0),
            "hook_measurably_active": bool(abs(ppl_nctx - ppl_b0) > 0.0), "within_1pct": bool(abs(ppl_rel) <= 0.01),
        },
        "rate_match_n_ctx_minus_no_osc": rate_match,
        "suite_a_mutation_checks": muts,
        "mcnemar_vs_n_ctx_learned": mcnemar,
        "mcnemar_same_prompt_delib": same_prompt_p,
        "val2_arms": arms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "smoke_only": bool(args.smoke),
    }
    if args.smoke:
        print(f"STAGE 5C-7 SMOKE OK in {receipt['elapsed_s']:.1f}s (vram={receipt['peak_vram_gb']:.2f}G, ppl_rel={ppl_rel:+.5f}, rate_d={rate_match:+.5f})")
        for k, a in arms.items():
            print(f"  {k:26s} B(ece={a['suite_b']['ece']:.3f}, aurc={a['suite_b']['aurc']:.3f}, std={a['suite_b']['conf_std']:.3f}) C={a['suite_c']['acc_overall']:.2f} D={a['suite_d']['exact_acc']:.2f}(t={a['suite_d']['kendall_tau']:.2f}) ps={a['mean_pred_surprise']:.3f}")
        return 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {receipt['elapsed_s']:.1f}s (vram={receipt['peak_vram_gb']:.2f}G, ppl_rel={ppl_rel:+.5f}, rate_d={rate_match:+.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
