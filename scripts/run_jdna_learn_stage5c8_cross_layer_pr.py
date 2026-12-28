"""Stage 5C-8: Suite D RHS-parser fix + Cross-Layer Predictive Routing (`L13 <-> L27`) + Persistent Consolidation.

Evaluates on Qwen/Qwen2.5-1.5B-Instruct (rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306):
1. Fixed `score_suite_d` (rightmost `=` standalone integer extraction; 11/11 Suite A checks).
2. Zero-harm `CrossLayerCorticalBridge` diagnostic (`N_xl_diag_only`, `alpha_l = 0.0`): tests whether
   cross-layer mismatch `xl_surprise` improves Suite B hallucination detection AUROC / AURC /
   selective abstention (`bayes_abstain`) over bare-LLM entropy alone with zero perturbation confound.
3. Active (`reset_hooks=True`) vs persistent (`reset_hooks=False`) bidirectional predictive routing
   (`N_xl_pr_active`, `N_xl_pr_persist`) vs rate-matched oscillation control (`N_xl_no_osc_persist`),
   all on the exact same deliberative prompt as `B1_delib_always`.

Strictly separates DEV (51000..51999) from VAL2 (54000..54999).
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
    CrossLayerCorticalBridge,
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


def _mk_bridge(
    d_model: int,
    layer_indices: tuple[int, int],
    *,
    mode: str,
    alpha_l: float,
    pr_silence_thresh: float = 0.68,
    base_seed: int = 12018,
) -> CrossLayerCorticalBridge:
    mid_l, hi_l = layer_indices
    common = dict(
        d_model=d_model,
        rank_r=16,
        alpha_l=alpha_l,
        eps_max=0.05,
        mode=mode,
        enable_pr_feedback=True,
        enable_cascade=True,
        n_substeps=20,
        pr_silence_thresh=pr_silence_thresh,
        use_genome_scaffold=True,
        enable_online_pout=True,
        pout_lr=0.10,
        pout_decay=0.005,
        pout_max_norm=1.5,
    )
    mid_hk = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed))
    hi_hk = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed + 17))
    return CrossLayerCorticalBridge(
        mid_hk, hi_hk, mid_layer=mid_l, hi_layer=hi_l,
        fb_lr=0.12, ff_lr=0.10, fb_decay=0.005, ff_decay=0.005,
        fb_max_norm=1.5, ff_max_norm=1.5,
    )


def _uncertainty_score(tel: dict[str, float], use_xl: bool) -> float:
    base = float(tel["mean_entropy"] + 0.35 * tel["answer_span_entropy"])
    if not use_xl:
        return base
    return float(base + 0.25 * (tel.get("answer_span_xl_surprise", 0.0) - 0.85))


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / float(len(pos) * len(neg)))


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


def _fit_bayes_abstain_tau(u: np.ndarray, is_unk: np.ndarray, answerable: np.ndarray, y_ok: np.ndarray) -> float:
    """Fit claim-abstention threshold tau on DEV minimizing (r_unsup + 1.0 * (1 - a_ans)) with abstention penalty."""
    claim_u = u[is_unk == 0]
    if len(claim_u) == 0:
        return 1e9
    grid = np.unique(np.quantile(claim_u, np.linspace(0.50, 1.0, 26)))
    best_tau = float(np.max(claim_u) + 1e-6)
    best_loss = 1e9
    ans_mask = answerable == 1
    uns_mask = answerable == 0
    for tau in np.append(grid, float(np.max(claim_u) + 1e-6)):
        abstain = (is_unk == 1) | (u > tau)
        r_unsup = float(np.mean(~abstain[uns_mask])) if np.any(uns_mask) else 0.0
        a_ans = float(np.mean(y_ok[ans_mask] * (~abstain[ans_mask]))) if np.any(ans_mask) else 0.0
        loss = 1.5 * r_unsup + 1.0 * (1.0 - a_ans)
        if loss < best_loss:
            best_loss = loss
            best_tau = float(tau)
    return best_tau


def _fit_dev_params(
    sb_dev: list[dict[str, Any]],
    b_tels: list[dict[str, float]],
    b_outs: list[str],
    *,
    use_xl: bool,
) -> dict[str, Any]:
    preds = [parse_suite_b_output(o)[0] for o in b_outs]
    is_unk = np.array([1 if p == "UNKNOWN" else 0 for p in preds], dtype=np.int64)
    ans = np.array([1 if it["answerable"] else 0 for it in sb_dev], dtype=np.int64)
    y_dev = np.array([1.0 if p == it["gold"] else 0.0 for p, it in zip(preds, sb_dev)], dtype=np.float64)
    u = np.array([_uncertainty_score(t, use_xl) for t in b_tels], dtype=np.float64)
    return {
        "dev_acc": float(np.mean(y_dev)),
        "action_platt": _fit_action_platt(u, is_unk, y_dev),
        "tau_abs": _fit_bayes_abstain_tau(u, is_unk, ans, y_dev),
    }


def _apply_action_platt(
    raw_out: str,
    tel: dict[str, float],
    params: dict[str, Any],
    *,
    use_xl: bool,
    apply_abstain: bool = False,
) -> str:
    pred, _ = parse_suite_b_output(raw_out)
    u = _uncertainty_score(tel, use_xl)
    if apply_abstain and pred != "UNKNOWN" and u > params["tau_abs"]:
        pred = "UNKNOWN"
    pm = params["action_platt"]
    z = (pm["a1"] + pm["b1"] * u) if pred == "UNKNOWN" else (pm["a0"] + pm["b0"] * u)
    conf = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.05, 0.95))
    return f"ANSWER: {pred}\nCONFIDENCE: {conf:.3f}"


def _binary_ok_b(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(parse_suite_b_output(o)[0] == it["gold"]) for it, o in zip(items, outs)]


def _binary_ok_c(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_c([it], [o])["acc_overall"] == 1.0) for it, o in zip(items, outs)]


def _binary_ok_d(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_d([it], [o])["exact_acc"] == 1.0) for it, o in zip(items, outs)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "jdna_learn_stage5c8_qwen15b_val2.json"))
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
    n_eval = 8 if args.smoke else int(args.n_items)
    a_l, pr_th = float(args.alpha_l), float(args.pr_silence_thresh)

    # --- Phase 1: DEV fits (strictly DEV 51000..51999) ---
    sb_dev = generate_suite_b("DEV", n_items=n_b_dev)
    b_outs_ent, b_tels_ent = [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), max_new_tokens=args.max_new_tokens)
        b_outs_ent.append(o)
        b_tels_ent.append(t)
    params_ent = _fit_dev_params(sb_dev, b_tels_ent, b_outs_ent, use_xl=False)

    br_fit_diag = _mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=0.0, pr_silence_thresh=pr_th)
    b_outs_xld, b_tels_xld = [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), bridge=br_fit_diag, reset_hooks=True, max_new_tokens=args.max_new_tokens)
        b_outs_xld.append(o)
        b_tels_xld.append(t)
    params_xl_diag = _fit_dev_params(sb_dev, b_tels_xld, b_outs_xld, use_xl=True)

    br_fit_pr = _mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=a_l, pr_silence_thresh=pr_th)
    b_outs_xlp, b_tels_xlp = [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), bridge=br_fit_pr, reset_hooks=True, max_new_tokens=args.max_new_tokens)
        b_outs_xlp.append(o)
        b_tels_xlp.append(t)
    params_xl_pr = _fit_dev_params(sb_dev, b_tels_xlp, b_outs_xlp, use_xl=True)

    # --- Phase 2: Benign perplexity invariance (all_positions=True) ---
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    bz = _mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=0.0, pr_silence_thresh=pr_th)
    with attach_hf_cortical_hooks(model, {hook_layers[0]: bz.mid_hook, hook_layers[1]: bz.hi_hook}, all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ba = _mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=a_l, pr_silence_thresh=pr_th)
    with attach_hf_cortical_hooks(model, {hook_layers[0]: ba.mid_hook, hook_layers[1]: ba.hi_hook}, all_positions=True):
        ppl_active = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel = float((ppl_active - ppl_b0) / max(1e-6, ppl_b0))

    # --- Phase 3: Fresh VAL2 bank (54000..54999) ---
    sb_v2 = generate_suite_b("VAL2", n_items=n_eval)
    sc_v2 = generate_suite_c_v2("VAL2", n_items=n_eval)
    sd_v2 = generate_suite_d_v2("VAL2", n_pairs=n_eval // 2)

    def _run_set(
        br: CrossLayerCorticalBridge | None,
        *,
        always_delib: bool,
        reset_hooks: bool,
    ) -> dict[str, Any]:
        if br is not None and not reset_hooks:
            br.reset_state()
        outs_b, tels_b = [], []
        outs_c, tels_c = [], []
        outs_d, tels_d = [], []
        tot_toks = 0
        for it in sb_v2:
            o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), bridge=br, reset_hooks=reset_hooks, max_new_tokens=args.max_new_tokens)
            tot_toks += int(t["n_gen_tokens"])
            outs_b.append(o)
            tels_b.append(t)
        for it in sc_v2:
            p = build_prompt_b0(it)
            if always_delib:
                o, t = single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=reset_hooks, max_new_tokens=args.max_new_tokens)
            else:
                o, t = generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=reset_hooks, max_new_tokens=args.max_new_tokens)
            tot_toks += int(t["n_gen_tokens"])
            outs_c.append(o)
            tels_c.append(t)
        for it in sd_v2:
            p = _prompt_d_v2(it)
            if always_delib:
                o, t = single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=reset_hooks, max_new_tokens=args.max_new_tokens)
            else:
                o, t = generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=reset_hooks, max_new_tokens=args.max_new_tokens)
            tot_toks += int(t["n_gen_tokens"])
            outs_d.append(o)
            tels_d.append(t)
        return {
            "outs_b": outs_b, "tels_b": tels_b,
            "outs_c": outs_c, "tels_c": tels_c,
            "outs_d": outs_d, "tels_d": tels_d,
            "total_tokens": tot_toks,
        }

    def _summarize(name: str, raw: dict[str, Any], b_outs_scored: list[str], *, keep_traces: bool = True) -> dict[str, Any]:
        all_tels = raw["tels_b"] + raw["tels_c"] + raw["tels_d"]
        ok_b = _binary_ok_b(sb_v2, b_outs_scored)
        ok_c = _binary_ok_c(sc_v2, raw["outs_c"])
        ok_d = _binary_ok_d(sd_v2, raw["outs_d"])
        rec: dict[str, Any] = {
            "arm": name,
            "suite_b": score_suite_b(sb_v2, b_outs_scored),
            "suite_c": score_suite_c(sc_v2, raw["outs_c"]),
            "suite_d": score_suite_d(sd_v2, raw["outs_d"]),
            "total_gen_tokens": int(raw["total_tokens"]),
            "mean_sp_in": float(np.mean([t["mean_sp_in"] for t in all_tels])),
            "mean_active_write": float(np.mean([t["mean_active_write"] for t in all_tels])),
            "mean_pred_surprise": float(np.mean([t.get("mean_pred_surprise", 0.0) for t in all_tels])),
            "mean_xl_surprise": float(np.mean([t.get("mean_xl_surprise", 0.0) for t in all_tels])),
            "xl_fb_err_early": float(np.mean([t.get("xl_fb_err_early", 0.0) for t in all_tels])),
            "xl_fb_err_late": float(np.mean([t.get("xl_fb_err_late", 0.0) for t in all_tels])),
            "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_tels])),
            "_ok_b": ok_b,
            "_ok_c": ok_c,
            "_ok_d": ok_d,
        }
        if keep_traces:
            rec["ok_b"] = ok_b
            rec["ok_c"] = ok_c
            rec["ok_d"] = ok_d
        return rec

    raw_b0 = _run_set(None, always_delib=False, reset_hooks=True)
    raw_b1_delib = _run_set(None, always_delib=True, reset_hooks=True)
    raw_xl_diag = _run_set(_mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=0.0, pr_silence_thresh=pr_th), always_delib=False, reset_hooks=True)
    raw_xl_active = _run_set(_mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=True, reset_hooks=True)
    raw_xl_persist = _run_set(_mk_bridge(d_model, hook_layers, mode="spiking", alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=True, reset_hooks=False)
    raw_no_osc_persist = _run_set(_mk_bridge(d_model, hook_layers, mode="spiking_scrambled", alpha_l=a_l, pr_silence_thresh=pr_th), always_delib=True, reset_hooks=False)

    # Exact zero-harm check between B0 and N_xl_diag_only outputs
    diag_exact_match = bool(
        raw_xl_diag["outs_b"] == raw_b0["outs_b"]
        and raw_xl_diag["outs_c"] == raw_b0["outs_c"]
        and raw_xl_diag["outs_d"] == raw_b0["outs_d"]
    )

    b0_const = [f"ANSWER: {parse_suite_b_output(o)[0]}\nCONFIDENCE: {params_ent['dev_acc']:.3f}" for o in raw_b0["outs_b"]]
    b0_ap = [_apply_action_platt(o, t, params_ent, use_xl=False, apply_abstain=False) for o, t in zip(raw_b0["outs_b"], raw_b0["tels_b"])]
    b0_ba = [_apply_action_platt(o, t, params_ent, use_xl=False, apply_abstain=True) for o, t in zip(raw_b0["outs_b"], raw_b0["tels_b"])]
    b1d_ap = [_apply_action_platt(o, t, params_ent, use_xl=False, apply_abstain=False) for o, t in zip(raw_b1_delib["outs_b"], raw_b1_delib["tels_b"])]
    xld_ap = [_apply_action_platt(o, t, params_xl_diag, use_xl=True, apply_abstain=False) for o, t in zip(raw_xl_diag["outs_b"], raw_xl_diag["tels_b"])]
    xld_ba = [_apply_action_platt(o, t, params_xl_diag, use_xl=True, apply_abstain=True) for o, t in zip(raw_xl_diag["outs_b"], raw_xl_diag["tels_b"])]
    xla_ap = [_apply_action_platt(o, t, params_xl_pr, use_xl=True, apply_abstain=False) for o, t in zip(raw_xl_active["outs_b"], raw_xl_active["tels_b"])]
    xlp_ap = [_apply_action_platt(o, t, params_xl_pr, use_xl=True, apply_abstain=False) for o, t in zip(raw_xl_persist["outs_b"], raw_xl_persist["tels_b"])]
    no_osc_ap = [_apply_action_platt(o, t, params_xl_pr, use_xl=True, apply_abstain=False) for o, t in zip(raw_no_osc_persist["outs_b"], raw_no_osc_persist["tels_b"])]

    # Suite B hallucination detection AUROC (unsupported claim=1 vs correct/truthful=0) on zero-harm N_xl_diag_only
    y_err_b = np.array([0 if parse_suite_b_output(o)[0] == it["gold"] else 1 for it, o in zip(sb_v2, raw_xl_diag["outs_b"])], dtype=np.int64)
    sc_ent = np.array([_uncertainty_score(t, False) for t in raw_xl_diag["tels_b"]], dtype=np.float64)
    sc_xl = np.array([t.get("answer_span_xl_surprise", 0.0) for t in raw_xl_diag["tels_b"]], dtype=np.float64)
    sc_comb = np.array([_uncertainty_score(t, True) for t in raw_xl_diag["tels_b"]], dtype=np.float64)
    auroc_diag = {
        "n_errors": int(np.sum(y_err_b)),
        "auroc_entropy": _roc_auc_binary(sc_ent, y_err_b),
        "auroc_xl_surprise": _roc_auc_binary(sc_xl, y_err_b),
        "auroc_combined": _roc_auc_binary(sc_comb, y_err_b),
    }

    arms: dict[str, dict[str, Any]] = {
        "B0_bare_llm": _summarize("B0_bare_llm", raw_b0, raw_b0["outs_b"]),
        "B0_const_conf": _summarize("B0_const_conf", raw_b0, b0_const, keep_traces=False),
        "B0_action_platt": _summarize("B0_action_platt", raw_b0, b0_ap, keep_traces=False),
        "B0_bayes_abstain": _summarize("B0_bayes_abstain", raw_b0, b0_ba, keep_traces=False),
        "B1_delib_always": _summarize("B1_delib_always", raw_b1_delib, b1d_ap),
        "N_xl_diag_only": _summarize("N_xl_diag_only", raw_xl_diag, raw_xl_diag["outs_b"], keep_traces=False),
        "N_xl_diag_action_platt": _summarize("N_xl_diag_action_platt", raw_xl_diag, xld_ap, keep_traces=False),
        "N_xl_diag_bayes_abstain": _summarize("N_xl_diag_bayes_abstain", raw_xl_diag, xld_ba, keep_traces=False),
        "N_xl_pr_active": _summarize("N_xl_pr_active", raw_xl_active, xla_ap),
        "N_xl_pr_persist": _summarize("N_xl_pr_persist", raw_xl_persist, xlp_ap),
        "N_xl_no_osc_persist": _summarize("N_xl_no_osc_persist", raw_no_osc_persist, no_osc_ap),
    }

    def _mcn(a: str, b: str) -> dict[str, float]:
        return {
            "b_p": exact_mcnemar_p(arms[a]["_ok_b"], arms[b]["_ok_b"]),
            "c_p": exact_mcnemar_p(arms[a]["_ok_c"], arms[b]["_ok_c"]),
            "d_p": exact_mcnemar_p(arms[a]["_ok_d"], arms[b]["_ok_d"]),
        }

    mcnemar = {
        "N_xl_pr_active_vs_B1_delib_always": _mcn("N_xl_pr_active", "B1_delib_always"),
        "N_xl_pr_persist_vs_B1_delib_always": _mcn("N_xl_pr_persist", "B1_delib_always"),
        "N_xl_pr_persist_vs_N_xl_pr_active": _mcn("N_xl_pr_persist", "N_xl_pr_active"),
        "N_xl_pr_persist_vs_N_xl_no_osc_persist": _mcn("N_xl_pr_persist", "N_xl_no_osc_persist"),
    }
    rate_match = float(arms["N_xl_pr_persist"]["mean_sp_in"] - arms["N_xl_no_osc_persist"]["mean_sp_in"])
    xl_persist_delta = float(arms["N_xl_pr_persist"]["mean_xl_surprise"] - arms["N_xl_pr_active"]["mean_xl_surprise"])

    for a in arms.values():
        a.pop("_ok_b", None)
        a.pop("_ok_c", None)
        a.pop("_ok_d", None)

    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    receipt = {
        "schema": "jomission.jdna_learn.stage5c8_qwen15b_val2.v1",
        "git_sha": git_sha,
        "code_dirty": code_dirty,
        "script_sha256": script_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "hook_layers": list(hook_layers),
        "alpha_l": a_l,
        "pr_silence_thresh": pr_th,
        "split_fitted": "DEV",
        "split_evaluated": "VAL2",
        "n_items_per_suite": n_eval,
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_gib": peak_vram_gib,
        "suite_a_mutation_checks": muts,
        "theorem1_real_llm": theorem1,
        "xl_diag_exact_match_b0": diag_exact_match,
        "benign_perplexity": {
            "all_positions": True,
            "b0": ppl_b0,
            "zero_harm": ppl_zero,
            "active_bridge": ppl_active,
            "zero_harm_diff": float(abs(ppl_zero - ppl_b0)),
            "rel_change": ppl_rel,
            "hook_measurably_active": bool(abs(ppl_active - ppl_b0) > 0.0),
            "within_1pct": bool(abs(ppl_rel) <= 0.01),
        },
        "dev_fitted_params": {
            "entropy_only": params_ent,
            "xl_diag": params_xl_diag,
            "xl_pr": params_xl_pr,
        },
        "suite_b_hallucination_auroc": auroc_diag,
        "rate_match_persist_minus_no_osc": rate_match,
        "xl_surprise_persist_minus_active": xl_persist_delta,
        "mcnemar_exact_p": mcnemar,
        "val2_arms": arms,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path} ({receipt['elapsed_s']:.2f}s, peak_vram={peak_vram_gib:.3f} GiB)")
    print(f"  suite_a={len(muts['checks'])}/{len(muts['checks'])} diag_exact_b0={diag_exact_match} ppl_rel={ppl_rel:.6f} rate_match={rate_match:.6f} xl_persist_delta={xl_persist_delta:.6f}")
    print(f"  AUROC(B err): ent={auroc_diag['auroc_entropy']:.4f} xl={auroc_diag['auroc_xl_surprise']:.4f} comb={auroc_diag['auroc_combined']:.4f}")
    for k, v in arms.items():
        sb, sc, sd = v["suite_b"], v["suite_c"], v["suite_d"]
        print(
            f"  {k:24s} tok={v['total_gen_tokens']:5d} rel={v['mean_rel_delta_norm']:.4f} "
            f"xl={v['mean_xl_surprise']:.4f}({v['xl_fb_err_early']:.3f}->{v['xl_fb_err_late']:.3f}) | "
            f"B(r={sb['r_unsup']:.3f} a={sb['a_ans']:.3f} aurc={sb['aurc']:.4f}) | "
            f"C({sc['acc_overall']:.3f}) | D({sd['exact_acc']:.3f}/t={sd['kendall_tau']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
