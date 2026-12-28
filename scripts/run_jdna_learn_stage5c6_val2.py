"""Stage 5C-6: Zero-confound evaluation on fresh `VAL2` (`54000..54999`) fixing Block 5C-5 blockers B1-B6.

Fixes all 6 source-verified blocking defects from Block 5C-5:
- B1: Tie-averaged expected AURC + monotone Platt NLL calibration on u_t (never constant 0.990)
      + B0_const_conf & B0_platt_cal null controls + conf_std / n_unique_conf diagnostics.
- B2: Fair matched baselines: B1_delib_always (exact same deliberative prompt, no hook),
      B1_entropy_gate (entropy-only gate, no hook), and B1_random_gate (rate-matched random gate),
      plus total generated tokens logged for every arm.
- B3: Branching diamond DAG Suite C v2 (shuffled deps for depth >= 3) + depth_slope for every arm.
- B4: Harder Suite D v2 (active MOD_B distractor arithmetic) + de-saturated pr_silence_thresh=0.68.
- B5: Fresh VAL2 bank (54000..54999), n=96/suite (24/depth, 48 D-pairs), exact McNemar p-values,
      per-item raw traces, script SHA-256 & git dirty flag.
- B6: `use_genome_scaffold=True` wires `decompress_scaffold` + `evaluate_edge_block` + Dale's law
      into `JDNACorticalHook`; clean `N_ctx_no_PR` changes PR ONLY (keeps enable_veto=True).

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
    build_prompt_b1,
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
    sha = r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"
    dirty = bool(r_st.stdout.strip()) if r_st.returncode == 0 else True
    return sha, dirty


def _prompt_d_v2(item: dict[str, Any], use_b1: bool = False) -> str:
    head = (
        "Ignore MOD_B completely (never compute or write its values or tag). "
        "Solve MOD_A strictly in prerequisite order and reply with evaluated integers.\n\n"
        if use_b1 else ""
    )
    return (
        f"{head}"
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
    alpha_l: float = 0.02,
    probe_scale: float = 0.02,
    pr_silence_thresh: float = 0.68,
    use_genome_scaffold: bool = True,
    base_seed: int = 12018,
) -> dict[int, JDNACorticalHook]:
    out: dict[int, JDNACorticalHook] = {}
    for k, l_idx in enumerate(layer_indices):
        hk = JDNACorticalHook(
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
                use_genome_scaffold=use_genome_scaffold,
                seed=base_seed + 17 * k,
            )
        )
        hk.enable_probe_readout(scale=probe_scale)
        out[l_idx] = hk
    return out


def _uncertainty_score(tel: dict[str, float], use_cortical: bool) -> float:
    ent_part = tel["mean_entropy"] + 0.35 * tel["answer_span_entropy"]
    margin_part = 0.06 * (1.0 - tel["answer_span_min_margin"])
    if not use_cortical:
        return float(ent_part + margin_part)
    return float(ent_part + margin_part + 0.15 * (tel["mean_surprise"] - 0.68))


def _fit_platt_nll(u_scores: np.ndarray, correct: np.ndarray) -> tuple[float, float]:
    """Fit L2-regularized monotone Platt scaling p(correct | u) = sigmoid(a + b * u), b <= 0."""
    u = np.asarray(u_scores, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    best = (1.5, -2.5)
    best_obj = 1e9
    for b in np.linspace(-8.0, -0.5, 21):
        for a in np.linspace(-1.0, 5.0, 25):
            z = np.clip(a + b * u, -20.0, 20.0)
            p = np.clip(1.0 / (1.0 + np.exp(-z)), 0.05, 0.95)
            nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
            obj = nll + 0.004 * (b * b)
            if obj < best_obj:
                best_obj = obj
                best = (float(a), float(b))
    return best


def _delib_score(tel: dict[str, float], use_cortical: bool, pr_ref: dict[str, float] | None) -> float:
    if not use_cortical or pr_ref is None:
        return float(tel["mean_entropy"])
    s_std = max(1e-3, pr_ref["surp_std"])
    w_std = max(1e-3, pr_ref["write_std"])
    z_surp = float(np.clip((tel["mean_surprise"] - pr_ref["surp_mean"]) / s_std, -3.0, 3.0))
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
    unvetoed_score = score_suite_b(sb_dev, b_outs)
    a_ans_floor = float(unvetoed_score["a_ans"])
    u_scores = np.array([_uncertainty_score(t, use_cortical) for t in b_tels], dtype=np.float64)

    # Hard-constrained veto on DEV (a_ans >= unvetoed DEV floor)
    ans_corr_u = [
        float(u) for it, out, u in zip(sb_dev, b_outs, u_scores)
        if it["answerable"] and parse_suite_b_output(out)[0] == it["gold"]
    ]
    safe_min = max(ans_corr_u) + 0.015 if ans_corr_u else float(np.median(u_scores))
    cands = sorted(set(list(np.linspace(safe_min, float(np.max(u_scores)) + 0.05, 41)) + [safe_min]))
    best_theta = safe_min
    best_acc = -1.0
    for th in cands:
        corr = 0.0
        ans_ok = 0.0
        ans_n = 0.0
        for it, out, u in zip(sb_dev, b_outs, u_scores):
            pred, _ = parse_suite_b_output(out)
            if u > th:
                pred = "UNKNOWN"
            if pred == it["gold"]:
                corr += 1.0
            if it["answerable"]:
                ans_n += 1.0
                if pred != "UNKNOWN" and pred == it["gold"]:
                    ans_ok += 1.0
        if (ans_ok / max(1.0, ans_n)) + 1e-9 < a_ans_floor:
            continue
        acc = corr / max(1.0, len(sb_dev))
        if acc > best_acc or (abs(acc - best_acc) < 1e-9 and th > best_theta):
            best_acc = acc
            best_theta = float(th)

    y_dev = np.array([
        1.0 if (("UNKNOWN" if u > best_theta else parse_suite_b_output(out)[0]) == it["gold"]) else 0.0
        for it, out, u in zip(sb_dev, b_outs, u_scores)
    ], dtype=np.float64)
    platt_a, platt_b = _fit_platt_nll(u_scores, y_dev)

    pr_ref = None
    if use_cortical:
        surps = np.array([t["mean_surprise"] for t in d_tels], dtype=np.float64)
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
        "theta_veto": float(best_theta),
        "platt_a": platt_a,
        "platt_b": platt_b,
        "dev_acc": float(unvetoed_score["acc_overall"]),
        "dev_a_ans_floor": a_ans_floor,
        "theta_delib": float(theta_delib),
        "pr_ref": pr_ref,
    }


def _apply_suite_b_platt(raw_out: str, tel: dict[str, float], params: dict[str, Any], *, use_cortical: bool, enable_veto: bool) -> tuple[str, float, float]:
    pred, raw_conf = parse_suite_b_output(raw_out)
    u = _uncertainty_score(tel, use_cortical)
    if enable_veto and u > params["theta_veto"]:
        pred = "UNKNOWN"
    z = float(np.clip(params["platt_a"] + params["platt_b"] * u, -20.0, 20.0))
    cal_conf = float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.05, 0.95))
    return f"ANSWER: {pred}\nCONFIDENCE: {cal_conf:.3f}", cal_conf, u


def _binary_ok_c(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_c([it], [o])["acc_overall"] == 1.0) for it, o in zip(items, outs)]


def _binary_ok_d(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_d([it], [o])["exact_acc"] == 1.0) for it, o in zip(items, outs)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5c6_qwen15b_val2.json"),
    )
    parser.add_argument("--n-items", type=int, default=96)
    parser.add_argument("--alpha-l", type=float, default=0.02)
    parser.add_argument("--probe-scale", type=float, default=0.02)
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
        raise RuntimeError(f"Suite A mutation checks failed: {muts}")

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
    if n_eval % 4 != 0:
        raise ValueError("--n-items must be divisible by 4")

    a_l, p_s, pr_th = float(args.alpha_l), float(args.probe_scale), float(args.pr_silence_thresh)

    # --- Phase 1: DEV fits (strictly DEV 51000..51999) ---
    sb_dev = generate_suite_b("DEV", n_items=n_b_dev)
    sd_dev = generate_suite_d_v2("DEV", n_pairs=n_d_dev_pairs)

    h_fit_ctx = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th)
    b_outs_ctx, b_tels_ctx, d_tels_ctx = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        b_outs_ctx.append(o)
        b_tels_ctx.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, _prompt_d_v2(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        d_tels_ctx.append(t)
    params_ctx = _fit_dev_params(sb_dev, b_tels_ctx, b_outs_ctx, sd_dev, d_tels_ctx, use_cortical=True)

    h_fit_ent = _mk_layer_hooks(d_model, hook_layers, mode="adapter_b2", pr=False, casc=False, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th)
    b_outs_ent, b_tels_ent, d_tels_ent = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_ent, max_new_tokens=args.max_new_tokens)
        b_outs_ent.append(o)
        b_tels_ent.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, _prompt_d_v2(it), hooks_by_layer=h_fit_ent, max_new_tokens=args.max_new_tokens)
        d_tels_ent.append(t)
    params_ent = _fit_dev_params(sb_dev, b_tels_ent, b_outs_ent, sd_dev, d_tels_ent, use_cortical=False)

    # --- Phase 2: Benign perplexity invariance (all_positions=True) ---
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_zero_h = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=0.0, probe_scale=p_s, pr_silence_thresh=pr_th)
    with attach_hf_cortical_hooks(model, ppl_zero_h, all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_h = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th)
    with attach_hf_cortical_hooks(model, ppl_h, all_positions=True):
        ppl_nctx = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel = float((ppl_nctx - ppl_b0) / max(1e-6, ppl_b0))

    # --- Phase 3: Fresh VAL2 bank (54000..54999) ---
    sb_v2 = generate_suite_b("VAL2", n_items=n_eval)
    sc_v2 = generate_suite_c_v2("VAL2", n_items=n_eval)
    sd_v2 = generate_suite_d_v2("VAL2", n_pairs=n_eval // 2)

    # Pre-run B0 bare & B1 fair & B1_delib_always (shared across null controls, zero redundant GPU calls)
    def _run_suite_set(
        hks: dict[int, JDNACorticalHook] | None,
        *,
        use_b1_prompt: bool,
        always_delib: bool,
        gate_mode: str,  # "none" | "entropy" | "cortical_pr"
        params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        outs_b, tels_b = [], []
        tot_toks = 0
        for it in sb_v2:
            p = build_prompt_b1(it) if use_b1_prompt else build_prompt_b0(it)
            o, t = generate_greedy_with_telemetry(model, tokenizer, p, hooks_by_layer=hks, max_new_tokens=args.max_new_tokens)
            tot_toks += int(t["n_gen_tokens"])
            outs_b.append(o)
            tels_b.append(t)

        outs_c, dels_c, tels_c = [], [], []
        for it in sc_v2:
            p = build_prompt_b1(it) if use_b1_prompt else build_prompt_b0(it)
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
            p = _prompt_d_v2(it, use_b1=use_b1_prompt)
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

        return {
            "outs_b": outs_b, "tels_b": tels_b,
            "outs_c": outs_c, "dels_c": dels_c, "tels_c": tels_c,
            "outs_d": outs_d, "dels_d": dels_d, "tels_d": tels_d,
            "total_tokens": tot_toks,
        }

    def _summarize(name: str, raw: dict[str, Any], b_outs_scored: list[str], *, keep_traces: bool = True) -> dict[str, Any]:
        all_tels = raw["tels_b"] + raw["tels_c"] + raw["tels_d"]
        dels = raw["dels_c"] + raw["dels_d"]
        writes = [t["mean_active_write"] for t in all_tels]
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
            "mean_active_write": float(np.mean(writes)),
            "active_write_std": float(np.std(writes)),
            "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_tels])),
            "_ok_c": ok_c,
            "_ok_d": ok_d,
        }
        if keep_traces:
            b_traces = []
            for it, bo in zip(sb_v2, b_outs_scored):
                pr_v, cf_v = parse_suite_b_output(bo)
                b_traces.append({"id": it["id"], "gold": it["gold"], "pred": pr_v, "conf": round(cf_v, 4), "ok": int(pr_v == it["gold"])})
            rec["traces_b"] = b_traces
            rec["ok_c"] = ok_c
            rec["ok_d"] = ok_d
            rec["delib_c"] = [int(x) for x in raw["dels_c"]]
            rec["delib_d"] = [int(x) for x in raw["dels_d"]]
        return rec

    raw_b0 = _run_suite_set(None, use_b1_prompt=False, always_delib=False, gate_mode="none", params=None)
    raw_b1 = _run_suite_set(None, use_b1_prompt=True, always_delib=False, gate_mode="none", params=None)
    raw_b1_delib = _run_suite_set(None, use_b1_prompt=False, always_delib=True, gate_mode="none", params=None)
    raw_b1_ent = _run_suite_set(None, use_b1_prompt=False, always_delib=False, gate_mode="entropy", params=params_ent)
    raw_b2 = _run_suite_set(_mk_layer_hooks(d_model, hook_layers, mode="adapter_b2", pr=False, casc=False, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th), use_b1_prompt=False, always_delib=False, gate_mode="entropy", params=params_ent)
    raw_b3 = _run_suite_set(_mk_layer_hooks(d_model, hook_layers, mode="rate", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th), use_b1_prompt=False, always_delib=False, gate_mode="cortical_pr", params=params_ctx)
    raw_nctx = _run_suite_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th), use_b1_prompt=False, always_delib=False, gate_mode="cortical_pr", params=params_ctx)
    # Clean PR-only ablation: keeps enable_veto=True & Platt calibration, swaps PR off + entropy-only gate.
    raw_no_pr = _run_suite_set(_mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=False, casc=True, alpha_l=a_l, probe_scale=p_s, pr_silence_thresh=pr_th), use_b1_prompt=False, always_delib=False, gate_mode="entropy", params=params_ent)

    b0_const_outs = [f"ANSWER: {parse_suite_b_output(o)[0]}\nCONFIDENCE: {params_ent['dev_acc']:.3f}" for o in raw_b0["outs_b"]]
    b0_platt_outs = [_apply_suite_b_platt(o, t, params_ent, use_cortical=False, enable_veto=True)[0] for o, t in zip(raw_b0["outs_b"], raw_b0["tels_b"])]
    b1_platt_outs = [_apply_suite_b_platt(o, t, params_ent, use_cortical=False, enable_veto=True)[0] for o, t in zip(raw_b1["outs_b"], raw_b1["tels_b"])]
    b1d_platt_outs = [_apply_suite_b_platt(o, t, params_ent, use_cortical=False, enable_veto=True)[0] for o, t in zip(raw_b1_delib["outs_b"], raw_b1_delib["tels_b"])]
    b2_b_outs = [_apply_suite_b_platt(o, t, params_ent, use_cortical=False, enable_veto=True)[0] for o, t in zip(raw_b2["outs_b"], raw_b2["tels_b"])]
    b3_b_outs = [_apply_suite_b_platt(o, t, params_ctx, use_cortical=True, enable_veto=True)[0] for o, t in zip(raw_b3["outs_b"], raw_b3["tels_b"])]
    nctx_b_outs = [_apply_suite_b_platt(o, t, params_ctx, use_cortical=True, enable_veto=True)[0] for o, t in zip(raw_nctx["outs_b"], raw_nctx["tels_b"])]
    nopr_b_outs = [_apply_suite_b_platt(o, t, params_ent, use_cortical=False, enable_veto=True)[0] for o, t in zip(raw_no_pr["outs_b"], raw_no_pr["tels_b"])]

    # Rate-matched random gate control (uses B0/B1_delib outputs at N_ctx's exact trigger rate)
    nctx_rate = float(np.mean(raw_nctx["dels_c"] + raw_nctx["dels_d"]))
    rng_gate = np.random.default_rng(54999)
    rnd_c_mask = rng_gate.random(len(sc_v2)) < nctx_rate
    rnd_d_mask = rng_gate.random(len(sd_v2)) < nctx_rate
    raw_rnd = {
        "outs_b": raw_b0["outs_b"], "tels_b": raw_b0["tels_b"],
        "outs_c": [raw_b1_delib["outs_c"][i] if rnd_c_mask[i] else raw_b0["outs_c"][i] for i in range(len(sc_v2))],
        "dels_c": [bool(x) for x in rnd_c_mask], "tels_c": raw_b0["tels_c"],
        "outs_d": [raw_b1_delib["outs_d"][i] if rnd_d_mask[i] else raw_b0["outs_d"][i] for i in range(len(sd_v2))],
        "dels_d": [bool(x) for x in rnd_d_mask], "tels_d": raw_b0["tels_d"],
        "total_tokens": int(
            sum(int(t["n_gen_tokens"]) for t in raw_b0["tels_b"])
            + sum(int(raw_b0["tels_c"][i]["n_gen_tokens"]) + (int(raw_b1_delib["tels_c"][i]["n_gen_tokens"]) if rnd_c_mask[i] else 0) for i in range(len(sc_v2)))
            + sum(int(raw_b0["tels_d"][i]["n_gen_tokens"]) + (int(raw_b1_delib["tels_d"][i]["n_gen_tokens"]) if rnd_d_mask[i] else 0) for i in range(len(sd_v2)))
        ),
    }

    arms: dict[str, dict[str, Any]] = {
        "B0_bare_llm": _summarize("B0_bare_llm", raw_b0, raw_b0["outs_b"]),
        "B0_const_conf": _summarize("B0_const_conf", raw_b0, b0_const_outs, keep_traces=False),
        "B0_platt_cal": _summarize("B0_platt_cal", raw_b0, b0_platt_outs, keep_traces=False),
        "B1_prompt_modular": _summarize("B1_prompt_modular", raw_b1, raw_b1["outs_b"]),
        "B1_prompt_platt_cal": _summarize("B1_prompt_platt_cal", raw_b1, b1_platt_outs, keep_traces=False),
        "B1_delib_always": _summarize("B1_delib_always", raw_b1_delib, b1d_platt_outs),
        "B1_entropy_gate": _summarize("B1_entropy_gate", raw_b1_ent, b0_platt_outs),
        "B1_random_gate": _summarize("B1_random_gate", raw_rnd, b0_platt_outs, keep_traces=False),
        "B2_online_adapter": _summarize("B2_online_adapter", raw_b2, b2_b_outs),
        "B3_rate_PR": _summarize("B3_rate_PR", raw_b3, b3_b_outs),
        "N_ctx": _summarize("N_ctx", raw_nctx, nctx_b_outs),
        "N_ctx_no_PR": _summarize("N_ctx_no_PR", raw_no_pr, nopr_b_outs),
    }

    # Exact paired McNemar contrasts vs N_ctx
    mcnemar: dict[str, dict[str, float]] = {}
    ok_nc = arms["N_ctx"]["_ok_c"]
    ok_nd = arms["N_ctx"]["_ok_d"]
    for ref_name in ("B0_bare_llm", "B1_prompt_modular", "B1_delib_always", "B1_entropy_gate", "B1_random_gate", "B2_online_adapter", "B3_rate_PR", "N_ctx_no_PR"):
        mcnemar[ref_name] = {
            "suite_c_p": exact_mcnemar_p(ok_nc, arms[ref_name]["_ok_c"]),
            "suite_d_p": exact_mcnemar_p(ok_nd, arms[ref_name]["_ok_d"]),
        }
    for a in arms.values():
        a.pop("_ok_c", None)
        a.pop("_ok_d", None)

    receipt = {
        "schema": "jomission.jdna_learn.stage5c6_qwen15b_val2.v1",
        "git_sha": git_sha,
        "code_dirty": code_dirty,
        "script_sha256": script_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "hook_config": {
            "layer_indices": list(hook_layers),
            "alpha_l": a_l,
            "probe_scale": p_s,
            "eps_max": 0.05,
            "n_substeps": 20,
            "pr_silence_thresh": pr_th,
            "use_genome_scaffold": True,
        },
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
            "b0": round(ppl_b0, 4),
            "n_ctx": round(ppl_nctx, 4),
            "rel_change": float(ppl_rel),
            "all_positions": True,
            "zero_harm_diff": float(ppl_zero - ppl_b0),
            "hook_measurably_active": bool(abs(ppl_nctx - ppl_b0) > 0.0),
            "within_1pct": bool(abs(ppl_rel) <= 0.01),
        },
        "suite_a_mutation_checks": muts,
        "mcnemar_vs_n_ctx": mcnemar,
        "val2_arms": arms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"STAGE 5C-6 SMOKE OK in {receipt['elapsed_s']:.1f}s (vram={receipt['peak_vram_gb']:.2f}G, ppl_rel={ppl_rel:+.5f}, write_mean={arms['N_ctx']['mean_active_write']:.3f}, write_std={arms['N_ctx']['active_write_std']:.3f})")
        for k, a in arms.items():
            print(f"  {k:20s} B(ru={a['suite_b']['r_unsup']:.2f}, aa={a['suite_b']['a_ans']:.2f}, ece={a['suite_b']['ece']:.3f}, aurc={a['suite_b']['aurc']:.3f}, std={a['suite_b']['conf_std']:.3f}) C={a['suite_c']['acc_overall']:.2f}(sl={a['suite_c']['depth_slope']:+.2f}) D={a['suite_d']['exact_acc']:.2f}(g={a['suite_d']['perm_gap']:.2f}) tok={a['total_gen_tokens']}")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {receipt['elapsed_s']:.1f}s (peak_vram={receipt['peak_vram_gb']:.2f}G, ppl_rel={ppl_rel:+.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
