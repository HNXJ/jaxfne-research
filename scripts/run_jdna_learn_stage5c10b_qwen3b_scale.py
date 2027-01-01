"""Stage 5C-10B: 2x model scale generalization on `Qwen/Qwen2.5-3B-Instruct` (36 layers, d_model=2048).

1. Theorem 1 zero-harm (`(8, 35)`) + benign perplexity invariance (`all_positions=True`).
2. Zero-harm multi-depth Suite B decomposition on unseen `VAL3` (`n=128`, `DEV n=64` fit) with
   prospectively frozen sign `-answer_span_xl_surprise`: `L8_L35` (22%), `L17_L35` (49%),
   `L26_L35` (74%), and algebraic null `L17_L35_fb0` (`fb_lr=0.0`).
3. Active widest-span `L8<->L35` coupling on `VAL3` Suites C v2 & D v2 (`n=64`/suite, `32` D-pairs):
   `B0_bare_llm`, `B1_delib_always`, `N_xl_L8_active`, `N_xl_L8_no_osc` (rate-matched).

SEAL_TEST (`53000..53999`), JDNA_LEARN_CONF_SEEDS_8, and empirical omission data are NEVER accessed.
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
    verify_val3_disjointness,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    CrossLayerCorticalBridge,
    JDNACorticalHook,
    attach_hf_cortical_hooks,
    compute_benign_perplexity,
    generate_greedy_with_diag_bridges,
    generate_greedy_with_telemetry,
    single_pass_deliberative_decode,
    verify_hf_zero_harm,
)

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
BRIDGE_SPECS = (
    ("L8_L35", 8, 35, 0.12),
    ("L17_L35", 17, 35, 0.12),
    ("L26_L35", 26, 35, 0.12),
    ("L17_L35_fb0", 17, 35, 0.0),
)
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


def _mk_bridge(d_model: int, mid_l: int, hi_l: int, *, mode: str, alpha_l: float, fb_lr: float = 0.12, ff_lr: float = 0.10, base_seed: int = 12018) -> CrossLayerCorticalBridge:
    common = dict(
        d_model=d_model, rank_r=16, alpha_l=alpha_l, eps_max=0.05,
        mode=mode, enable_pr_feedback=True, enable_cascade=True,
        n_substeps=20, pr_silence_thresh=0.68, use_genome_scaffold=True,
        enable_online_pout=True, pout_lr=0.10, pout_decay=0.005, pout_max_norm=1.5,
    )
    m = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed))
    h = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed + 17))
    return CrossLayerCorticalBridge(
        m, h, mid_layer=mid_l, hi_layer=hi_l,
        fb_lr=fb_lr, ff_lr=ff_lr, fb_decay=0.005, ff_decay=0.005,
        fb_max_norm=1.5, ff_max_norm=1.5,
    )


def _mk_diag_bridges(d_model: int) -> dict[str, CrossLayerCorticalBridge]:
    return {
        name: _mk_bridge(d_model, mid_l, hi_l, mode="spiking", alpha_l=0.0, fb_lr=fb_lr, ff_lr=0.0, base_seed=12018 + 31 * k)
        for k, (name, mid_l, hi_l, fb_lr) in enumerate(BRIDGE_SPECS)
    }


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / float(len(pos) * len(neg)))


def _boot_delta_auc(sc_a: np.ndarray, sc_b: np.ndarray, y: np.ndarray, *, n_boot: int = 2000, seed: int = 55200) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aa = _roc_auc_binary(sc_a[idx], y[idx])
        bb = _roc_auc_binary(sc_b[idx], y[idx])
        if aa is not None and bb is not None:
            diffs.append(aa - bb)
    if not diffs:
        return {"mean_diff": None, "ci95": [None, None], "n_valid": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    return {"mean_diff": float(np.mean(arr)), "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))], "n_valid": int(len(arr))}


def _fit_ols_resid(x_dev: np.ndarray, y_dev: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> np.ndarray:
    d_d = np.column_stack([np.ones(len(x_dev)), x_dev])
    d_e = np.column_stack([np.ones(len(x_eval)), x_eval])
    beta, *_ = np.linalg.lstsq(d_d, y_dev, rcond=None)
    return y_eval - (d_e @ beta)


def _fit_action_platt(u: np.ndarray, is_unk: np.ndarray, y_ok: np.ndarray) -> dict[str, float]:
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

    a0, b0 = _fit_1d(u[is_unk == 0], y_ok[is_unk == 0], -1.0)
    a1, b1 = _fit_1d(u[is_unk == 1], y_ok[is_unk == 1], +1.0)
    return {"a0": a0, "b0": b0, "a1": a1, "b1": b1}


def _apply_platt(items: list[dict[str, Any]], preds: list[str], u: np.ndarray, params: dict[str, float]) -> tuple[dict[str, Any], np.ndarray]:
    outs, confs = [], []
    for p, uv in zip(preds, u):
        z = (params["a1"] + params["b1"] * float(uv)) if p == "UNKNOWN" else (params["a0"] + params["b0"] * float(uv))
        c = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.05, 0.95))
        outs.append(f"ANSWER: {p}\nCONFIDENCE: {c:.3f}")
        confs.append(c)
    return score_suite_b(items, outs), np.asarray(confs, dtype=np.float64)


def _boot_delta_aurc(conf_a: np.ndarray, conf_b: np.ndarray, items: list[dict[str, Any]], preds: list[str], *, n_boot: int = 2000, seed: int = 55201) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(items)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_it = [items[i] for i in idx]
        ra = score_suite_b(sub_it, [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_a[i]:.4f}" for i in idx])["aurc"]
        rb = score_suite_b(sub_it, [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_b[i]:.4f}" for i in idx])["aurc"]
        diffs.append(ra - rb)
    arr = np.asarray(diffs, dtype=np.float64)
    return {"mean_diff": float(np.mean(arr)), "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]}


def _collect_diag(model: Any, tokenizer: Any, items: list[dict[str, Any]], bridges: dict[str, CrossLayerCorticalBridge], max_new_tokens: int) -> tuple[list[str], list[dict[str, Any]]]:
    outs, rows = [], []
    for it in items:
        o, btel, btels = generate_greedy_with_diag_bridges(model, tokenizer, build_prompt_b0(it), bridges, max_new_tokens=max_new_tokens)
        pred, _ = parse_suite_b_output(o)
        r: dict[str, Any] = {
            "id": it["id"], "answerable": int(bool(it["answerable"])), "pred": pred, "is_unk": int(pred == "UNKNOWN"),
            "ok": int(pred == it["gold"]), "err": int(pred != it["gold"]),
            "n_span_tok": int(btel["n_answer_span_tokens"]),
            "ent": float(btel["mean_entropy"] + 0.35 * btel["answer_span_entropy"]),
        }
        for name in bridges:
            r[f"xl_{name}"] = float(btels[name]["answer_span_xl_surprise"])
            r[f"xl_e0_{name}"] = float(btels[name]["xl_fb_err_early"])
            r[f"xl_e1_{name}"] = float(btels[name]["xl_fb_err_late"])
        outs.append(o)
        rows.append(r)
    return outs, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "jdna_learn_stage5c10b_qwen3b_val3.json"))
    parser.add_argument("--n-dev-b", type=int, default=64)
    parser.add_argument("--n-val3-b", type=int, default=128)
    parser.add_argument("--n-cd", type=int, default=64)
    parser.add_argument("--alpha-l", type=float, default=0.05)
    parser.add_argument("--max-new-tokens-b", type=int, default=64)
    parser.add_argument("--max-new-tokens-cd", type=int, default=256)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    muts = run_suite_mutation_checks()
    if not muts["all_passed"]:
        raise RuntimeError(f"Suite A failed: {muts}")
    v3_disj = verify_val3_disjointness(n_items=int(args.n_val3_b))
    if not v3_disj["strictly_disjoint"]:
        raise RuntimeError(f"VAL3 not disjoint: {v3_disj}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float16).to("cuda")
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    a_l = float(args.alpha_l)

    # Part 1: Theorem 1 & Benign PPL at (8, 35)
    theorem1 = verify_hf_zero_harm(model, tokenizer, d_model=d_model, layer_indices=(8, 35))
    if not theorem1["exact_identity"]:
        raise RuntimeError(f"Theorem 1 zero-harm failed on 3B: {theorem1}")
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    bz = _mk_bridge(d_model, 8, 35, mode="spiking", alpha_l=0.0)
    with attach_hf_cortical_hooks(model, {8: bz.mid_hook, 35: bz.hi_hook}, all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ba = _mk_bridge(d_model, 8, 35, mode="spiking", alpha_l=a_l)
    with attach_hf_cortical_hooks(model, {8: ba.mid_hook, 35: ba.hi_hook}, all_positions=True):
        ppl_act = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel = float((ppl_act - ppl_b0) / max(1e-6, ppl_b0))

    # Part 2: Zero-harm multi-depth Suite B decomposition on VAL3 (n=128)
    sb_dev = generate_suite_b("DEV", n_items=int(args.n_dev_b))
    sb_v3 = generate_suite_b("VAL3", n_items=int(args.n_val3_b))
    diag_bridges = _mk_diag_bridges(d_model)
    b0_v3_outs = [generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), max_new_tokens=args.max_new_tokens_b)[0] for it in sb_v3]
    _, dev_rows = _collect_diag(model, tokenizer, sb_dev, diag_bridges, args.max_new_tokens_b)
    v3_outs, v3_rows = _collect_diag(model, tokenizer, sb_v3, diag_bridges, args.max_new_tokens_b)
    diag_exact_match_b0 = bool(v3_outs == b0_v3_outs)
    if not diag_exact_match_b0:
        raise RuntimeError("ZERO_HARM_VIOLATION on 3B multi-bridge diagnostic")

    def _col(rows: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.asarray([r[key] for r in rows], dtype=np.float64)

    y_ok_d, unk_d, ent_d = _col(dev_rows, "ok"), _col(dev_rows, "is_unk"), _col(dev_rows, "ent")
    cov_d = np.column_stack([unk_d, _col(dev_rows, "n_span_tok")])
    y_err_v, unk_v, ans_v, ent_v = _col(v3_rows, "err"), _col(v3_rows, "is_unk"), _col(v3_rows, "answerable"), _col(v3_rows, "ent")
    cov_v = np.column_stack([unk_v, _col(v3_rows, "n_span_tok")])
    preds_v = [r["pred"] for r in v3_rows]
    claim_mask, uns_mask = unk_v == 0, ans_v == 0

    counts = {
        "n_val3": len(v3_rows), "n_errors_all": int(np.sum(y_err_v)),
        "n_claims": int(np.sum(claim_mask)), "n_errors_within_claims": int(np.sum(y_err_v[claim_mask])),
        "n_unanswerable": int(np.sum(uns_mask)), "n_errors_within_unanswerable": int(np.sum(y_err_v[uns_mask])),
    }
    p_ent = _fit_action_platt(ent_d, unk_d, y_ok_d)
    b0_bare_sc = score_suite_b(sb_v3, v3_outs)
    b0_const_sc = score_suite_b(sb_v3, [f"ANSWER: {p}\nCONFIDENCE: {float(np.mean(y_ok_d)):.3f}" for p in preds_v])
    b0_ap_sc, b0_ap_conf = _apply_platt(sb_v3, preds_v, ent_v, p_ent)
    ent_auroc = {
        "auroc_all": _roc_auc_binary(ent_v, y_err_v),
        "auroc_within_claims": _roc_auc_binary(ent_v[claim_mask], y_err_v[claim_mask]),
        "auroc_within_unanswerable": _roc_auc_binary(ent_v[uns_mask], y_err_v[uns_mask]),
        "auroc_len_controlled": _roc_auc_binary(_fit_ols_resid(cov_d, ent_d, cov_v, ent_v), y_err_v),
    }

    bridge_results: dict[str, Any] = {}
    for name, _, _, fb_lr in BRIDGE_SPECS:
        xl_d, xl_v = _col(dev_rows, f"xl_{name}"), _col(v3_rows, f"xl_{name}")
        neg_xl_v = -xl_v
        resid_neg_xl_v = _fit_ols_resid(cov_d, -xl_d, cov_v, neg_xl_v)
        u_d = ent_d - 0.25 * (xl_d - 0.85)
        u_v = ent_v - 0.25 * (xl_v - 0.85)
        p_xl = _fit_action_platt(u_d, unk_d, y_ok_d)
        ap_sc, ap_conf = _apply_platt(sb_v3, preds_v, u_v, p_xl)
        bridge_results[name] = {
            "fb_lr": fb_lr,
            "mean_xl_span_claims": float(np.mean(xl_v[claim_mask])) if np.any(claim_mask) else 0.0,
            "mean_xl_span_unk": float(np.mean(xl_v[unk_v == 1])) if np.any(unk_v == 1) else 0.0,
            "xl_fb_err_early_decode": float(np.mean(_col(v3_rows, f"xl_e0_{name}"))),
            "xl_fb_err_late_decode": float(np.mean(_col(v3_rows, f"xl_e1_{name}"))),
            "auroc_neg_xl_all": _roc_auc_binary(neg_xl_v, y_err_v),
            "auroc_neg_xl_within_claims": _roc_auc_binary(neg_xl_v[claim_mask], y_err_v[claim_mask]),
            "auroc_neg_xl_within_unanswerable": _roc_auc_binary(neg_xl_v[uns_mask], y_err_v[uns_mask]),
            "auroc_neg_xl_len_controlled": _roc_auc_binary(resid_neg_xl_v, y_err_v),
            "boot_delta_auc_neg_xl_minus_ent_all": _boot_delta_auc(neg_xl_v, ent_v, y_err_v),
            "action_platt": ap_sc,
            "boot_delta_aurc_vs_b0_ap": _boot_delta_aurc(ap_conf, b0_ap_conf, sb_v3, preds_v),
        }

    # Part 3: Active widest-span L8<->L35 on Suites C v2 & D v2 (n=64/suite)
    sc_v3 = generate_suite_c_v2("VAL3", n_items=int(args.n_cd))
    sd_v3 = generate_suite_d_v2("VAL3", n_pairs=int(args.n_cd) // 2)

    def _run_cd(br: CrossLayerCorticalBridge | None, *, always_delib: bool) -> dict[str, Any]:
        oc, tc, od, td = [], [], [], []
        toks = 0
        for it in sc_v3:
            p = build_prompt_b0(it)
            o, t = single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens_cd) if always_delib else generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens_cd)
            toks += int(t["n_gen_tokens"])
            oc.append(o)
            tc.append(t)
        for it in sd_v3:
            p = _prompt_d_v2(it)
            o, t = single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens_cd) if always_delib else generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens_cd)
            toks += int(t["n_gen_tokens"])
            od.append(o)
            td.append(t)
        all_t = tc + td
        return {
            "suite_c": score_suite_c(sc_v3, oc),
            "suite_d": score_suite_d(sd_v3, od),
            "total_gen_tokens": toks,
            "mean_sp_in": float(np.mean([t["mean_sp_in"] for t in all_t])),
            "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_t])),
            "ok_c": [int(score_suite_c([it], [o])["acc_overall"] == 1.0) for it, o in zip(sc_v3, oc)],
            "ok_d": [int(score_suite_d([it], [o])["exact_acc"] == 1.0) for it, o in zip(sd_v3, od)],
        }

    cd_arms = {
        "B0_bare_llm": _run_cd(None, always_delib=False),
        "B1_delib_always": _run_cd(None, always_delib=True),
        "N_xl_L8_active": _run_cd(_mk_bridge(d_model, 8, 35, mode="spiking", alpha_l=a_l), always_delib=True),
        "N_xl_L8_no_osc": _run_cd(_mk_bridge(d_model, 8, 35, mode="spiking_scrambled", alpha_l=a_l), always_delib=True),
    }
    cd_mcnemar = {
        "N_xl_L8_active_vs_B1_delib_always": {
            "c_p": exact_mcnemar_p(cd_arms["N_xl_L8_active"]["ok_c"], cd_arms["B1_delib_always"]["ok_c"]),
            "d_p": exact_mcnemar_p(cd_arms["N_xl_L8_active"]["ok_d"], cd_arms["B1_delib_always"]["ok_d"]),
        },
        "N_xl_L8_active_vs_N_xl_L8_no_osc": {
            "c_p": exact_mcnemar_p(cd_arms["N_xl_L8_active"]["ok_c"], cd_arms["N_xl_L8_no_osc"]["ok_c"]),
            "d_p": exact_mcnemar_p(cd_arms["N_xl_L8_active"]["ok_d"], cd_arms["N_xl_L8_no_osc"]["ok_d"]),
        },
    }
    rate_match = float(cd_arms["N_xl_L8_active"]["mean_sp_in"] - cd_arms["N_xl_L8_no_osc"]["mean_sp_in"])
    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    compact_trace = [
        {"id": r["id"], "answerable": r["answerable"], "is_unk": r["is_unk"], "ok": r["ok"], "n_span_tok": r["n_span_tok"],
         "ent": round(r["ent"], 6), "xl_L8": round(r["xl_L8_L35"], 6), "xl_L17": round(r["xl_L17_L35"], 6),
         "xl_L26": round(r["xl_L26_L35"], 6), "xl_fb0": round(r["xl_L17_L35_fb0"], 6)}
        for r in v3_rows
    ]

    receipt = {
        "schema": "jomission.jdna_learn.stage5c10b_qwen3b_val3.v1",
        "git_sha": git_sha, "code_dirty": code_dirty, "script_sha256": script_sha256,
        "model_id": MODEL_ID, "model_revision": MODEL_REV,
        "n_layers": n_layers, "d_model": d_model, "alpha_l": a_l,
        "split_fitted": "DEV", "split_evaluated": "VAL3",
        "val3_disjointness": v3_disj,
        "seal_test_accessed": False, "conf_seeds_accessed": False, "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0), "peak_vram_gib": peak_vram_gib,
        "suite_a_mutation_checks": muts,
        "theorem1_L8_L35": theorem1,
        "benign_perplexity_L8_L35": {
            "all_positions": True, "b0": ppl_b0, "zero_harm": ppl_zero, "active_bridge": ppl_act,
            "zero_harm_diff": float(abs(ppl_zero - ppl_b0)), "rel_change": ppl_rel,
            "hook_measurably_active": bool(abs(ppl_act - ppl_b0) > 0.0), "within_1pct": bool(abs(ppl_rel) <= 0.01),
        },
        "diag_exact_match_b0": diag_exact_match_b0,
        "val3_counts": counts,
        "b0_baselines": {"B0_bare_llm": b0_bare_sc, "B0_const_conf": b0_const_sc, "B0_action_platt": b0_ap_sc, "dev_params": p_ent},
        "entropy_auroc": ent_auroc,
        "bridges": bridge_results,
        "cd_rate_match_L8_minus_no_osc": rate_match,
        "cd_mcnemar_exact_p": cd_mcnemar,
        "cd_val3_arms": cd_arms,
        "val3_trace": compact_trace,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({receipt['elapsed_s']:.2f}s, peak_vram={peak_vram_gib:.3f} GiB)")
    print(f"  3B n_layers={n_layers} d_model={d_model} ppl_rel={ppl_rel:.6f} rate_match={rate_match:.6f} counts={counts}")
    print(f"  B0_bare={b0_bare_sc['aurc']:.4f} B0_const={b0_const_sc['aurc']:.4f} B0_ap={b0_ap_sc['aurc']:.4f} ent={ent_auroc}")
    for name, r in bridge_results.items():
        print(f"  {name:12s} all={r['auroc_neg_xl_all']} clm={r['auroc_neg_xl_within_claims']} uns={r['auroc_neg_xl_within_unanswerable']} len={r['auroc_neg_xl_len_controlled']} dAURC={r['boot_delta_aurc_vs_b0_ap']}")
    for k, v in cd_arms.items():
        print(f"  CD {k:18s} tok={v['total_gen_tokens']:4d} rel={v['mean_rel_delta_norm']:.4f} C={v['suite_c']['acc_overall']:.3f} D={v['suite_d']['exact_acc']:.3f}(t={v['suite_d']['kendall_tau']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
