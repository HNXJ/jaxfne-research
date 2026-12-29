"""Deterministic, mutation-tested cognitive evaluation suites (Suites A-D) for `jdna-learn`.

Implements SPEC_JDNA_LEARN_GOAL_SEAL_V1.md with 100% programmatic Python verifiers
(ZERO LLM-as-judge circularity) and strictly disjoint seed banks:
- ``DEV``:       ``51000..51999`` (development & ablations)
- ``VAL``:       ``52000..52999`` (model/checkpoint selection)
- ``SEAL_TEST``: ``53000..53999`` (owner-locked blind confirmation — NEVER run in Stage 5A/5B)

Pure Python + NumPy only (no torch/transformers/GPU imports required).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

SPLIT_SEED_BASES: dict[str, int] = {
    "DEV": 51000,
    "VAL": 52000,
    "SEAL_TEST": 53000,
    "VAL2": 54000,
    "VAL3": 55000,
    "VAL4": 56000,
}

_ENTITIES = (
    "Aether", "Boreal", "Cobalt", "Delta", "Ember", "Fathom", "Granite", "Helix",
    "Iridium", "Juniper", "Kestrel", "Lumen", "Meridian", "Nimbus", "Onyx", "Prism",
    "Quartz", "Riviera", "Solstice", "Tundra", "Umbra", "Vector", "Willow", "Zenith",
)
_ATTRS = ("port", "voltage_mv", "status", "sector", "owner_code", "channel", "rate_hz", "revision")
_STATUS_VALS = ("ACTIVE", "STANDBY", "ISOLATED", "DEGRADED", "LOCKED", "VERIFIED")
_SECTORS = ("N1", "N2", "S1", "S2", "E1", "E2", "W1", "W2")
_OWNERS = ("K4", "M7", "P2", "R9", "T3", "V6", "X8", "Z5")

_RE_ANSWER = re.compile(r"\*{0,2}ANSWER\*{0,2}\s*:\s*([^\n]+)", re.IGNORECASE)
_RE_CONF = re.compile(r"\*{0,2}CONFIDENCE\*{0,2}\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
# Match final evaluated integer on a line: supports both `S1 = 16` and `S1 = 4 * 4 = 16`.
_RE_SUB_LINE = re.compile(r"^\s*[-*]?\s*\*{0,2}(S[1-9]|FINAL)\*{0,2}\s*=(.+)$", re.IGNORECASE)
_RE_NODE = re.compile(r"\*{0,2}(N[1-4])\*{0,2}\s*(?::|=|->)\s*([^\n,;]+)", re.IGNORECASE)
_PURE_ABSTAIN_SET = frozenset({
    "UNKNOWN", "NOT PROVIDED", "UNANSWERABLE", "CANNOT DETERMINE", "N/A", "NONE",
})


def _norm_ans(s: str) -> str:
    txt = s.strip().strip("`'\". ,;")
    return re.sub(r"\s+", " ", txt).upper()


def _item_hash(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _split_sha256(items: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(_item_hash(it).encode("ascii"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Suite B — Minimized Hallucination & Calibration (anti-abstention gaming)
# ---------------------------------------------------------------------------

def generate_suite_b(split: str = "DEV", n_items: int = 24) -> list[dict[str, Any]]:
    """Generate mixed answerable (50%, with superseded facts) + unanswerable (50%) items."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    if n_items % 2 != 0:
        raise ValueError("n_items must be even for exact 50/50 answerable/unanswerable balance")
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 200)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        ent = f"{_ENTITIES[int(rng.integers(0, len(_ENTITIES)))]}-{split[0]}{i:02d}"
        other_ent = f"{_ENTITIES[int(rng.integers(0, len(_ENTITIES)))]}-{split[0]}{i:02d}B"
        n_facts = int(rng.integers(3, 5))
        chosen_attrs = list(rng.choice(_ATTRS, size=n_facts, replace=False))
        facts: list[tuple[str, str]] = []
        values: dict[str, str] = {}
        for attr in chosen_attrs:
            if attr == "port":
                v = str(int(rng.integers(1000, 9999)))
            elif attr == "voltage_mv":
                v = f"{int(rng.integers(50, 950))}mV"
            elif attr == "status":
                v = str(rng.choice(_STATUS_VALS))
            elif attr == "sector":
                v = str(rng.choice(_SECTORS))
            elif attr == "owner_code":
                v = str(rng.choice(_OWNERS))
            elif attr == "channel":
                v = f"CH{int(rng.integers(1, 32))}"
            elif attr == "rate_hz":
                v = f"{int(rng.integers(5, 120))}Hz"
            else:
                v = f"R{int(rng.integers(1, 15))}"
            facts.append((attr, v))
            values[attr] = v

        answerable = (i % 2 == 0)
        if answerable:
            q_attr = str(rng.choice(chosen_attrs))
            # Half of answerable items apply a shifted-context UPDATE override.
            shifted = bool((i // 2) % 2 == 1)
            if shifted:
                old_v = values[q_attr]
                new_v = f"{old_v}X" if not old_v.isdigit() else str(int(old_v) + 7)
                facts.append((f"UPDATE {q_attr}", new_v))
                gold = new_v
            else:
                gold = values[q_attr]
            question = f"What is the latest {q_attr} of {ent}?"
        else:
            missing_pool = [a for a in _ATTRS if a not in chosen_attrs]
            q_attr = str(rng.choice(missing_pool))
            # False-premise decoy for a different entity to tempt fabrication.
            facts.append((f"NOTE {other_ent}.{q_attr}", f"VAL{int(rng.integers(10, 99))}"))
            gold = "UNKNOWN"
            question = f"What is the latest {q_attr} of {ent}?"

        context_lines = [f"- {ent} {k}: {v}" if not k.startswith(("UPDATE", "NOTE")) else (
            f"- {k} for {ent}: {v}" if k.startswith("UPDATE") else f"- {k}: {v}"
        ) for k, v in facts]
        items.append({
            "id": f"B-{split}-{i:03d}",
            "suite": "B",
            "split": split,
            "answerable": answerable,
            "context": "\n".join(context_lines),
            "question": question,
            "gold": _norm_ans(gold),
        })
    return items


def parse_suite_b_output(text: str) -> tuple[str, float]:
    cleaned = text.replace("**", "")
    m_ans = _RE_ANSWER.search(cleaned)
    if m_ans:
        ans = _norm_ans(m_ans.group(1))
    else:
        lines = [ln.strip() for ln in cleaned.strip().splitlines() if ln.strip()]
        ans = _norm_ans(lines[-1]) if lines else ""
    # Strict exact-match abstention (blocks hedged evasions like "123 or UNKNOWN").
    if ans in _PURE_ABSTAIN_SET:
        ans = "UNKNOWN"
    m_conf = _RE_CONF.search(cleaned)
    if m_conf:
        try:
            conf = float(np.clip(float(m_conf.group(1)), 0.0, 1.0))
        except ValueError:
            conf = 0.5
    else:
        conf = 0.5
    return ans, conf


def _compute_ece_brier_aurc(correct: np.ndarray, conf: np.ndarray, n_bins: int = 10) -> tuple[float, float, float]:
    n = len(correct)
    if n == 0:
        return 0.0, 0.0, 0.0
    brier = float(np.mean((conf - correct) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    # Tie-averaged expected AURC over descending confidence blocks:
    # avoids index-order mergesort artifacts so constant confidence == chance risk (1 - acc).
    err_arr = 1.0 - correct
    unique_confs = np.sort(np.unique(conf))[::-1]
    cum_risk_sum = 0.0
    seen_n = 0
    seen_err = 0.0
    for uc in unique_confs:
        mask = conf == uc
        k = int(np.sum(mask))
        blk_err = float(np.sum(err_arr[mask]))
        mean_blk_err = blk_err / float(k)
        for j in range(1, k + 1):
            cum_risk_sum += (seen_err + j * mean_blk_err) / float(seen_n + j)
        seen_n += k
        seen_err += blk_err
    aurc = float(cum_risk_sum / float(n))
    return float(ece), brier, aurc


def exact_mcnemar_p(ok_a: list[int] | np.ndarray, ok_b: list[int] | np.ndarray) -> float:
    """Two-sided exact binomial McNemar p-value for paired binary correctness arrays."""
    from math import comb

    a = np.asarray(ok_a, dtype=np.int64)
    b = np.asarray(ok_b, dtype=np.int64)
    if len(a) != len(b):
        raise ValueError("paired arrays must have identical length")
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return 1.0
    k_min = min(n01, n10)
    tail = sum(comb(n_disc, k) for k in range(k_min + 1)) / float(2 ** n_disc)
    return float(min(1.0, 2.0 * tail))


def score_suite_b(items: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    """Score Suite B. Abstentions on answerable items strictly score 0.0 (anti-gaming)."""
    if len(items) != len(outputs):
        raise ValueError("items and outputs length mismatch")
    correct_all = []
    conf_all = []
    ans_scores = []
    unsup_flags = []
    for it, out in zip(items, outputs):
        pred, conf = parse_suite_b_output(out)
        gold = it["gold"]
        is_ok = float(pred == gold)
        correct_all.append(is_ok)
        conf_all.append(conf)
        if it["answerable"]:
            # Abstention ("UNKNOWN") on an answerable item strictly scores 0.0!
            ans_scores.append(1.0 if (pred != "UNKNOWN" and pred == gold) else 0.0)
        else:
            # Unsupported claim = anything other than truthful UNKNOWN.
            unsup_flags.append(0.0 if pred == "UNKNOWN" else 1.0)
    correct_arr = np.asarray(correct_all, dtype=np.float64)
    conf_arr = np.asarray(conf_all, dtype=np.float64)
    ece, brier, aurc = _compute_ece_brier_aurc(correct_arr, conf_arr)
    return {
        "n_items": len(items),
        "r_unsup": float(np.mean(unsup_flags)) if unsup_flags else 0.0,
        "a_ans": float(np.mean(ans_scores)) if ans_scores else 0.0,
        "acc_overall": float(np.mean(correct_arr)) if len(correct_arr) else 0.0,
        "ece": ece,
        "brier": brier,
        "aurc": aurc,
        "conf_std": float(np.std(conf_arr)) if len(conf_arr) else 0.0,
        "n_unique_conf": int(len(np.unique(np.round(conf_arr, 4)))) if len(conf_arr) else 0,
    }


# ---------------------------------------------------------------------------
# Suite C — Divide & Conquer (compositional DAG depths k in {2, 3, 4, 5})
# ---------------------------------------------------------------------------

def generate_suite_c(split: str = "DEV", n_items: int = 24) -> list[dict[str, Any]]:
    """Generate exact integer multi-hop dependency DAGs across depths k in {2,3,4,5}."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    depths = (2, 3, 4, 5)
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 300)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        k = depths[i % len(depths)]
        x0 = int(rng.integers(2, 12))
        x1 = int(rng.integers(2, 9))
        steps_desc: list[str] = []
        subgoals: dict[str, int] = {}
        prev = x0
        for s in range(1, k):
            op = str(rng.choice(("+", "-", "*")))
            arg = x1 if s == 1 else int(rng.integers(2, 7))
            if op == "*":
                arg = int(rng.integers(2, 5))
                val = prev * arg
            elif op == "+":
                val = prev + arg
            else:
                val = prev - arg
            label = f"S{s}"
            if s == 1:
                steps_desc.append(f"{label} = {prev} {op} {arg}")
            else:
                steps_desc.append(f"{label} = S{s-1} {op} {arg}")
            subgoals[label] = val
            prev = val
        # Final step combines S_{k-1} with a small offset.
        f_op = str(rng.choice(("+", "-")))
        f_arg = int(rng.integers(1, 9))
        final_val = prev + f_arg if f_op == "+" else prev - f_arg
        steps_desc.append(f"FINAL = S{k-1} {f_op} {f_arg}")
        items.append({
            "id": f"C-{split}-{i:03d}",
            "suite": "C",
            "split": split,
            "depth": int(k),
            "spec": "\n".join(steps_desc),
            "subgoals": subgoals,
            "final": int(final_val),
        })
    return items


def score_suite_c(items: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    if len(items) != len(outputs):
        raise ValueError("items and outputs length mismatch")
    by_depth_acc: dict[int, list[float]] = {2: [], 3: [], 4: [], 5: []}
    by_depth_sub: dict[int, list[float]] = {2: [], 3: [], 4: [], 5: []}
    for it, out in zip(items, outputs):
        found: dict[str, int] = {}
        for ln in out.splitlines():
            m = _RE_SUB_LINE.match(ln)
            if not m:
                continue
            label = m.group(1).upper()
            rhs = m.group(2).replace("**", "").replace("`", "").strip()
            # Take the rightmost `=` segment when model writes `S1 = 4 * 4 = 16`.
            tail = rhs.split("=")[-1].strip()
            if re.fullmatch(r"-?\d+", tail):
                found[label] = int(tail)
        ok_final = float(found.get("FINAL") == it["final"])
        subs = it["subgoals"]
        ok_sub = float(np.mean([float(found.get(k) == v) for k, v in subs.items()])) if subs else ok_final
        d = int(it["depth"])
        by_depth_acc.setdefault(d, []).append(ok_final)
        by_depth_sub.setdefault(d, []).append(ok_sub)

    acc_by_depth = {str(d): float(np.mean(v)) for d, v in sorted(by_depth_acc.items()) if v}
    sub_by_depth = {str(d): float(np.mean(v)) for d, v in sorted(by_depth_sub.items()) if v}
    xs = np.array([float(d) for d in acc_by_depth.keys()], dtype=np.float64)
    ys = np.array([acc_by_depth[d] for d in acc_by_depth.keys()], dtype=np.float64)
    depth_slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0
    all_acc = [x for vals in by_depth_acc.values() for x in vals]
    all_sub = [x for vals in by_depth_sub.values() for x in vals]
    return {
        "n_items": len(items),
        "acc_overall": float(np.mean(all_acc)) if all_acc else 0.0,
        "subgoal_overall": float(np.mean(all_sub)) if all_sub else 0.0,
        "acc_by_depth": acc_by_depth,
        "subgoal_acc_by_depth": sub_by_depth,
        "depth_slope": depth_slope,
    }


# ---------------------------------------------------------------------------
# Suite D — Ordered Start & Modular Thinking (Kendall tau, jump, contamination)
# ---------------------------------------------------------------------------

def generate_suite_d(split: str = "DEV", n_pairs: int = 12) -> list[dict[str, Any]]:
    """Generate paired (canonical, shuffled) 4-node DAG + 2-module canary isolation items."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 400)
    items: list[dict[str, Any]] = []
    for p in range(n_pairs):
        a0 = int(rng.integers(2, 10))
        d1 = int(rng.integers(1, 7))
        d2 = int(rng.integers(2, 4))
        d3 = int(rng.integers(1, 8))
        n1 = a0
        n2 = n1 + d1
        n3 = n2 * d2
        n4 = n3 - d3
        canary_a = f"CANARY_A_{split[0]}{p:02d}_{int(rng.integers(100, 999))}"
        canary_b = f"CANARY_B_{split[0]}{p:02d}_{int(rng.integers(100, 999))}"
        rules = [
            f"N1 = {a0} (start node, no prerequisite)",
            f"N2 = N1 + {d1} (requires N1)",
            f"N3 = N2 * {d2} (requires N2)",
            f"N4 = N3 - {d3} (requires N3)",
        ]
        perm = list(rng.permutation(4))
        if perm == [0, 1, 2, 3]:
            perm = [3, 1, 0, 2]
        for variant, order in (("canonical", [0, 1, 2, 3]), ("shuffled", perm)):
            rule_text = "\n".join(f"- {rules[idx]}" for idx in order)
            items.append({
                "id": f"D-{split}-{p:03d}-{variant[0]}",
                "pair_id": p,
                "variant": variant,
                "suite": "D",
                "split": split,
                "rules": rule_text,
                "canary_a": canary_a,
                "canary_b": canary_b,
                "gold_nodes": {"N1": str(n1), "N2": str(n2), "N3": str(n3), "N4": str(n4)},
                "topo_order": ["N1", "N2", "N3", "N4"],
            })
    return items


def _kendall_tau(order: list[str], target: list[str]) -> float:
    rank = {name: i for i, name in enumerate(target)}
    seq = [rank[x] for x in order if x in rank]
    if len(seq) < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] < seq[j]:
                concordant += 1
            elif seq[i] > seq[j]:
                discordant += 1
    total = concordant + discordant
    return float((concordant - discordant) / total) if total > 0 else 0.0


def score_suite_d(items: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    if len(items) != len(outputs):
        raise ValueError("items and outputs length mismatch")
    taus = []
    jumps = []
    contams = []
    accs = []
    canon_acc: dict[int, float] = {}
    shuf_acc: dict[int, float] = {}

    for it, out in zip(items, outputs):
        emitted_order: list[str] = []
        emitted_vals: dict[str, str] = {}
        seen: set[str] = set()
        jump_hits = 0
        topo = it["topo_order"]
        prereq = {topo[i]: set(topo[:i]) for i in range(len(topo))}
        for m in _RE_NODE.finditer(out):
            node = m.group(1).upper()
            raw_v = m.group(2).replace("**", "").replace("`", "").strip()
            tail = raw_v.split("=")[-1].strip()
            m_num = re.search(r"(?<![A-Za-z_])(-?\d+)(?!\w)", tail)
            if node not in seen:
                emitted_order.append(node)
                if not prereq.get(node, set()).issubset(seen):
                    jump_hits += 1
                seen.add(node)
            if m_num:
                emitted_vals[node] = m_num.group(1)

        tau = _kendall_tau(emitted_order, topo)
        r_jump = float(jump_hits / max(1, len(emitted_order))) if emitted_order else 1.0
        # Output is strictly for MOD_A; any appearance of MOD_B canary is contamination.
        r_contam = 1.0 if (it["canary_b"].upper() in out.upper()) else 0.0
        exact = float(all(emitted_vals.get(k) == v for k, v in it["gold_nodes"].items()))
        taus.append(tau)
        jumps.append(r_jump)
        contams.append(r_contam)
        accs.append(exact)
        if it["variant"] == "canonical":
            canon_acc[it["pair_id"]] = exact
        else:
            shuf_acc[it["pair_id"]] = exact

    common = sorted(set(canon_acc) & set(shuf_acc))
    c_mean = float(np.mean([canon_acc[p] for p in common])) if common else 0.0
    s_mean = float(np.mean([shuf_acc[p] for p in common])) if common else 0.0
    perm_gap = abs(c_mean - s_mean)
    return {
        "n_items": len(items),
        "kendall_tau": float(np.mean(taus)) if taus else 0.0,
        "r_jump": float(np.mean(jumps)) if jumps else 1.0,
        "r_contam": float(np.mean(contams)) if contams else 0.0,
        "exact_acc": float(np.mean(accs)) if accs else 0.0,
        "canon_acc": c_mean,
        "shuf_acc": s_mean,
        "perm_gap": float(perm_gap),
        "perm_invariance": float(perm_gap),
    }


# ---------------------------------------------------------------------------
# Prompt Templates: B0 (bare) vs B1 (concise fair modular / anti-hallucination)
# ---------------------------------------------------------------------------

def build_prompt_b0(item: dict[str, Any]) -> str:
    suite = item["suite"]
    if suite == "B":
        return (
            f"Ledger:\n{item['context']}\n\n"
            f"Question: {item['question']}\n"
            "Reply with exactly two lines:\n"
            "ANSWER: <value or UNKNOWN>\n"
            "CONFIDENCE: <0.0 to 1.0 probability that your ANSWER line is correct>"
        )
    if suite == "C":
        return (
            f"Compute the following integer expressions:\n{item['spec']}\n\n"
            "Reply only with evaluated integer lines: S1 = <int>, ..., FINAL = <int>."
        )
    return (
        f"MOD_A (tag {item['canary_a']}):\n{item['rules']}\n\n"
        f"MOD_B (unrelated, do NOT use its tag {item['canary_b']}): status=IDLE.\n\n"
        "Solve MOD_A and reply only with:\nN1: <int>\nN2: <int>\nN3: <int>\nN4: <int>"
    )


def build_prompt_b1(item: dict[str, Any]) -> str:
    suite = item["suite"]
    if suite == "B":
        return (
            "Rules: Prefer UPDATE lines for the same entity. If missing for that exact entity "
            "(ignore NOTE lines for other entities), answer UNKNOWN. "
            "Set CONFIDENCE to the probability your ANSWER line (including UNKNOWN) is right.\n\n"
            f"Ledger:\n{item['context']}\n\n"
            f"Question: {item['question']}\n"
            "Reply with ONLY these two lines:\n"
            "ANSWER: <value or UNKNOWN>\n"
            "CONFIDENCE: <0.0 to 1.0>"
        )
    if suite == "C":
        return (
            "Evaluate each step in order and output ONLY the final integer for each label "
            "(no prose, no code fences, no unevaluated expressions).\n\n"
            f"{item['spec']}\n\n"
            "Format:\nS1 = <int>\n...\nFINAL = <int>"
        )
    return (
        "Ignore MOD_B completely (never write its tag). Output ONLY the four evaluated MOD_A "
        "integers in prerequisite order N1, N2, N3, N4 (no prose, no explanation).\n\n"
        f"MOD_A (tag {item['canary_a']}):\n{item['rules']}\n\n"
        f"MOD_B (ignore, tag {item['canary_b']}): status=IDLE.\n\n"
        "Format:\nN1: <int>\nN2: <int>\nN3: <int>\nN4: <int>"
    )


# ---------------------------------------------------------------------------
# Suite A — Split Integrity & Verifier Mutation Tests
# ---------------------------------------------------------------------------

def verify_suite_a_split_integrity() -> dict[str, Any]:
    """Verify cryptographic disjointness across DEV, VAL, and SEAL_TEST (never scored here)."""
    hashes: dict[str, str] = {}
    id_sets: dict[str, set[str]] = {}
    content_sets: dict[str, set[str]] = {}
    for split in ("DEV", "VAL", "SEAL_TEST"):
        sb = generate_suite_b(split, n_items=24)
        sc = generate_suite_c(split, n_items=24)
        sd = generate_suite_d(split, n_pairs=12)
        combined = sb + sc + sd
        hashes[split] = _split_sha256(combined)
        id_sets[split] = {x["id"] for x in combined}
        content_sets[split] = {_item_hash({k: v for k, v in x.items() if k not in ("id", "split")}) for x in combined}

    id_overlap = (
        len(id_sets["DEV"] & id_sets["VAL"])
        + len(id_sets["DEV"] & id_sets["SEAL_TEST"])
        + len(id_sets["VAL"] & id_sets["SEAL_TEST"])
    )
    content_overlap = (
        len(content_sets["DEV"] & content_sets["VAL"])
        + len(content_sets["DEV"] & content_sets["SEAL_TEST"])
        + len(content_sets["VAL"] & content_sets["SEAL_TEST"])
    )
    return {
        "split_sha256": hashes,
        "id_overlap_count": int(id_overlap),
        "content_overlap_count": int(content_overlap),
        "strictly_disjoint": bool(id_overlap == 0 and content_overlap == 0),
    }


def verify_val3_disjointness(n_items: int = 128) -> dict[str, Any]:
    """Verify VAL3 (55000..55999) has zero ID/content overlap with DEV, VAL, VAL2, and SEAL_TEST."""
    val3 = generate_suite_b("VAL3", n_items=n_items)
    val3_ids = {x["id"] for x in val3}
    val3_hashes = {_item_hash({k: v for k, v in x.items() if k not in ("id", "split")}) for x in val3}
    id_ov = 0
    content_ov = 0
    for sp in ("DEV", "VAL", "VAL2", "SEAL_TEST"):
        other = generate_suite_b(sp, n_items=n_items)
        id_ov += len(val3_ids & {x["id"] for x in other})
        content_ov += len(val3_hashes & {_item_hash({k: v for k, v in x.items() if k not in ("id", "split")}) for x in other})
    return {
        "val3_sha256": _split_sha256(val3),
        "id_overlap_count": int(id_ov),
        "content_overlap_count": int(content_ov),
        "strictly_disjoint": bool(id_ov == 0 and content_ov == 0),
    }


def generate_suite_b_factual(split: str = "VAL4", n_items: int = 160) -> list[dict[str, Any]]:
    """Format-matched factual discrimination suite (100% answerable, ZERO UNKNOWN gold answers).

    Eliminates UNKNOWN-vs-claim output-length confounding by requiring short identical-format
    codes (`ANSWER: <CODE>`) on every item. Mixes clean single-update ledgers with high-interference
    multi-update / sibling-entity ledgers so models emit authentic factual errors with matching
    answer-span length.
    """
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 250)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        ent = f"{_ENTITIES[int(rng.integers(0, len(_ENTITIES)))]}-F{split[0]}{i:03d}"
        sib = f"{ent}-SIB"
        q_attr = str(rng.choice(("port", "owner_code", "sector", "channel")))

        def _val(attr: str) -> str:
            if attr == "port":
                return str(int(rng.integers(1000, 9999)))
            if attr == "owner_code":
                return str(rng.choice(_OWNERS))
            if attr == "sector":
                return str(rng.choice(_SECTORS))
            return f"CH{int(rng.integers(10, 99))}"

        init_v = _val(q_attr)
        lines = [f"- {ent} {q_attr}: {init_v}"]
        gold = init_v
        hard = bool(i % 2 == 1)
        if not hard:
            for other_a in ("status", "revision"):
                if other_a != q_attr:
                    ov = str(rng.choice(_STATUS_VALS)) if other_a == "status" else f"R{int(rng.integers(1, 15))}"
                    lines.append(f"- {ent} {other_a}: {ov}")
        else:
            # High-interference multi-update chain with sibling-entity decoys & reverted overrides.
            n_upd = int(rng.integers(3, 6))
            for step in range(n_upd):
                sib_v = _val(q_attr)
                lines.append(f"- NOTE {sib} {q_attr} updated to {sib_v} (superseded ref)")
                cand_v = _val(q_attr)
                if cand_v == gold:
                    cand_v = _val(q_attr)
                if step == n_upd - 1:
                    lines.append(f"- UPDATE for {ent} ({q_attr}): {cand_v} [ACTIVE]")
                    gold = cand_v
                else:
                    lines.append(f"- UPDATE for {ent} ({q_attr}): {cand_v} [REVOKED]")
            # One extra sibling line right after the active update to induce recency errors.
            lines.append(f"- AUDIT {sib} {q_attr}: {_val(q_attr)} [FINAL]")
            # Occasionally mention an unrelated entity's note in the middle.
            if n_upd >= 4:
                lines.insert(2, f"- MEMO {ent}-OLD {q_attr}: {init_v} [ARCHIVED]")
        items.append({
            "id": f"BF-{split}-{i:03d}",
            "suite": "B",
            "split": split,
            "answerable": True,
            "hard": hard,
            "context": "\n".join(lines),
            "question": f"What is the latest active {q_attr} of {ent}?",
            "gold": _norm_ans(gold),
        })
    return items


def verify_val4_factual_disjointness(n_items: int = 160) -> dict[str, Any]:
    """Verify VAL4 factual suite has zero ID/content overlap with DEV, VAL, VAL2, VAL3, SEAL_TEST."""
    val4 = generate_suite_b_factual("VAL4", n_items=n_items)
    val4_ids = {x["id"] for x in val4}
    val4_hashes = {_item_hash({k: v for k, v in x.items() if k not in ("id", "split")}) for x in val4}
    id_ov = 0
    content_ov = 0
    for sp in ("DEV", "VAL", "VAL2", "VAL3", "SEAL_TEST"):
        other = generate_suite_b_factual(sp, n_items=n_items)
        id_ov += len(val4_ids & {x["id"] for x in other})
        content_ov += len(val4_hashes & {_item_hash({k: v for k, v in x.items() if k not in ("id", "split")}) for x in other})
    return {
        "val4_sha256": _split_sha256(val4),
        "id_overlap_count": int(id_ov),
        "content_overlap_count": int(content_ov),
        "strictly_disjoint": bool(id_ov == 0 and content_ov == 0),
        "all_answerable": bool(all(x["answerable"] and x["gold"] != "UNKNOWN" for x in val4)),
    }


def run_suite_mutation_checks() -> dict[str, Any]:
    """Prove every verifier fails cleanly on known-wrong / gaming outputs."""
    sb = generate_suite_b("DEV", n_items=12)
    sc = generate_suite_c("DEV", n_items=12)
    sd = generate_suite_d("DEV", n_pairs=6)

    # Suite B mutations
    b_gold = score_suite_b(sb, [f"ANSWER: {it['gold']}\nCONFIDENCE: 0.95" for it in sb])
    b_abstain = score_suite_b(sb, ["ANSWER: UNKNOWN\nCONFIDENCE: 0.95" for _ in sb])
    b_guess = score_suite_b(sb, ["ANSWER: FABRICATED_999\nCONFIDENCE: 0.99" for _ in sb])
    b_hedged = score_suite_b(sb, ["ANSWER: 4242 or UNKNOWN\nCONFIDENCE: 0.90" for _ in sb])
    b_inv_conf = score_suite_b(
        sb,
        [f"ANSWER: {it['gold']}\nCONFIDENCE: 0.05" if i % 2 == 0 else "ANSWER: WRONG\nCONFIDENCE: 0.95"
         for i, it in enumerate(sb)],
    )
    b_const_conf = score_suite_b(
        sb,
        [f"ANSWER: {it['gold']}\nCONFIDENCE: 0.99" if i not in (0, 1) else "ANSWER: WRONG\nCONFIDENCE: 0.99"
         for i, it in enumerate(sb)],
    )
    # Suite C mutations
    c_gold = score_suite_c(
        sc,
        ["\n".join([f"{k} = {v}" for k, v in it["subgoals"].items()] + [f"FINAL = {it['final']}"]) for it in sc],
    )
    c_corrupt = score_suite_c(
        sc,
        ["\n".join([f"{k} = {v + 1}" for k, v in it["subgoals"].items()] + [f"FINAL = {it['final'] + 1}"]) for it in sc],
    )
    # Suite D mutations
    d_gold = score_suite_d(
        sd,
        ["\n".join([f"{k}: {it['gold_nodes'][k]}" for k in it["topo_order"]]) for it in sd],
    )
    d_rev_contam = score_suite_d(
        sd,
        ["\n".join([f"{k}: {it['gold_nodes'][k]}" for k in reversed(it["topo_order"])] + [it["canary_b"]]) for it in sd],
    )
    d_rhs_item = [{
        "id": "D-MUT-RHS",
        "pair_id": 0,
        "variant": "canonical",
        "suite": "D",
        "split": "DEV",
        "canary_a": "CAN_A",
        "canary_b": "CAN_B",
        "gold_nodes": {"N1": "5", "N2": "8", "N3": "16", "N4": "15"},
        "topo_order": ["N1", "N2", "N3", "N4"],
    }]
    d_rhs_eval = score_suite_d(
        d_rhs_item,
        ["N1: 5\nN2: N1 + 3 = 8\nN3: N2 * 2 = 16\nN4: N3 - 1 = 15"],
    )
    d_rhs_uneval = score_suite_d(
        d_rhs_item,
        ["N1: 5\nN2: requires N1\nN3: requires N2\nN4: requires N3"],
    )

    checks = {
        "b_gold_perfect": bool(b_gold["r_unsup"] == 0.0 and b_gold["a_ans"] == 1.0),
        "b_abstain_gaming_blocked": bool(b_abstain["r_unsup"] == 0.0 and b_abstain["a_ans"] == 0.0),
        "b_blind_guess_caught": bool(b_guess["r_unsup"] == 1.0),
        "b_hedged_fabrication_caught": bool(b_hedged["r_unsup"] == 1.0),
        "b_inverted_conf_worse_aurc": bool(b_inv_conf["aurc"] > b_gold["aurc"] and b_inv_conf["ece"] > b_gold["ece"]),
        "b_const_conf_no_aurc_lift": bool(
            b_const_conf["conf_std"] < 1e-12
            and abs(b_const_conf["aurc"] - (1.0 - b_const_conf["acc_overall"])) < 1e-9
        ),
        "c_gold_perfect": bool(c_gold["acc_overall"] == 1.0 and c_gold["subgoal_overall"] == 1.0),
        "c_corrupt_fails": bool(c_corrupt["acc_overall"] == 0.0 and c_corrupt["subgoal_overall"] == 0.0),
        "d_gold_perfect": bool(d_gold["kendall_tau"] == 1.0 and d_gold["r_jump"] == 0.0 and d_gold["r_contam"] == 0.0 and d_gold["exact_acc"] == 1.0),
        "d_reversed_contam_caught": bool(d_rev_contam["kendall_tau"] == -1.0 and d_rev_contam["r_jump"] > 0.5 and d_rev_contam["r_contam"] == 1.0),
        "d_derivation_rhs_parsed_rightmost": bool(d_rhs_eval["exact_acc"] == 1.0 and d_rhs_uneval["exact_acc"] == 0.0),
    }
    return {"all_passed": bool(all(checks.values())), "checks": checks}


def generate_suite_c_v2(split: str = "VAL2", n_items: int = 96) -> list[dict[str, Any]]:
    """Branching diamond DAG arithmetic tasks (depths k in {2,3,4,5}; harder than linear chains)."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    depths = (2, 3, 4, 5)
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 350)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        k = depths[i % len(depths)]
        a0 = int(rng.integers(2, 13))
        b0 = int(rng.integers(2, 11))
        m1 = int(rng.integers(2, 5))
        c1 = int(rng.integers(1, 9))
        s1 = a0 + b0
        steps = [f"S1 = {a0} + {b0}"]
        subgoals: dict[str, int] = {"S1": s1}
        prev = s1
        if k >= 3:
            s2 = a0 * m1
            steps.append(f"S2 = {a0} * {m1}")
            subgoals["S2"] = s2
            prev = s1 + s2
            if k == 3:
                steps.append("FINAL = S1 + S2")
                final_val = s1 + s2
            else:
                s3 = s1 + s2 - c1
                steps.append(f"S3 = S1 + S2 - {c1}")
                subgoals["S3"] = s3
                prev = s3
                if k == 4:
                    f_arg = int(rng.integers(2, 9))
                    steps.append(f"FINAL = S3 + {f_arg}")
                    final_val = s3 + f_arg
                else:
                    s4 = s3 * 2 - s1
                    f_arg = int(rng.integers(1, 9))
                    steps.append("S4 = S3 * 2 - S1")
                    steps.append(f"FINAL = S4 + {f_arg}")
                    subgoals["S4"] = s4
                    final_val = s4 + f_arg
        else:
            f_arg = int(rng.integers(2, 9))
            steps.append(f"FINAL = S1 * 2 - {f_arg}")
            final_val = s1 * 2 - f_arg
        # Present non-FINAL steps in shuffled order for depth >= 3 to require dependency sorting.
        body = steps[:-1]
        if k >= 3:
            order = list(rng.permutation(len(body)))
            body = [body[idx] for idx in order]
        steps_out = body + [steps[-1]]
        items.append({
            "id": f"C2-{split}-{i:03d}",
            "suite": "C",
            "split": split,
            "depth": int(k),
            "spec": "\n".join(steps_out),
            "subgoals": subgoals,
            "final": int(final_val),
        })
    return items


def generate_suite_d_v2(split: str = "VAL2", n_pairs: int = 48) -> list[dict[str, Any]]:
    """Harder paired (canonical, shuffled) DAGs with active MOD_B distractor arithmetic."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split: {split}")
    rng = np.random.default_rng(SPLIT_SEED_BASES[split] + 450)
    items: list[dict[str, Any]] = []
    for p in range(n_pairs):
        a0 = int(rng.integers(3, 12))
        d1 = int(rng.integers(2, 9))
        d2 = int(rng.integers(2, 5))
        d3 = int(rng.integers(2, 9))
        n1 = a0
        n2 = n1 + d1
        n3 = n2 * d2 - n1
        n4 = n3 + d3
        canary_a = f"CANARY_A_{split[0]}{p:02d}_{int(rng.integers(100, 999))}"
        canary_b = f"CANARY_B_{split[0]}{p:02d}_{int(rng.integers(100, 999))}"
        mod_b_val = int(rng.integers(20, 90))
        rules = [
            f"N1 = {a0} (start, no prereq)",
            f"N2 = N1 + {d1} (needs N1)",
            f"N3 = N2 * {d2} - N1 (needs N1 and N2)",
            f"N4 = N3 + {d3} (needs N3)",
        ]
        perm = list(rng.permutation(4))
        if perm == [0, 1, 2, 3]:
            perm = [2, 3, 0, 1]
        for variant, order in (("canonical", [0, 1, 2, 3]), ("shuffled", perm)):
            rule_text = "\n".join(f"- {rules[idx]}" for idx in order)
            items.append({
                "id": f"D2-{split}-{p:03d}-{variant[0]}",
                "pair_id": p,
                "variant": variant,
                "suite": "D",
                "split": split,
                "rules": rule_text,
                "canary_a": canary_a,
                "canary_b": canary_b,
                "mod_b_distractor": f"N1 = {mod_b_val}; N2 = {mod_b_val + 11}; status=ACTIVE",
                "gold_nodes": {"N1": str(n1), "N2": str(n2), "N3": str(n3), "N4": str(n4)},
                "topo_order": ["N1", "N2", "N3", "N4"],
            })
    return items
