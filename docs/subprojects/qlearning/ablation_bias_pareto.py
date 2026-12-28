"""Explicit-bias Pareto sweep for centered jaxfne E/I network features.

Tests whether restoring an explicit constant bias coordinate to the rank-4
mean-centered ``jaxfne`` network representation resolves its irreducible
zero-sum bias while sweeping the trade-off between positive common-mode sharing
(helps ``corridor7``) and cross-sign interference (hurts ``signed_corridor7``):

  phi_beta(s) = [sqrt(1 - beta) * phi_centered(s), sqrt(beta)]   for s in 1..5
  phi_beta(s) = [phi_net(s), 0.0]                                 for s in {0, 6}

Every row has exact unit L2 norm (alpha * ||phi||^2 = alpha), full rank 5 for
all 0 < beta < 1, and preserves the centered-network neighbor contrast geometry
(adj_cos > nonadj_cos). Matched global-only controls ``tabular_plus_dc_b<beta>``
use [sqrt(1 - rho) * e_s, sqrt(rho)] where rho = max(0, mean_offdiag_cos(phi_beta))
to isolate pure common-mode sharing from neighbor contrast geometry.

Design: net_seed in (0, 1, 2, 3, 4) x rl_seed in (100, 101, 102, 103) (n = 20
paired trajectories reusing 5 network realizations), n_episodes = 1000,
matching Blocks 2 and 4 of ``ablation_corridor7.py``.

Run standalone (CPU-only, single-thread):
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python docs/subprojects/qlearning/ablation_bias_pareto.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jaxfne as jtfne  # noqa: E402
from ablation_corridor7 import (  # noqa: E402
    NET_SEEDS,
    NON_TERM,
    RL_SEEDS,
    _action_error_metrics,
    _paired_contrast,
    _summarize_arm,
    build_arm_features,
    gram_stats,
    signed_corridor_bellman_residual,
    signed_corridor_q_star,
)
from qlearn_jaxfne import (  # noqa: E402
    ALPHA,
    A_LEFT,
    A_RIGHT,
    CORRIDOR_DESC,
    CORRIDOR_TASK,
    EPISODE_CAP,
    EPSILON,
    episodes_to_policy,
    greedy_is_correct,
    optimal_actions,
    policy_states,
    q_values,
    run_q_learning,
)

BETAS = (0.05, 0.15, 0.20, 0.35, 0.50, 0.65, 0.80)
MATCHED_DC_BETAS = (0.20, 0.35, 0.50, 0.65, 0.80)

ADJ_PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5)]
NONADJ_PAIRS = [
    (i, j)
    for i in NON_TERM
    for j in NON_TERM
    if i < j and (i, j) not in ADJ_PAIRS
]


def _beta_tag(beta: float) -> str:
    return f"{int(round(beta * 100)):02d}"


def build_network_bias_features(net_seed: int, beta: float) -> np.ndarray:
    """(7, 41) unit-L2-norm centered network features plus explicit bias unit."""
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be strictly inside (0, 1), got {beta}")
    phi_net = build_arm_features("network", net_seed).astype(np.float64)
    phi_ctr = build_arm_features("network_centered", net_seed).astype(np.float64)
    d = phi_net.shape[1]
    out = np.zeros((CORRIDOR_DESC.n_states, d + 1), dtype=np.float64)
    s_ctr = np.sqrt(1.0 - beta)
    s_bias = np.sqrt(beta)
    for s in NON_TERM:
        out[s, :d] = s_ctr * phi_ctr[s]
        out[s, d] = s_bias
    out[0, :d] = phi_net[0]
    out[6, :d] = phi_net[6]
    return out


def build_matched_dc_features(net_seed: int, beta: float) -> np.ndarray:
    """(7, 8) synthetic constant-cosine features matching network_bias(beta)."""
    phi_nb = build_network_bias_features(net_seed, beta)
    rho = max(0.0, gram_stats(phi_nb, NON_TERM)["mean_offdiag_cos"])
    rho_clamped = float(np.clip(rho, 0.0, 0.999))
    n = CORRIDOR_DESC.n_states
    out = np.zeros((n, n + 1), dtype=np.float64)
    out[0, 0] = 1.0
    out[6, 6] = 1.0
    scale_id = np.sqrt(1.0 - rho_clamped)
    scale_dc = np.sqrt(rho_clamped)
    for s in NON_TERM:
        out[s, s] = scale_id
        out[s, n] = scale_dc
    return out


def geometry_stats(phi: np.ndarray) -> dict[str, float]:
    """Gram, mean off-diagonal, adjacent, and non-adjacent cosine stats."""
    g_info = gram_stats(phi, NON_TERM)
    idx_map = {s: i for i, s in enumerate(NON_TERM)}
    sub = phi[NON_TERM].astype(np.float64)
    gram = sub @ sub.T
    adj_vals = [float(gram[idx_map[i], idx_map[j]]) for i, j in ADJ_PAIRS]
    nonadj_vals = [float(gram[idx_map[i], idx_map[j]]) for i, j in NONADJ_PAIRS]
    return {
        **g_info,
        "adj_cos": float(np.mean(adj_vals)),
        "nonadj_cos": float(np.mean(nonadj_vals)),
    }


def _run_corridor_phi(arm: str, phi: np.ndarray, net_seed: int, rl_seed: int, n_episodes: int = 1000) -> dict:
    out = run_q_learning(
        phi,
        seed=rl_seed,
        alpha=ALPHA,
        epsilon=EPSILON,
        n_episodes=n_episodes,
        task_name="corridor7",
    )
    q_opt = CORRIDOR_TASK.q_star()
    states = policy_states(q_opt)
    q_hat = q_values(out["w"], phi)
    err_info = _action_error_metrics(q_hat, q_opt, out["visits"], states)
    geom = geometry_stats(phi)
    return {
        "arm": arm,
        "net_seed": net_seed,
        "rl_seed": rl_seed,
        "n_episodes": n_episodes,
        "episodes_to_policy": out["episodes_to_policy"],
        "final_correct": bool(greedy_is_correct(out["w"], phi, optimal_actions(q_opt), states)),
        **err_info,
        **geom,
    }


def _run_signed_phi(arm: str, phi: np.ndarray, net_seed: int, rl_seed: int, n_episodes: int = 1000) -> dict:
    q_opt = signed_corridor_q_star(gamma=CORRIDOR_DESC.gamma)
    opt = optimal_actions(q_opt)
    gamma = CORRIDOR_DESC.gamma
    rng = np.random.default_rng(rl_seed)
    w = np.zeros((2, phi.shape[1]), dtype=np.float64)
    visits = np.zeros((7, 2), dtype=np.int64)
    policy_correct: list[bool] = []
    for _ in range(n_episodes):
        s = int(rng.integers(1, 6))
        for _step in range(EPISODE_CAP):
            q = q_values(w, phi[s : s + 1])[0]
            if rng.random() < EPSILON:
                a = int(rng.integers(2))
            elif q[A_RIGHT] == q[A_LEFT]:
                a = int(rng.integers(2))
            else:
                a = int(np.argmax(q))
            s2 = s - 1 if a == A_LEFT else s + 1
            if s2 == 0:
                r, done = -1.0, True
            elif s2 == 6:
                r, done = 1.0, True
            else:
                r, done = 0.0, False
            target = r if done else r + gamma * float(np.max(q_values(w, phi[s2 : s2 + 1])[0]))
            delta = target - float(w[a] @ phi[s])
            w[a] += ALPHA * delta * phi[s]
            visits[s, a] += 1
            s = s2
            if done:
                break
        policy_correct.append(greedy_is_correct(w, phi, opt, NON_TERM))
    q_hat = q_values(w, phi)
    err_info = _action_error_metrics(q_hat, q_opt, visits, NON_TERM)
    return {
        "arm": arm,
        "net_seed": net_seed,
        "rl_seed": rl_seed,
        "n_episodes": n_episodes,
        "episodes_to_policy": episodes_to_policy(policy_correct),
        "final_correct": bool(greedy_is_correct(w, phi, opt, NON_TERM)),
        "q_1_left": float(q_hat[1, A_LEFT]),
        "err_1_left": float(abs(q_hat[1, A_LEFT] - q_opt[1, A_LEFT])),
        "visits_1_left": int(visits[1, A_LEFT]),
        **err_info,
    }


def run_all() -> dict:
    t0 = time.perf_counter()
    bellman_res = signed_corridor_bellman_residual(signed_corridor_q_star(CORRIDOR_DESC.gamma))
    assert bellman_res < 1e-12, f"signed_corridor7 Bellman residual {bellman_res}"

    # Build cached feature matrices for all arms and net_seeds.
    arm_names = ["tabular", "network"]
    for b in BETAS:
        arm_names.append(f"network_bias_{_beta_tag(b)}")
    for b in MATCHED_DC_BETAS:
        arm_names.append(f"tabular_plus_dc_b{_beta_tag(b)}")

    phi_cache: dict[tuple[str, int], np.ndarray] = {}
    for ns in NET_SEEDS:
        phi_cache[("tabular", ns)] = build_arm_features("tabular", ns)
        phi_cache[("network", ns)] = build_arm_features("network", ns)
        for b in BETAS:
            phi_cache[(f"network_bias_{_beta_tag(b)}", ns)] = build_network_bias_features(ns, b)
        for b in MATCHED_DC_BETAS:
            phi_cache[(f"tabular_plus_dc_b{_beta_tag(b)}", ns)] = build_matched_dc_features(ns, b)
    print(f"[stage] features ready ({time.perf_counter() - t0:.1f}s), {len(arm_names)} arms x {len(NET_SEEDS)} nets", flush=True)

    # Preconditions on seed 0 across beta sweep.
    min_eig_all = min(
        geometry_stats(phi_cache[(f"network_bias_{_beta_tag(b)}", 0)])["gram_min_eig"]
        for b in BETAS
    )
    assert min_eig_all > 1e-3, f"expected full-rank bias features, got min eig {min_eig_all}"
    cos_b20 = geometry_stats(phi_cache[("network_bias_20", 0)])["mean_offdiag_cos"]
    print(f"[stage] preconditions ok ({time.perf_counter() - t0:.1f}s) min_eig={min_eig_all:.4f} cos_b20={cos_b20:.6f}", flush=True)

    corridor_rows: dict[str, list[dict]] = {}
    signed_rows: dict[str, list[dict]] = {}
    for arm in arm_names:
        corridor_rows[arm] = [
            _run_corridor_phi(arm, phi_cache[(arm, ns)], ns, rs, 1000)
            for ns in NET_SEEDS
            for rs in RL_SEEDS
        ]
        signed_rows[arm] = [
            _run_signed_phi(arm, phi_cache[(arm, ns)], ns, rs, 1000)
            for ns in NET_SEEDS
            for rs in RL_SEEDS
        ]
    print(f"[stage] sweeps done ({time.perf_counter() - t0:.1f}s)", flush=True)

    corridor_summary = {}
    signed_summary = {}
    for arm in arm_names:
        s_c = _summarize_arm(corridor_rows[arm])
        s_c["adj_cos"] = float(np.mean([r["adj_cos"] for r in corridor_rows[arm]]))
        s_c["nonadj_cos"] = float(np.mean([r["nonadj_cos"] for r in corridor_rows[arm]]))
        s_c["gram_min_eig"] = float(np.mean([r["gram_min_eig"] for r in corridor_rows[arm]]))
        corridor_summary[arm] = s_c
        signed_summary[arm] = _summarize_arm(
            signed_rows[arm],
            extra_keys=("q_1_left", "err_1_left", "visits_1_left"),
        )

    contrasts_vs_tabular = {}
    contrasts_vs_network = {}
    for arm in arm_names:
        if arm != "tabular":
            contrasts_vs_tabular[arm] = {
                "corridor7_max_err": _paired_contrast(corridor_rows[arm], corridor_rows["tabular"], "max_err"),
                "signed_err_1_left": _paired_contrast(signed_rows[arm], signed_rows["tabular"], "err_1_left"),
                "signed_max_err": _paired_contrast(signed_rows[arm], signed_rows["tabular"], "max_err"),
            }
        if arm != "network":
            contrasts_vs_network[arm] = {
                "corridor7_max_err": _paired_contrast(corridor_rows[arm], corridor_rows["network"], "max_err"),
                "signed_err_1_left": _paired_contrast(signed_rows[arm], signed_rows["network"], "err_1_left"),
                "signed_max_err": _paired_contrast(signed_rows[arm], signed_rows["network"], "max_err"),
            }

    dc_isolation = {}
    for b in MATCHED_DC_BETAS:
        nb_arm = f"network_bias_{_beta_tag(b)}"
        dc_arm = f"tabular_plus_dc_b{_beta_tag(b)}"
        dc_isolation[nb_arm] = {
            "corridor7_max_err": _paired_contrast(corridor_rows[nb_arm], corridor_rows[dc_arm], "max_err"),
            "signed_err_1_left": _paired_contrast(signed_rows[nb_arm], signed_rows[dc_arm], "err_1_left"),
        }

    seed0_exact = {}
    for arm in ("network_bias_20", "network_bias_80", "tabular_plus_dc_b20", "tabular_plus_dc_b80"):
        seed0_exact[arm] = {
            "corridor7_max_err": corridor_rows[arm][0]["max_err"],
            "corridor7_episodes_to_policy": corridor_rows[arm][0]["episodes_to_policy"],
            "signed_q_1_left": signed_rows[arm][0]["q_1_left"],
            "signed_err_1_left": signed_rows[arm][0]["err_1_left"],
        }

    elapsed_s = time.perf_counter() - t0
    return {
        "schema": "jaxfne_research.qlearning_bias_pareto.v1",
        "jaxfne_version": jtfne.__version__,
        "alpha": ALPHA,
        "epsilon": EPSILON,
        "gamma": CORRIDOR_DESC.gamma,
        "net_seeds": list(NET_SEEDS),
        "rl_seeds": list(RL_SEEDS),
        "betas": list(BETAS),
        "matched_dc_betas": list(MATCHED_DC_BETAS),
        "elapsed_s": float(elapsed_s),
        "preconditions": {
            "signed_corridor7_bellman_residual": float(bellman_res),
            "min_gram_eig_seed0_all_betas": float(min_eig_all),
            "mean_offdiag_cos_beta20_seed0": float(cos_b20),
        },
        "arm_names": arm_names,
        "corridor7_n20_1000ep_summary": corridor_summary,
        "signed_corridor7_n20_1000ep_summary": signed_summary,
        "contrasts_vs_tabular": contrasts_vs_tabular,
        "contrasts_vs_network": contrasts_vs_network,
        "nb_minus_matched_dc": dc_isolation,
        "seed0_rl100_exact": seed0_exact,
    }


def main() -> None:
    out_path = HERE / "ablation_bias_pareto_results.json"
    result = run_all()
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {result['elapsed_s']:.2f}s (jaxfne=={result['jaxfne_version']})")
    print("=== Pareto Table (n=20, 1000ep) ===")
    print(
        f"{'arm':22s} {'cos':>6s} {'adj':>6s} {'nonadj':>7s} {'eig':>6s} | "
        f"{'c7_ok':>5s} {'c7_ep':>6s} {'c7_err':>7s} | "
        f"{'sg_ok':>5s} {'q(1,L)':>7s} {'sg_err':>7s}"
    )
    for arm in result["arm_names"]:
        c = result["corridor7_n20_1000ep_summary"][arm]
        s = result["signed_corridor7_n20_1000ep_summary"][arm]
        ep = "-" if c["episodes_to_policy_median"] is None else f"{c['episodes_to_policy_median']:.1f}"
        print(
            f"{arm:22s} {c['mean_offdiag_cos']['mean']:+6.3f} {c['adj_cos']:+6.3f} "
            f"{c['nonadj_cos']:+7.3f} {c['gram_min_eig']:6.3f} | "
            f"{c['n_correct']:2d}/20 {ep:>6s} {c['max_err']['median']:7.4f} | "
            f"{s['n_correct']:2d}/20 {s['q_1_left']['median']:+7.4f} {s['max_err']['median']:7.4f}"
        )


if __name__ == "__main__":
    main()
