"""Controlled mechanism ablation for the corridor7 Q-learning study.

Tests why the overlapping ``jaxfne`` E/I network state code shows lower
``max |Q - Q*|`` than one-hot tabular features on ``corridor7`` at
``n_episodes = 1000``, ``alpha = 0.1``, ``epsilon = 0.1``:

  - Block 1: net_seed = rl_seed in 0..4 (n = 5), n_episodes = 1000 (exact README parity).
  - Block 2: net_seed in 0..4 x rl_seed in (100, 101, 102, 103) (n = 20 paired
    trajectories, reusing the 5 cached network feature sets), n_episodes = 1000.
  - Block 3: net_seed = rl_seed in 0..4 (n = 5), n_episodes = 10_000 (horizon check).
  - Block 4: ``signed_corridor7`` falsifier (left terminal r = -1, right r = +1),
    net_seed in 0..4 x rl_seed in (100, 101, 102, 103) (n = 20), plus
    net_seed = rl_seed in 0..4, n_episodes = 1000.

Eight unit-L2-norm feature arms:
  1. tabular            exact one-hot np.eye(7)
  2. network            existing jaxfne E/I network (rec_ee weight 1.0)
  3. network_norec      identical jaxfne E/I network with rec_ee weight 0.0
  4. driven_binary      deterministic unit-norm indicator of driven_cells(s)
  5. network_orth       Lowdin orthogonalization of network rows 1..5
  6. network_centered   mean-centered (across 1..5) and re-normalized network rows
  7. tabular_plus_dc    synthetic [sqrt(1-rho)*e_s, sqrt(rho)] matching network mean cos
  8. network_perm_states non-adjacent permutation of network rows 1..5 (1->1,2->3,3->5,4->2,5->4)

Run standalone (CPU-only, single-thread):
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    /home/hamm/.venvs/jomission0519gpu/bin/python docs/subprojects/qlearning/ablation_corridor7.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jaxfne as jtfne  # noqa: E402
from qlearn_jaxfne import (  # noqa: E402
    ALPHA,
    A_LEFT,
    A_RIGHT,
    CORRIDOR_DESC,
    CORRIDOR_TASK,
    DRIVE_GAIN,
    DT_MS,
    EPISODE_CAP,
    EPSILON,
    N_E,
    N_NEURONS,
    RECURRENT_P,
    STIM_MS,
    corridor_features,
    driven_cells,
    episodes_to_policy,
    greedy_is_correct,
    optimal_actions,
    policy_states,
    q_values,
    run_q_learning,
)

ARMS = (
    "tabular",
    "network",
    "network_norec",
    "driven_binary",
    "network_orth",
    "network_centered",
    "tabular_plus_dc",
    "network_perm_states",
)

SIGNED_ARMS = (
    "tabular",
    "network",
    "tabular_plus_dc",
    "network_centered",
    "network_orth",
)

NON_TERM = [1, 2, 3, 4, 5]
PERM_MAP = {1: 1, 2: 3, 3: 5, 4: 2, 5: 4}
NET_SEEDS = (0, 1, 2, 3, 4)
RL_SEEDS = (100, 101, 102, 103)

_NOREC_MODEL_CACHE: dict[int, object] = {}
_NOREC_PHI_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _build_norec_model(seed: int):
    """40 E + 10 I network identical to build_model except E->E weight is 0.0."""
    cfg = (
        jtfne.configuration()
        .network(
            name="qlearn_chain",
            kind="balanced_ei_population",
            n=N_NEURONS,
            cell_types={"E": 0.8, "I": 0.2},
        )
        .connections(
            name="rec_ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=RECURRENT_P,
            weight=0.0,
        )
        .connectivity(edge_seed=int(seed))
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="declared_proxy",
            gauge="mean_zero",
        )
        .probe(name="spike_probe", modes=["spikes"])
    )
    return jtfne.construct(cfg)


def _phi_norec(seed: int, s: int) -> np.ndarray:
    """Unit-L2-norm E spike-count feature with E->E recurrent weight set to 0.0."""
    key = (int(seed), int(s))
    if key not in _NOREC_PHI_CACHE:
        if key[0] not in _NOREC_MODEL_CACHE:
            _NOREC_MODEL_CACHE[key[0]] = _build_norec_model(key[0])
        model = _NOREC_MODEL_CACHE[key[0]]
        sched = jtfne.stimulus_schedule(
            [
                {
                    "onset_ms": 0.0,
                    "duration_ms": STIM_MS,
                    "amplitude": DRIVE_GAIN,
                    "label": f"state_{s}",
                    "is_drive_event": True,
                    "target_indices": driven_cells(key[1]),
                }
            ],
            N_NEURONS,
        )
        sim = jtfne.simulation(
            duration_ms=STIM_MS,
            dt_ms=DT_MS,
            seed=seed,
            record_sources=False,
            record_fields=False,
            runtime=jtfne.runtime(recurrent_backend="edge_list", seed=seed),
        )
        signals = model.simulate(sim, paradigm=sched)
        counts = np.asarray(signals.spikes)[:, :N_E].sum(axis=0)
        assert counts.sum() > 0, f"norec phi({seed}, {s}) has no spikes"
        v = (counts / counts.max()).astype(np.float64)
        _NOREC_PHI_CACHE[key] = (v / np.linalg.norm(v)).astype(np.float32)
    return _NOREC_PHI_CACHE[key]


def gram_stats(phi: np.ndarray, states: list[int] = NON_TERM) -> dict[str, float]:
    """Pairwise cosine and Gram condition stats across listed state rows."""
    sub = phi[states].astype(np.float64)
    gram = sub @ sub.T
    mask = ~np.eye(len(states), dtype=bool)
    offdiag = gram[mask]
    eigvals = np.linalg.eigvalsh(gram)
    cond = float(eigvals.max() / max(eigvals.min(), 1e-15))
    return {
        "mean_offdiag_cos": float(offdiag.mean()),
        "min_offdiag_cos": float(offdiag.min()),
        "max_offdiag_cos": float(offdiag.max()),
        "gram_cond": cond,
        "gram_min_eig": float(eigvals.min()),
    }


def _lowdin_orth_rows(phi_net: np.ndarray) -> np.ndarray:
    """Symmetric Lowdin orthogonalization of rows 1..5; terminals stay unit norm."""
    out = np.zeros_like(phi_net, dtype=np.float64)
    sub = phi_net[NON_TERM].astype(np.float64)
    gram = sub @ sub.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    assert eigvals.min() > 1e-10, f"rank-deficient network rows: min eig {eigvals.min()}"
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    orth_sub = inv_sqrt @ sub
    for i, s in enumerate(NON_TERM):
        out[s] = orth_sub[i]
    # Place terminal rows 0 and 6 in the orthogonal complement of rows 1..5.
    _, _, vt = np.linalg.svd(orth_sub, full_matrices=True)
    out[0] = vt[len(NON_TERM)]
    out[6] = vt[len(NON_TERM) + 1]
    return out


def build_arm_features(arm: str, seed: int) -> np.ndarray:
    """Construct (7, d) unit-L2-norm feature matrix for the requested arm and seed."""
    n = CORRIDOR_DESC.n_states
    if arm == "tabular":
        return corridor_features("tabular", seed)
    if arm == "network":
        return corridor_features("network", seed)
    if arm == "network_norec":
        return np.stack([_phi_norec(seed, s) for s in range(n)]).astype(np.float64)
    if arm == "driven_binary":
        mat = np.zeros((n, N_E), dtype=np.float64)
        for s in range(n):
            idx = driven_cells(s)
            mat[s, idx] = 1.0 / np.sqrt(len(idx))
        return mat
    phi_net = corridor_features("network", seed)
    if arm == "network_orth":
        return _lowdin_orth_rows(phi_net)
    if arm == "network_centered":
        out = phi_net.copy()
        mean_vec = phi_net[NON_TERM].mean(axis=0)
        for s in NON_TERM:
            v = phi_net[s] - mean_vec
            out[s] = v / np.linalg.norm(v)
        return out
    if arm == "tabular_plus_dc":
        rho = gram_stats(phi_net)["mean_offdiag_cos"]
        rho_clamped = float(np.clip(rho, 0.0, 0.999))
        out = np.zeros((n, n + 1), dtype=np.float64)
        out[0, 0] = 1.0
        out[6, 6] = 1.0
        scale_id = np.sqrt(1.0 - rho_clamped)
        scale_dc = np.sqrt(rho_clamped)
        for s in NON_TERM:
            out[s, s] = scale_id
            out[s, n] = scale_dc
        return out
    if arm == "network_perm_states":
        out = phi_net.copy()
        for s_dst, s_src in PERM_MAP.items():
            out[s_dst] = phi_net[s_src]
        return out
    raise ValueError(f"unknown arm: {arm!r}")


def _action_error_metrics(
    q_hat: np.ndarray,
    q_opt: np.ndarray,
    visits: np.ndarray,
    states: list[int],
) -> dict[str, float | int]:
    opt_mask = optimal_actions(q_opt)
    abs_err = np.abs(q_hat - q_opt)
    opt_errs = [float(abs_err[s, a]) for s in states for a in (A_LEFT, A_RIGHT) if opt_mask[s, a]]
    sub_errs = [float(abs_err[s, a]) for s in states for a in (A_LEFT, A_RIGHT) if not opt_mask[s, a]]
    opt_vis = [int(visits[s, a]) for s in states for a in (A_LEFT, A_RIGHT) if opt_mask[s, a]]
    sub_vis = [int(visits[s, a]) for s in states for a in (A_LEFT, A_RIGHT) if not opt_mask[s, a]]
    return {
        "max_err": float(abs_err[states].max()),
        "max_err_opt": float(max(opt_errs)),
        "max_err_subopt": float(max(sub_errs)),
        "mean_err_opt": float(np.mean(opt_errs)),
        "mean_err_subopt": float(np.mean(sub_errs)),
        "min_visits_subopt": int(min(sub_vis)),
        "mean_visits_subopt": float(np.mean(sub_vis)),
        "mean_visits_opt": float(np.mean(opt_vis)),
    }


def run_corridor_arm(
    arm: str,
    net_seed: int,
    n_episodes: int = 1000,
    *,
    rl_seed: int | None = None,
) -> dict:
    """Run linear Q-learning on corridor7 for one (arm, net_seed, rl_seed, n_episodes)."""
    eff_rl_seed = net_seed if rl_seed is None else rl_seed
    phi = build_arm_features(arm, net_seed)
    out = run_q_learning(
        phi,
        seed=eff_rl_seed,
        alpha=ALPHA,
        epsilon=EPSILON,
        n_episodes=n_episodes,
        task_name="corridor7",
    )
    q_opt = CORRIDOR_TASK.q_star()
    states = policy_states(q_opt)
    q_hat = q_values(out["w"], phi)
    err_info = _action_error_metrics(q_hat, q_opt, out["visits"], states)
    g_info = gram_stats(phi, states)
    return {
        "arm": arm,
        "seed": eff_rl_seed,
        "net_seed": net_seed,
        "rl_seed": eff_rl_seed,
        "n_episodes": n_episodes,
        "episodes_to_policy": out["episodes_to_policy"],
        "final_correct": bool(greedy_is_correct(out["w"], phi, optimal_actions(q_opt), states)),
        **err_info,
        **g_info,
    }


def signed_corridor_q_star(gamma: float = 0.9) -> np.ndarray:
    """Analytic Q* for signed_corridor7 (terminal 0 pays -1.0, terminal 6 pays +1.0)."""
    q = np.zeros((7, 2), dtype=np.float64)
    for s in NON_TERM:
        q[s, A_RIGHT] = gamma ** (5 - s)
    q[1, A_LEFT] = -1.0
    for s in (2, 3, 4, 5):
        q[s, A_LEFT] = gamma * q[s - 1, A_RIGHT]
    return q


def signed_corridor_bellman_residual(q: np.ndarray, gamma: float = 0.9) -> float:
    """Maximum Bellman optimality residual across non-terminal states 1..5."""
    res = 0.0
    for s in NON_TERM:
        for a, s2 in ((A_LEFT, s - 1), (A_RIGHT, s + 1)):
            if s2 == 0:
                target = -1.0
            elif s2 == 6:
                target = 1.0
            else:
                target = gamma * float(q[s2].max())
            res = max(res, abs(float(q[s, a]) - target))
    return res


def run_signed_corridor_arm(
    arm: str,
    net_seed: int,
    n_episodes: int = 1000,
    *,
    rl_seed: int | None = None,
) -> dict:
    """Run linear Q-learning on signed_corridor7 (left terminal r=-1, right r=+1)."""
    eff_rl_seed = net_seed if rl_seed is None else rl_seed
    phi = build_arm_features(arm, net_seed)
    q_opt = signed_corridor_q_star(gamma=CORRIDOR_DESC.gamma)
    opt = optimal_actions(q_opt)
    gamma = CORRIDOR_DESC.gamma
    rng = np.random.default_rng(eff_rl_seed)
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
        "seed": eff_rl_seed,
        "net_seed": net_seed,
        "rl_seed": eff_rl_seed,
        "n_episodes": n_episodes,
        "episodes_to_policy": episodes_to_policy(policy_correct),
        "final_correct": bool(greedy_is_correct(w, phi, opt, NON_TERM)),
        "q_1_left": float(q_hat[1, A_LEFT]),
        "err_1_left": float(abs(q_hat[1, A_LEFT] - q_opt[1, A_LEFT])),
        "visits_1_left": int(visits[1, A_LEFT]),
        **err_info,
    }


def _summarize_metric(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _summarize_arm(rows: list[dict], extra_keys: tuple[str, ...] = ()) -> dict:
    ep_vals = [r["episodes_to_policy"] for r in rows if r["episodes_to_policy"] is not None]
    out = {
        "n": len(rows),
        "n_correct": sum(1 for r in rows if r["final_correct"]),
        "max_err": _summarize_metric([r["max_err"] for r in rows]),
        "max_err_opt": _summarize_metric([r["max_err_opt"] for r in rows]),
        "max_err_subopt": _summarize_metric([r["max_err_subopt"] for r in rows]),
        "min_visits_subopt": _summarize_metric([r["min_visits_subopt"] for r in rows]),
        "episodes_to_policy_median": float(np.median(ep_vals)) if ep_vals else None,
        "episodes_to_policy_n_reached": len(ep_vals),
    }
    if "mean_offdiag_cos" in rows[0]:
        out["mean_offdiag_cos"] = _summarize_metric([r["mean_offdiag_cos"] for r in rows])
        out["gram_cond"] = _summarize_metric([r["gram_cond"] for r in rows])
    for k in extra_keys:
        out[k] = _summarize_metric([r[k] for r in rows])
    return out


def _paired_contrast(rows_a: list[dict], rows_b: list[dict], key: str) -> dict:
    a = np.asarray([r[key] for r in rows_a], dtype=np.float64)
    b = np.asarray([r[key] for r in rows_b], dtype=np.float64)
    diff = a - b
    nonzero = int(np.count_nonzero(np.abs(diff) > 1e-12))
    p_val = float(wilcoxon(diff).pvalue) if nonzero > 0 else 1.0
    return {
        "metric": key,
        "n": len(diff),
        "mean_diff_a_minus_b": float(diff.mean()),
        "median_diff_a_minus_b": float(np.median(diff)),
        "n_a_lt_b": int(np.sum(diff < -1e-12)),
        "n_a_gt_b": int(np.sum(diff > 1e-12)),
        "wilcoxon_p": p_val,
    }


def run_all() -> dict:
    t0 = time.perf_counter()
    # Sanity checks before running.
    bellman_res = signed_corridor_bellman_residual(signed_corridor_q_star(CORRIDOR_DESC.gamma))
    assert bellman_res < 1e-12, f"signed_corridor7 Bellman residual {bellman_res}"

    phi_net0 = build_arm_features("network", 0)
    phi_norec0 = build_arm_features("network_norec", 0)
    norec_diff0 = float(np.abs(phi_net0 - phi_norec0).max())
    assert norec_diff0 > 0.0, "network_norec must differ from network"
    print(f"[stage] preconditions ok ({time.perf_counter() - t0:.1f}s) norec_diff0={norec_diff0:.4f}", flush=True)

    # Block 1: net_seed = rl_seed in 0..4, n_episodes = 1000 (README parity)
    b1_rows = {arm: [run_corridor_arm(arm, s, 1000) for s in NET_SEEDS] for arm in ARMS}
    print(f"[stage] block1 done ({time.perf_counter() - t0:.1f}s)", flush=True)
    # Block 2: net_seed in 0..4 x rl_seed in (100..103), n = 20 paired trajectories
    b2_rows = {
        arm: [
            run_corridor_arm(arm, ns, 1000, rl_seed=rs)
            for ns in NET_SEEDS
            for rs in RL_SEEDS
        ]
        for arm in ARMS
    }
    print(f"[stage] block2 done ({time.perf_counter() - t0:.1f}s)", flush=True)
    b2_summary = {arm: _summarize_arm(b2_rows[arm]) for arm in ARMS}
    b2_contrasts = {
        "network_vs_tabular": _paired_contrast(b2_rows["network"], b2_rows["tabular"], "max_err"),
        "tabular_plus_dc_vs_tabular": _paired_contrast(
            b2_rows["tabular_plus_dc"], b2_rows["tabular"], "max_err"
        ),
        "network_centered_vs_network": _paired_contrast(
            b2_rows["network_centered"], b2_rows["network"], "max_err"
        ),
        "network_perm_vs_network": _paired_contrast(
            b2_rows["network_perm_states"], b2_rows["network"], "max_err"
        ),
        "network_norec_vs_network": _paired_contrast(
            b2_rows["network_norec"], b2_rows["network"], "max_err"
        ),
        "driven_binary_vs_network": _paired_contrast(
            b2_rows["driven_binary"], b2_rows["network"], "max_err"
        ),
        "network_orth_vs_tabular": _paired_contrast(
            b2_rows["network_orth"], b2_rows["tabular"], "max_err"
        ),
    }

    # Block 3: net_seed = rl_seed in 0..4, n_episodes = 10_000 horizon check
    b3_rows = {
        arm: [run_corridor_arm(arm, s, 10_000) for s in NET_SEEDS]
        for arm in ("tabular", "network", "tabular_plus_dc", "network_centered", "network_orth")
    }
    print(f"[stage] block3 done ({time.perf_counter() - t0:.1f}s)", flush=True)
    b3_summary = {arm: _summarize_arm(rows) for arm, rows in b3_rows.items()}

    # Block 4: signed_corridor7 falsifier (n=20 paired + n=5 matched)
    b4_n5_rows = {
        arm: [run_signed_corridor_arm(arm, s, 1000) for s in NET_SEEDS] for arm in SIGNED_ARMS
    }
    b4_rows = {
        arm: [
            run_signed_corridor_arm(arm, ns, 1000, rl_seed=rs)
            for ns in NET_SEEDS
            for rs in RL_SEEDS
        ]
        for arm in SIGNED_ARMS
    }
    print(f"[stage] block4 done ({time.perf_counter() - t0:.1f}s)", flush=True)
    b4_n5_summary = {
        arm: _summarize_arm(rows, extra_keys=("q_1_left", "err_1_left", "visits_1_left"))
        for arm, rows in b4_n5_rows.items()
    }
    b4_summary = {
        arm: _summarize_arm(rows, extra_keys=("q_1_left", "err_1_left", "visits_1_left"))
        for arm, rows in b4_rows.items()
    }
    b4_contrasts = {
        "network_vs_tabular_err_1_left": _paired_contrast(
            b4_rows["network"], b4_rows["tabular"], "err_1_left"
        ),
        "tabular_plus_dc_vs_tabular_err_1_left": _paired_contrast(
            b4_rows["tabular_plus_dc"], b4_rows["tabular"], "err_1_left"
        ),
        "network_centered_vs_network_err_1_left": _paired_contrast(
            b4_rows["network_centered"], b4_rows["network"], "err_1_left"
        ),
        "network_vs_tabular_max_err": _paired_contrast(
            b4_rows["network"], b4_rows["tabular"], "max_err"
        ),
    }

    # Lowdin invariance check
    orth_max_diff = max(
        abs(r_o["max_err"] - r_t["max_err"])
        for r_o, r_t in zip(b2_rows["network_orth"], b2_rows["tabular"])
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "schema": "jaxfne_research.qlearning_corridor7_ablation.v1",
        "jaxfne_version": jtfne.__version__,
        "alpha": ALPHA,
        "epsilon": EPSILON,
        "gamma": CORRIDOR_DESC.gamma,
        "net_seeds": list(NET_SEEDS),
        "rl_seeds_n20": list(RL_SEEDS),
        "elapsed_s": float(elapsed_s),
        "preconditions": {
            "signed_corridor7_bellman_residual": float(bellman_res),
            "network_norec_max_diff_seed0": norec_diff0,
            "network_orth_vs_tabular_max_err_diff_n20": float(orth_max_diff),
        },
        "block1_seeds_0_4_1000ep": {
            arm: [
                {
                    k: r[k]
                    for k in (
                        "seed",
                        "episodes_to_policy",
                        "final_correct",
                        "max_err",
                        "max_err_opt",
                        "max_err_subopt",
                        "min_visits_subopt",
                        "mean_offdiag_cos",
                        "gram_cond",
                    )
                }
                for r in rows
            ]
            for arm, rows in b1_rows.items()
        },
        "block2_n20_1000ep_summary": b2_summary,
        "block2_paired_contrasts": b2_contrasts,
        "block3_seeds_0_4_10000ep_summary": b3_summary,
        "block4_signed_corridor7_seeds_0_4_1000ep_summary": b4_n5_summary,
        "block4_signed_corridor7_n20_1000ep_summary": b4_summary,
        "block4_signed_corridor7_contrasts": b4_contrasts,
    }


def main() -> None:
    out_path = HERE / "ablation_corridor7_results.json"
    result = run_all()
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {result['elapsed_s']:.2f}s (jaxfne=={result['jaxfne_version']})")
    print("=== Preconditions ===")
    print(json.dumps(result["preconditions"], indent=2))
    print("=== Block 2 (n=20, 1000ep) max_err ===")
    for arm in ARMS:
        s = result["block2_n20_1000ep_summary"][arm]
        print(
            f"  {arm:20s}  ok={s['n_correct']:2d}/20  ep_med={str(s['episodes_to_policy_median']):6s}  "
            f"cos={s['mean_offdiag_cos']['mean']:.3f}  "
            f"max_err={s['max_err']['median']:.4f} (IQR {s['max_err']['iqr']:.4f})  "
            f"opt={s['max_err_opt']['median']:.4f}  sub={s['max_err_subopt']['median']:.4f}"
        )
    print("=== Block 3 (n=5, 10000ep) max_err ===")
    for arm, s in result["block3_seeds_0_4_10000ep_summary"].items():
        print(
            f"  {arm:20s}  ok={s['n_correct']:2d}/5   max_err={s['max_err']['median']:.4f}  "
            f"opt={s['max_err_opt']['median']:.4f}  sub={s['max_err_subopt']['median']:.4f}"
        )
    print("=== Block 4 signed_corridor7 (n=20, 1000ep) ===")
    for arm in SIGNED_ARMS:
        s = result["block4_signed_corridor7_n20_1000ep_summary"][arm]
        print(
            f"  {arm:20s}  ok={s['n_correct']:2d}/20  q(1,L)={s['q_1_left']['median']:+.4f}  "
            f"err(1,L)={s['err_1_left']['median']:.4f}  max_err={s['max_err']['median']:.4f}"
        )


if __name__ == "__main__":
    main()
