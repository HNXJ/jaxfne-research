# Q-learning on `jaxfne` E/I network features

Standalone demonstration study (learning rule: Watkins and Dayan 1992; no paper figure is the target).

## Provenance

Moved from `HNXJ/jaxfne@e5eec7af` (`artifacts/etudes/papers/qlearning/` and `dashboard/models/qlearning.md`) to `HNXJ/jaxfne-research` per HN's `2026-12-25` ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`), outside the `jaxfne` replication score.

## Question & formulation

Can a linear Q-learner read state from the spike counts of a `jaxfne` E/I network and learn the optimal policy of a small task, measured against the analytic optimum $Q^*$?

$$Q(s, a) = w_a \cdot \phi(s), \qquad w_a \leftarrow w_a + \alpha\left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]\phi(s)$$

- **Tasks (`jaxfne.tasks`):**
  - `chain5`: 5 states (0..4), start 0, right from 3 pays 1 and ends the episode, $\gamma = 0.9$. Analytic $Q^*(s, \text{right}) = 0.9^{3-s}$.
  - `corridor7`: 7 states (0..6), terminals 0 and 6 pay 1 on entry, start drawn uniformly from 1..5, $\gamma = 0.9$. Optimal action: left in 1–2, right in 4–5, either in 3.
- **State code (`qlearn_jaxfne.py`):** 40 E + 10 I Izhikevich network on the `edge_list` backend, one `connections()` rule adding E→E edges ($p = 0.5$, weight `1.0`), `connectivity(edge_seed=seed)`. State $s$ drives two neighbouring 8-cell E groups (`s mod 5`, `(s + 1) mod 5`) at amplitude `10.0` for `200 ms` (`dt = 0.5 ms`). $\phi(s)$ is the E spike-count vector divided by its max and scaled to unit L2 norm (keeping $\alpha \lVert\phi\rVert^2 = \alpha = 0.1$; max-normalised features reached `2.07–2.12`, above the stability limit `2`).
- **Agent:** $\epsilon$-greedy (`0.1`), $\alpha = 0.1$, `1000` episodes, seeds `0–4`. Controls: tabular (one-hot) and flat (constant unit vector).

## Recorded results (from `HNXJ/jaxfne`)

### `chain5` (`seeds 0–4`, `1000` episodes)

| seed | episodes-to-policy | final greedy correct | max abs(Q - Q*) |
|---|---|---|---|
| 0 | 1 | yes | 0.016768 |
| 1 | 1 | yes | 0.022400 |
| 2 | 1 | yes | 0.039509 |
| 3 | 1 | yes | 0.046058 |
| 4 | 1 | yes | 0.021577 |

`chain5` cannot discriminate: always-right is optimal in every non-terminal state.

### `corridor7` (`seeds 0–4`, `1000` episodes)

| features | seed | episodes-to-policy | final greedy, states 1..5 | final correct | max abs(Q - Q*), states 1..5 |
|---|---|---|---|---|---|
| flat | 0 | never | 1,1,1,1,1 | no | 0.253429 |
| flat | 1 | never | 0,0,0,0,0 | no | 0.273178 |
| flat | 2 | never | 0,0,0,0,0 | no | 0.214857 |
| flat | 3 | never | 0,0,0,0,0 | no | 0.356668 |
| flat | 4 | never | 0,0,0,0,0 | no | 0.364214 |
| tabular | 0 | 2 | 0,0,1,1,1 | yes | 0.315541 |
| tabular | 1 | 3 | 0,0,1,1,1 | yes | 0.340128 |
| tabular | 2 | 23 | 0,0,0,1,1 | yes | 0.395384 |
| tabular | 3 | never | 0,1,1,1,1 | no | 0.350974 |
| tabular | 4 | 6 | 0,0,1,1,1 | yes | 0.228817 |
| network | 0 | 486 | 0,0,1,1,1 | yes | 0.112915 |
| network | 1 | 454 | 0,0,1,1,1 | yes | 0.109080 |
| network | 2 | 222 | 0,0,0,1,1 | yes | 0.102670 |
| network | 3 | 235 | 0,0,1,1,1 | yes | 0.082039 |
| network | 4 | 313 | 0,0,1,1,1 | yes | 0.094881 |

## `corridor7` mechanism ablation (`jaxfne==0.5.19`, CPU `float32`)

Script: `ablation_corridor7.py` · Receipt: `ablation_corridor7_results.json` · Tests: `test_ablation_corridor7.py`.

To test why the `jaxfne` network code gives lower `max |Q - Q*|` than tabular one-hot features at `n_episodes = 1000` (`alpha = 0.1`, `epsilon = 0.1`), we compared eight unit-L2-norm representations across `net_seed in 0..4` × `rl_seed in (100, 101, 102, 103)` (`n = 20` paired trajectories reusing the 5 network realizations, separating network-realization variance from RL-exploration variance), plus `net_seed = rl_seed in 0..4` (`n = 5`) for parity and a `10_000`-episode horizon check.

### Preconditions
- `signed_corridor7` analytic $Q^*$ Bellman fixed-point residual: `1.11e-16`.
- `network_norec` (`rec_ee` weight `0.0`) differs from `network` (`weight = 1.0`): `max |phi_net - phi_norec| = 0.0263` on seed `0`.
- `network_orth` (symmetric Löwdin orthogonalization of rows `1..5`) has exact Gram matrix $I_5$ (`gram_cond = 1.00000000000003`). Individual `n = 20` trajectories differ from `tabular` by up to `0.1501` solely because exact `q[A_RIGHT] == q[A_LEFT]` tie-breaking in `qlearn_jaxfne.py` is broken by `~1e-16` float64 rounding; the distribution matches (`Wilcoxon p = 0.571`) and both hit `max_err < 3.3e-5` at `10_000` episodes (`tabular` max `2.97e-5`, `network_orth` max `3.29e-5`).
- Parity note on `net_seed = rl_seed in 0..4` (`1000` ep): `tabular` matches the earlier recorded table above to all 6 decimals; `network` under `jaxfne==0.5.19` CPU gives `max_err = 0.0745–0.0934` (`ep = 226–490`, `5/5` correct) versus `0.0820–0.1129` in the earlier `HNXJ/jaxfne` record.

### Block 2: `corridor7` (`n = 20`, `5` nets × `4` RL seeds, `1000` episodes)

| arm | correct | median ep-to-policy | mean off-diag cos | median `max_err` (IQR) | median `opt` | median `subopt` |
|---|---|---|---|---|---|---|
| `tabular` | 15/20 | 4.0 | 0.000 | 0.3546 (0.0352) | 0.2521 | 0.3485 |
| `network` | 20/20 | 227.5 | 0.765 | 0.0659 (0.0175) | 0.0301 | 0.0659 |
| `network_norec` (`w_ee = 0`) | 20/20 | 232.0 | 0.730 | 0.0624 (0.0161) | 0.0350 | 0.0624 |
| `driven_binary` | 20/20 | 9.0 | 0.250 | 0.1060 (0.0138) | 0.0908 | 0.0945 |
| `network_orth` (Löwdin) | 16/20 | 4.5 | 0.000 | 0.3198 (0.1005) | 0.2674 | 0.3023 |
| `network_centered` (rank 4) | 20/20 | 2.5 | -0.250 | 2.3246 (0.2293) | 1.6352 | 2.3246 |
| `tabular_plus_dc` (synthetic) | 20/20 | 241.0 | 0.765 | 0.1024 (0.0237) | 0.0195 | 0.1024 |
| `network_perm_states` | 20/20 | 838.5 | 0.765 | 0.1590 (0.0102) | 0.0136 | 0.1590 |

Key paired Wilcoxon contrasts (`n = 20`, `max_err`):
- `network` vs `tabular`: median diff `-0.2748` (`20/20` lower, `p = 1.91e-6`).
- `tabular_plus_dc` vs `tabular`: median diff `-0.2359` (`20/20` lower, `p = 1.91e-6`) — a purely synthetic common-mode vector reproduces most of the error reduction and the slow policy convergence (`241.0` vs `227.5` ep).
- `network_norec` vs `network`: median diff `-0.0047` (`13/20` lower, `p = 0.0296`) — E→E recurrence is not required for the lower error.
- `network_perm_states` vs `network`: median diff `+0.0886` (`20/20` higher, `p = 1.91e-6`; `838.5` vs `227.5` ep) — preserving spatial neighbor adjacency speeds convergence and lowers residual error relative to a non-adjacent permutation with identical Gram spectrum.
- `network_centered` vs `network`: median diff `+2.2595` (`20/20` higher, `p = 1.91e-6`) — subtracting the mean and renormalizing each row leaves a positive linear dependency $\sum_{s=1}^5 c_s \phi(s) = 0$ with $c_s = \lVert\phi_{\text{net}}(s) - \bar{\phi}\rVert_2 > 0$ (rank 4), forcing $\sum_{s=1}^5 c_s Q(s,a) = 0$, which cannot represent all-positive $Q^*$.

### Block 3: horizon check (`n = 5`, `10_000` episodes)

- `tabular`: `5/5` correct, median `max_err = 0.0000` (`max = 2.97e-5`).
- `network_orth`: `5/5` correct, median `max_err = 0.0000`.
- `network`: `5/5` correct, median `max_err = 0.0142`.
- `tabular_plus_dc`: `5/5` correct, median `max_err = 0.0043`.
- `network_centered`: `5/5` correct, median `max_err = 2.4666` (irreducible rank-4 bias).

### Block 4: `signed_corridor7` falsifier (`r = -1` at terminal `0`, `r = +1` at terminal `6`; `n = 20`, `1000` episodes)

Because `Q*(1, left) = -1.0` has the opposite sign from the positive values elsewhere (`+0.53..+1.0`), positive common-mode sharing should **hurt** rather than help:

| arm | correct | median `Q(1, left)` | median `err(1, left)` | median `max_err` |
|---|---|---|---|---|
| `tabular` | 20/20 | -0.6688 | 0.3312 | 0.3312 |
| `network_orth` | 20/20 | -0.7160 | 0.2840 | 0.2840 |
| `network` | 20/20 | **+0.2161** | **1.2161** | **1.2161** |
| `tabular_plus_dc` | 20/20 | **+0.1411** | **1.1411** | **1.1411** |
| `network_centered` | 0/20 | -0.6625 | 0.3375 | 1.1092 |

Both `network` (`20/20` worse, median diff `+0.9428`, `p = 1.91e-6`) and `tabular_plus_dc` (`20/20` worse, median diff `+0.8741`, `p = 1.91e-6`) invert the sign of `Q(1, left)`. Thus, the network's lower `corridor7` Q-error at `1000` episodes is a **task-aligned positive common-mode sharing effect** (plus a smaller benefit from spatial neighbor overlap), **not** an effect of E→E recurrence or superior general function approximation.

## Limitations

- The flat control never learns `corridor7`, so state information is required. The `corridor7` ablation above shows that the network's lower Q-error (`0.066` vs `0.355` median over `n = 20`) comes from positive common-mode feature overlap (`mean cos = 0.765`), not E→E recurrence, and reverses on `signed_corridor7` where `Q*(1, left) = -1.0` disagrees with the positive mean.
- The `n = 20` ablation uses `5` network realizations × `4` independent RL seeds, so network-realization variance is estimated from `5` graphs, and the paired Wilcoxon `p`-values treat all 20 trajectories as independent pairs (all reported major contrasts are unanimous, `20/20`).
- Tabular seed 3 stays wrong in state 2 ($Q(2, \text{left}) = 0.722$ after 19 visits vs $Q^* = 0.9$): data-limited under fixed $\alpha$, $\epsilon$, and episode count (converges to `< 3e-5` by `10_000` episodes).
- On the default dense backend the `connections()` rule is ignored (spike counts identical across seeds), so this study runs on the `edge_list` backend.

## Tests & reproduce

```bash
pytest -q docs/subprojects/qlearning/test_qlearn_jaxfne.py docs/subprojects/qlearning/test_ablation_corridor7.py
```

1. Tabular baseline within `1e-2` of $Q^*$ (`2000` episodes, seed `0`).
2. `jaxfne` features learn all-right on `chain5` for seeds `0–4`.
3. Flat control takes one action everywhere.
4. Seeds `0/1` give distinct `phi`; top cells lie in the driven cells.
5. `alpha = 0` freezes `w`.
6. Max-normalised features exceed stability bound `2`; unit-norm keeps $\alpha \lVert\phi\rVert^2 \le \alpha$.
7. `episodes_to_policy` definition on constructed histories and zero-weight wiring.
8. `corridor7` flat control is state-blind and never reaches the policy (seeds `0–4`).
9. `corridor7` network features reach and hold the policy on `5/5` seeds; tabular on `>= 4/5`.
10. `test_ablation_corridor7.py`: `signed_corridor7` Bellman residual, unit-norm stability across all 8 arms, non-vacuity of `network_norec`/`tabular_plus_dc`, Löwdin orthogonality, `run_corridor` parity, JSON receipt parity on seed `0`, and directional invariants on Blocks 2–4.
