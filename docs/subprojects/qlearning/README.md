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

## Limitations

- The flat control never learns `corridor7`, so state information is required. Why the network code has lower Q error (`0.082–0.113` vs tabular `0.229–0.395`) is untested (no ablation).
- Tabular seed 3 stays wrong in state 2 ($Q(2, \text{left}) = 0.722$ after 19 visits vs $Q^* = 0.9$): data-limited under fixed $\alpha$, $\epsilon$, and episode count.
- On the default dense backend the `connections()` rule is ignored (spike counts identical across seeds), so this study runs on the `edge_list` backend.

## Tests & reproduce

```bash
pytest -q docs/subprojects/qlearning/test_qlearn_jaxfne.py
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
