# Prospective Confirmatory Protocol: ASPB-SCP P1 Biophysical Qualification

- **Status:** `UNSIGNED — AWAITING OWNER AUTHORIZATION`
- **Executed:** `false`
- **Held Biophysical Seeds:** `[8301..8312]` (`n = 12`, strictly disjoint from `P5e` `[7301..7312]`, untouched)
- **Prerequisite Evidence:** `docs/programme/NOTE_ASPB_SCP_THEORY_AND_QUALIFICATION.md` and `results/agsdr/aspb_scp_synthetic_qualification_v1.json` (synthetic seeds `[9001..9012]` only)
- **Lineage Separation:** Strictly distinct from closed `AGSDR-P5e` (`results/agsdr/agsdr_p5e_beat_all_validation_v1.json`, `title_gating.passed = false`). No retuning of `P5e` controllers.

---

## 1. Objective & Scope

Test whether **Active-Set Physiological Barrier + Sparse Curvature Preconditioning (`ASPB-SCP`)** (`jomission/aspb_scp.py`) achieves:
1. Unmasked non-inferiority on clean stationary biophysical parameter recovery (`B1`), overcoming the prior-bias and wall-clock obstructions that caused `0/5` linear-mixing `P5e` candidates to pass `B1`.
2. Superior feasibility restoration and parameter recovery from unphysiological burst/silent initializations (`B_oob`) against conventional constrained optimization baselines under **exact matched wall-clock time**.

---

## 2. Frozen Arms & Wall-Clock Matching

All arms share identical inner `AdamW-WD` hyperparameters (`lr`, `weight_decay`, gradient clipping) and identical wall-clock compute budget (measured per-arm step time; step count scaled by $1 / c_{\mathrm{cost}}$):

| Arm | Description | Expected $c_{\mathrm{cost}}$ |
| --- | --- | --- |
| `M0a-WallMatched-AdamW-WD` | Pure supervised `AdamW-WD` baseline | `1.00` |
| `M0b-Projected-AdamW` | Coordinate box-projected `AdamW-WD` | `1.00` |
| `M0c-AugLag-AdamW` | Conventional Augmented Lagrangian `AdamW-WD` | `~1.05` |
| `A1-ASPB-Only` | Active-set physiological barrier only (`scp_strength=0.0`) | `~1.05` |
| `A2-SCP-Only` | Sparse curvature preconditioning only (`K_R=10`, no barrier) | `<= 1.10` |
| `A3-ASPB-SCP` | Full `ASPB-SCP` (`K_R=10`, `scp_strength=0.5`, zero interior bias) | `<= 1.10` |
| `R0-Static-GSDR` | Historical linear-mixing reference (`alpha=0.7`, `K_R=1`) | `~2.00` |

---

## 3. Frozen Regimes & Falsification Gates (`F1–F4`)

- **Regimes:**
  - `B1` (Clean full-observation stationary biophysical circuit, off-center $\theta^* \in \mathcal{F}$).
  - `B_oob` (Out-of-band burst/silent initialization $h_k(\theta_0) > 0$ outside physiological firing-rate/voltage manifold).
  - `B2` (Corrupted/noisy supervision with physiological manifold constraints).
- **Mandatory Falsification Gates (paired `n=12`, 95% $t$-CI, Holm-adjusted across primary contrasts):**
  - **F1 (Clean Stationary Non-Inferiority):** On `B1`, `A3-ASPB-SCP` must satisfy upper 95% CI of relative `theta_err_l2` degradation $\le +5\%$ vs `M0a-WallMatched-AdamW-WD`, with `interior_barrier_norm == 0.0` once inside $\mathcal{F}$.
  - **F2 (Out-of-Band Recovery Superiority):** On `B_oob`, `A3-ASPB-SCP` must achieve strictly higher feasibility rate and strictly lower `theta_err_l2` (95% CI $< 0$) than `M0a-WallMatched-AdamW-WD`, `M0b-Projected-AdamW`, and `R0-Static-GSDR`.
  - **F3 (Ablation Attribution):** Report `A3-ASPB-SCP` vs `A1-ASPB-Only`, `A2-SCP-Only`, and `M0c-AugLag-AdamW` honestly; if `A1-ASPB-Only` or `M0c-AugLag-AdamW` matches `A3-ASPB-SCP`, record that `SCP` adds no incremental value in that regime.
  - **F4 (Negative/Inconclusive Preservation & Stopping Rule):** Execute once upon exact-SHA owner authorization. No post-outcome retuning, seed expansion, or comparator substitution. Preserve all negative or inconclusive verdicts verbatim.

---

## 4. Owner Authorization Block

- **Owner Authorization:** `[PENDING — DO NOT EXECUTE WITHOUT EXACT-SHA APPROVAL FROM HN]`
