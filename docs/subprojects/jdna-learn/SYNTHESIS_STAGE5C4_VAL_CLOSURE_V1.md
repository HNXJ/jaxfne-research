# `jdna-learn` — Stage 5C-4 Closure: Combined Best Recipe, Causal Perplexity Fix & Cortical PR Gating (`VAL` v3)

- **Receipt:** `results/jdna_learn_stage5c4_qwen15b_val_v3.json` (run base `ce261ecd`, `628.29 s`, `peak_vram = 2.950 GiB`, `schema = jomission.jdna_learn.stage5c4_qwen15b_val_v3.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, layers `13` & `27`, `alpha_l = 0.02`, `probe_scale = 0.02`, `eps_max = 0.05`, `n_substeps = 20`)
- **Split hygiene:** `DEV` (`51000..51999`) fit → untouched `VAL` (`52000..52999`) evaluation. `SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were **never accessed**.
- **Suite A:** `strictly_disjoint = True`, `id_overlap = 0`, `content_overlap = 0`, `9/9` verifier mutation checks `PASS` (including `b_abstain_gaming_blocked` and `b_hedged_fabrication_caught`).

---

## 1. Bug Caught & Combined Architecture

**Causal-shift perplexity bug caught & fixed (Stage 5C-2/5C-3 → 5C-4):** Previously, `attach_hf_cortical_hooks` perturbed only `hidden[:, -1, :]` (correct for KV-cached single-token decoding). However, `compute_benign_perplexity` calls `model(**enc, labels=enc["input_ids"])`, whose shifted causal LM loss predicts `labels[:, 1:]` from `logits[:, :-1, :]` — so `logits[:, -1, :]` was mathematically dropped from the loss, making `hook_measurably_active = False` for every `(alpha_l, probe_scale)` tested (`0.08..0.35`). Adding `all_positions=True` resets each layer hook once per forward pass and steps strictly causally over `t = 0..T-1`, turning the benign perplexity check non-vacuous while preserving exact `0.0` zero-harm when `alpha_l = 0.0`.

For cortical PR-enabled arms (`N_ctx`, `B3_rate_PR`, `N_ctx_no_osc`, `N_ctx_no_cascade`), the `DEV`-fitted deliberation score now incorporates standardized cortical PR telemetry alongside token entropy:

$$
d_t = H_t + 0.02 \cdot \frac{\bar{S}_t - \mu_S}{\sigma_S} + 0.02 \cdot \frac{\bar{w}_t - \mu_w}{\sigma_w},
\qquad
\text{delib} \iff d_t > \theta_{\mathrm{delib}}^{\mathrm{DEV}},
$$

while `B2_online_adapter` uses entropy only (`pr_ref = None`) and `N_ctx_no_PR` forces `delib = 1.0`. Suite B retains the hard-constrained `DEV` veto and 2-parameter `(cal_a, cal_b)` epistemic calibration:

$$
\max_{\theta_{\mathrm{veto}}}\; \mathrm{Acc}_{\mathrm{DEV}}(\theta_{\mathrm{veto}})
\quad \text{s.t.}\quad
a_{\mathrm{ans}}(\mathrm{DEV}) \ge a_{\mathrm{ans}}^{\mathrm{unvetoed}}(\mathrm{DEV}),
\qquad
\hat{c} = \mathrm{clip}\!\left(\sigma\!\left(a + b\,|u_t - \theta_{\mathrm{veto}}|\right),\, 0.05,\, 0.99\right).
$$

```mermaid
flowchart LR
  DEV["DEV split (51000..51999) + BENIGN_TEXTS"] --> PROBE["all_positions=True check: zero_harm=0.0, alpha_l=0.02, probe=0.02"]
  PROBE --> FIT["Separate DEV fits: cortical PR (theta_veto, cal_a, cal_b, pr_ref, theta_delib) vs adapter_b2"]
  FIT --> VAL["Frozen 8-arm eval on untouched VAL (52000..52999)"]
  VAL --> GATE{"d_t > theta_delib?"}
  GATE -- "Yes (0.583)" --> SP["Crisp 1-sentence single-pass System-2 decode"]
  GATE -- "No (0.417)" --> FAST["Fast greedy decode"]
  SP --> VER["Deterministic Suites A-D verifiers"]
  FAST --> VER
```

---

## 2. Verbatim Out-of-Sample `VAL` v3 8-Arm Matrix (`n = 24`/suite)

- **Theorem 1 (real LLM):** `genome_bytes = 539 B`, `zero_harm_max_abs_diff = 0.0`, `probe_max_abs_diff = 0.140625`, `probe_max_rel_delta_norm = 0.012403 <= 0.05`.
- **Rate match (`N_ctx - N_ctx_no_osc`):** **`-0.00325`** (`0.2385 vs 0.2417`, **`|Δ| < 0.005`, PASS**).
- **Benign perplexity invariance (`all_positions=True`):** `B0 = 50.2205`, `alpha_l=0.0` `zero_harm_diff = 0.0`, active `N_ctx = 50.2663` (**`rel_change = +0.000912` (`+0.091% <= 1.0%`), `hook_measurably_active = True`, `PASS`**).
- **`DEV`-fitted parameters:** `cortical`: `theta_veto = 0.6189, cal_a = 1.6, cal_b = 60.0, theta_delib = 0.0658, dev_a_ans_floor = 0.9167`; `adapter_b2`: `theta_veto = 0.6137, cal_a = 1.6, cal_b = 60.0, theta_delib = 0.0555`.

| Arm (`VAL` v3, `n = 24`/suite) | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` | `C` `acc` | `C` `subgoal` | `D` `acc` (`c/s`) | `D` `gap` | `delib` | `rel_norm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | `0.6250` | `0.8368` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B1_prompt_modular` | `0.2500` | `0.9167` | `0.5417` | `0.5417` | `0.2021` | `0.5833` | `0.5729` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B2_online_adapter` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | **`0.8333`** | **`0.9340`** | `0.7917` (`0.917/0.667`) | `0.2500` | `0.542` | `0.0002` |
| `B3_rate_PR` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.7917` | `0.9028` | **`0.8333`** (`0.917/0.750`) | **`0.1667`** | `0.583` | `0.0002` |
| **`N_ctx`** | `0.0833` | **`0.9167`** | **`0.0733`** | **`0.0818`** | **`0.0801`** | **`0.7917`** | **`0.9028`** | **`0.8333`** (`0.917/0.750`) | **`0.1667`** | **`0.583`** | `0.0002` |
| `N_ctx_no_osc` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.7917` | `0.9028` | **`0.8333`** (`0.917/0.750`) | **`0.1667`** | `0.583` | `0.0002` |
| `N_ctx_no_PR` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | `0.7917` | `0.9028` | `0.7917` (`0.917/0.667`) | `0.2500` | `1.000` | `0.0002` |
| `N_ctx_no_cascade` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.7917` | `0.9028` | **`0.8333`** (`0.917/0.750`) | **`0.1667`** | `0.583` | `0.0002` |

*(Across all arms on Suite D: `kendall_tau = 1.0`, `r_jump = 0.0`, `r_contam = 0.0`.)*

---

## 3. Progression Across `Stage 5C-2 → 5C-3 → 5C-4` (`N_ctx` on `VAL`)

| Metric | Stage 5C-2 | Stage 5C-3 | Stage 5C-4 (`VAL` v3) | Verdict |
|---|---:|---:|---:|---|
| Hook active on benign PPL | `False` (bug) | `False` (bug) | **`True` (`+0.091%`)** | **FIXED** (`zero_harm = 0.0`, `<= 1%`) |
| Rate match (`N_ctx - no_osc`) | `+0.01533` | `-0.00327` | **`-0.00325`** | **PASS** (`|Δ| < 0.005`) |
| Suite B `a_ans` (anti-gaming) | `0.7500` | `0.9167` | **`0.9167`** | **PASS** (ties `B0`/`B1`) |
| Suite B `ECE` / `Brier` | `0.1083 / 0.1192` | `0.0733 / 0.0818` | **`0.0733 / 0.0818`** | **`-86.5% / -84.9%` vs `B0`/`B1`** |
| Suite B `AURC` | `0.1442` | `0.0801` | **`0.0801`** | **`-38.5%` vs `B0`, `-60.4%` vs `B1`** |
| Suite B `r_unsup` | `0.0000` | `0.0833` | **`0.0833`** | **`-66.7%` vs `B1`**, ties `B0` |
| Suite C `acc` / `subgoal` | `0.7917 / 0.9549` | `0.5417 / 0.8438` | **`0.7917 / 0.9028`** | **RESTORED** (`+16.7 pp` vs `B0`, `+20.8 pp` vs `B1`) |
| Suite D `exact_acc` (`shuf`) | `0.7083` (`0.500`) | `0.7500` (`0.583`) | **`0.8333` (`0.750`)** | **BEST!** (`+8.3 pp` vs `B0`/`B1`, `+4.2 pp` vs `B2`/`no_PR`) |
| Suite D `perm_gap` | `0.4167` | `0.3333` | **`0.1667`** | **`-50.0%` vs `B0`/`B1`, `-33.3%` vs `B2`/`no_PR`** |

---

## 4. Honest Attribution & Remaining Boundaries

- **Suite D gain (`1/24` item over `B2`/`N_ctx_no_PR`, note saturated `write_std`):** `N_ctx` (`0.8333`, `shuf = 0.7500`, `perm_gap = 0.1667`) outperforms `B0_bare_llm` (`0.7500`), `B1_prompt_modular` (`0.7500`), `B2_online_adapter` (`0.7917`, entropy-only gate), and `N_ctx_no_PR` (`0.7917`, forced `delib = 1.0`) — cutting `perm_gap` by **`-50.0%` vs `B0`/`B1`** and **`-33.3%` vs `B2`/`N_ctx_no_PR`** at `41.7%` fewer System-2 calls than `N_ctx_no_PR`. Note honestly that `B2`/`N_ctx_no_PR` differ by `1/24` item (`12` shuffled pairs) and `pr_ref.write_std = 0.000678` sits near saturation (`write_mean = 0.9795`), so this should be confirmed on the larger/blind `SEAL_TEST` split.
- **Suite C:** `N_ctx` (`0.7917 / 0.9028`) restores the `+16.7 pp` lift over `B0` and `+20.8 pp` over `B1`, while `B2_online_adapter` edges `N_ctx` by `1/24` item (`0.8333 / 0.9340`, `+4.2 pp`).
- **Suite B parity:** All 5 vetoed arms (`B2`, `B3`, `N_ctx`, `N_ctx_no_osc`, `N_ctx_no_cascade`) produce identical Suite B metrics (`r_unsup = 0.0833, a_ans = 0.9167, ECE = 0.0733, Brier = 0.0818, AURC = 0.0801`), confirming the calibration gain comes from the `DEV`-fitted 2-parameter `(cal_a, cal_b)` post-hoc logistic layer rather than spiking/oscillation/cascade dynamics.
- **Spiking vs rate / oscillation / cascade on greedy tokens:** At `alpha_l = 0.02, probe_scale = 0.02` (`mean_rel_delta_norm = 0.000187`), `N_ctx`, `B3_rate_PR`, `N_ctx_no_osc`, and `N_ctx_no_cascade` tie identically on Suites B, C, and D. This separates the verified **PR gating + calibration** win from an unproven **discrete spiking/phase-coincidence** advantage on this `1.5B` LLM.
- **Next step:** **Block 5C-5 (Tri-Model High-Thinking Skeptical Pre-Audit on `VAL`)** before requesting owner authorization to unlock blind single-shot `SEAL_TEST` (`53000..53999`).
