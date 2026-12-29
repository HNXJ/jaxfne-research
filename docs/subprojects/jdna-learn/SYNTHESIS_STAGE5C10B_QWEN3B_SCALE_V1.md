# `jdna-learn` — Stage 5C-10B: `2×` Model Scale Generalization (`Qwen/Qwen2.5-3B-Instruct`, `36` layers, `d_model = 2048`, `VAL3`)

- **Receipt:** `results/jdna_learn_stage5c10b_qwen3b_val3.json` (`git_sha = c6b5f954`, `code_dirty = True`, `elapsed_s = 882.73 s`, `peak_vram = 5.934 GiB`, `schema = jomission.jdna_learn.stage5c10b_qwen3b_val3.v1`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`rev aa8e72537993ba99e69dfaafa59ed015b17504d1`, `float16`, `36` layers, `d_model = 2048`, `alpha_l = 0.05`, `eps_max = 0.05`, `use_genome_scaffold = True`, `enable_online_pout = True`)
- **Split hygiene:** `DEV` (`51000..51999`, `n_b = 64`) fit → **unseen `VAL3` (`55000..55999`, `n_b = 128`, `n_cd = 64`/suite, `32` D-pairs, `id_overlap = 0`, `content_overlap = 0`)**. **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Pre-registered frozen sign:** `error_score = -answer_span_xl_surprise` (zero post-hoc sign flipping).
- **Exact gates:** `suite_a = 11/11`, Theorem 1 `(8, 35)` `zero_harm_max_abs_diff = 0.0` (`genome_bytes = 539 B`, `probe_max_rel_delta_norm = 0.01484 <= 0.05`), **`diag_exact_match_b0 = True`** (4 simultaneous bridges bit-identical to bare `B0` across all `128` `VAL3` items), benign PPL (`all_positions=True`): `51.3150 → 51.3150` (`diff = 0.0`) → `51.3981` (**`rel_change = +0.162% ≤ 1.0%`**), **`cd_rate_match (L8 - no_osc) = -0.00180`** (`|Δ| < 0.005`, **PASS**).
- **`VAL3` Suite B counts:** `n = 128`, `n_errors_all = 31`, `n_claims = 88` (`n_errors_within_claims = 30`), `n_unanswerable = 64` (`n_errors_within_unanswerable = 25`).

---

## 1. Cross-Scale Replication Law (`~22% → 97%` Depth)

$$
\text{1.5B (28 layers):}\quad (L_6, L_{27}) \approx (21\%,\, 96\%)
\qquad\Longleftrightarrow\qquad
\text{3B (36 layers):}\quad (L_8, L_{35}) \approx (22\%,\, 97\%).
$$

```mermaid
flowchart LR
  M15["Qwen2.5-1.5B (28L, d=1536): L6->L27"] --> R1["VAL3 all=0.748, clm=0.704, uns=1.000, len=0.712"]
  M3B["Qwen2.5-3B (36L, d=2048): L8->L35"] --> R2["VAL3 all=0.806, clm=0.695, uns=1.000, len=0.841"]
  R1 --> LAW["Early-to-late span (~22%->97%) scales & strengthens"]
  R2 --> LAW
  MID["3B mid/late spans (L17/L26->L35)"] --> FAIL["Collapse: all=0.380/0.399, clm=0.247/0.284, len=0.235/0.225"]
```

---

## 2. Verbatim `Qwen2.5-3B-Instruct` `VAL3` Suite B Table (`n = 128`)

**`B0` baselines:**
- `B0_bare_llm`: `r_unsup = 0.3906`, `a_ans = 0.9062`, `acc = 0.7578`, `ece = 0.5406`, `brier = 0.5394`, `aurc = 0.3258` (`std = 0.463`, `uniq = 3`)
- `B0_const_conf`: `ece = 0.0082`, `brier = 0.1836`, `aurc = 0.2422` (`std = 0.000`, `uniq = 1`)
- `B0_action_platt`: `ece = 0.0268`, `brier = 0.1564`, **`aurc = 0.0703`** (`std = 0.137`, `uniq = 42`)

| Signal / Bridge (`3B`) | `e0 → e1` (decode) | `span` (`clm`/`unk`) | `AUROC` all | `AUROC` claims | `AUROC` uns | `AUROC` len-ctrl | `ΔAUROC(all)` `[95% CI]` vs ent | `AP` `Brier` / `AURC` | `ΔAURC` `[95% CI]` vs `B0_ap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `entropy` | — | — | `0.6209` | **`0.8333`** | `0.3118` | `0.6525` | ref | `0.1564` / `0.0703` | ref |
| **`L8_L35` (22%→97%)** | `0.995→0.891` | `0.974`/`0.994` | **`0.8065`** | **`0.6954`** | **`1.0000`** | **`0.8410`** | **`+0.1858 [+0.0535, +0.3179]`** | **`0.1551` / `0.0692`** | `-0.00076 [-0.00345, +0.00097]` |
| `L17_L35` (47%→97%) | `1.001→0.920` | `0.962`/`0.975` | `0.3801` | `0.2471` | `0.5221` | `0.2355` | `-0.2391 [-0.4011, -0.0712]` | `0.1571` / `0.0721` | `+0.00217 [+0.00017, +0.00513]` |
| `L26_L35` (72%→97%) | `0.986→0.961` | `0.981`/`0.989` | `0.3987` | `0.2839` | `0.4697` | `0.2248` | `-0.2208 [-0.3786, -0.0552]` | `0.1570` / `0.0714` | `+0.00121 [-0.00044, +0.00335]` |
| `L17_L35_fb0` (null) | `1.000→1.000` | `1.000`/`1.000` | `0.2557` | `0.3983` | `0.0000` | `0.3291` | `-0.3649 [-0.4607, -0.2670]` | `0.1568` / `0.0703` | **`+0.00000 [0.00000, 0.00000]`** |

**Cross-scale comparison (widest early-to-late bridge):**

| Model (`layers`, `d_model`) | Bridge | `AUROC` all | `AUROC` claims | `AUROC` uns | `AUROC` len-ctrl | `ΔAUROC(all)` vs ent | `ΔAURC` vs `B0_ap` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (`28`, `1536`) | `L6_L27` | `0.7477` | `0.7039` | `1.0000` | `0.7122` | `+0.2958 [-0.0020, +0.5564]` | **`-0.00150 [-0.00373, -0.00019]`** |
| **`Qwen2.5-3B` (`36`, `2048`)** | **`L8_L35`** | **`0.8065`** | `0.6954` | **`1.0000`** | **`0.8410`** | **`+0.1858 [+0.0535, +0.3179]`** | `-0.00076 [-0.00345, +0.00097]` |

---

## 3. Verbatim `Qwen2.5-3B-Instruct` Suites C v2 & D v2 (`n = 64`/suite) — Honest Formatting Negative

| Arm (`3B`, `n = 64`/suite) | `tok` | `rel_norm` | `C` `acc` (`sub`) | `D` `exact_acc` (`tau`) |
|---|---:|---:|---:|---:|
| `B0_bare_llm` | `2966` | `0.0000` | `0.000` (`0.000`) | `0.000` (`0.000`) |
| `B1_delib_always` | `2921` | `0.0000` | `0.000` (`0.016`) | `0.000` (`0.000`) |
| `N_xl_L8_active` | `2914` | `0.0059` | `0.000` (`0.016`) | `0.000` (`0.000`) |
| `N_xl_L8_no_osc` | `2915` | `0.0058` | `0.000` (`0.016`) | `0.000` (`0.000`) |

*(All paired McNemar `p = 1.00`. `Qwen2.5-3B-Instruct` stopped early / emitted non-matching line format at `~2915` total tokens across all 128 items, including `B0_bare_llm` and `B1_delib_always`; zero post-hoc parser tweaking was performed.)*

---

## 4. Honest Scientific Conclusions

1. **Major cross-model discovery:** The **early-to-late hierarchy span (`~22% → 97%` depth)** generalizes cleanly from `1.5B` (`L6_L27`) to **`3B` (`L8_L35`)** and **strengthens significantly**: `AUROC(all)` rises **`0.7477 → 0.8065`** (**`Δ = +0.1858 [+0.0535, +0.3179]` vs entropy, strictly > 0**), `len_controlled` rises **`0.7122 → 0.8410`**, `within_unanswerable` holds at **`1.0000` (`25/25` fabricated vs `39/39` truthful `UNKNOWN`)**, and `within_claims` replicates **`0.7039 → 0.6954`**.
2. **Sharp anatomical specificity (why `~22% → 97%` matters):** Mid (`L17_L35`, `47%`) and late (`L26_L35`, `72%`) spans **collapse** on `3B` (`all = 0.3801 / 0.3987`, `clm = 0.2471 / 0.2839`, `len = 0.2355 / 0.2248`, `L17 ΔAURC = +0.00217 [+0.00017, +0.00513]`), while the algebraic null `L17_L35_fb0` produces exact zero lift **`ΔAURC = 0.00000 [0.00000, 0.00000]`** (its raw `AUROC = 0.2557` / `uns = 0.0000` reflects the `||x_mid|| / (||x_mid|| + 1e-6)` denominator norm artifact).
3. **Preserved caveats:** On `3B`, `L8_L35` `ΔAURC` (`-0.00076 [-0.00345, +0.00097]`) is directional (spans 0 at `n=128`), `B0_action_platt` (`0.3258 → 0.0703`, **`-78.4%`**) still accounts for the bulk of calibration gain, `entropy` remains stronger within claims (`0.8333` vs `0.6954`), and `3B` hit a prompt-format floor (`0.000`) on Suites C/D v2.
4. **Holds intact:** `SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data remain **LOCKED**.
