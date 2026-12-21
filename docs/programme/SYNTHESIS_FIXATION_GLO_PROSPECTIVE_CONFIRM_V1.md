# Mechanistic Synthesis: Fixation-GLO Single-Shot Prospective Confirmation (`CONF_SEEDS_8`)

- **Frozen Pre-Execution Spec:** `docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md` (sealed untouched at `dev@0f3bf070`)
- **Development Baseline:** `HNXJ/jaxfne-research@dev@01c4a7e9` (`B8_A_GainMatched_DualSign`)
- **Immutable Confirmation Receipt:** `results/fixation_boat/fixation_glo_prospective_confirm_v1.json`
- **Confirmation Seeds (NOW PERMANENTLY RETIRED):** `CONF_SEEDS_8 = [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]` (disjoint from `DEV_SEEDS_8 = [2018..2025]` and permanently retired `seed 2026`; re-execution mechanically blocked)
- **Primary Inferential Unit:** Independent network realization (`seed`, `n = 8`; exact two-sided sign-flip `p_sf`, min `0.0078125`; `t`-based 95% CIs; Cohen's `d_z`). No trial pooling across seeds.
- **Boundaries Preserved:** `zero_omissions_verified = True`, `Fixation-OGLO` locked, `use_is_stim_flag = False`, zero trial resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control, no `origin/main` push or publication.

---

## 1. Core Scientific Conclusion

Single-shot blind evaluation of frozen `B8_A_GainMatched_DualSign` on `CONF_SEEDS_8` confirmed a **mechanistic double dissociation** between **local synaptic adaptation** and **global contextual computation** within one autonomous, physiologically admissible cortical hierarchy (`V1 → V4 → PFC`):

- **Local synaptic adaptation (short-term depression, STD)** is the primary generator of **local oddball (LO) responses** across the sensory hierarchy (`V1`, `V4`) and propagates into `PFC` LO, while **opposing** `PFC` global oddball (GO) generation by attenuating repeated `P1 → P4` cascade buildup.
- **Global contextual computation** (smooth 2-stage continuous-time trace cascade `C3`, online sequence-expectation plasticity `W_pred`, and gain-normalized dual-sign prediction error `err_pfc_gain = 0.70`) is the primary generator of **genuine `P4` `PFC` global oddball responses**, remaining anatomically sparse and absent at the population level in `V1`.

Every single one of the **7 physiological admissibility checks passed** on blind confirmation (`M_Confirm_Selected` mean `P4` rates: `V1 E = 6.22, PV = 1.19, SST = 0.31 Hz`; `V4 E = 6.04, PV = 3.28, SST = 1.41 Hz`; `PFC E = 12.10, PV = 8.15, SST = 3.63 Hz`; `FSI V1/V4/PFC = 0.811 / 0.814 / 0.686`; `PFC_tgt ΔP4 = +22.74 Hz < 30 Hz`; `|V1 GO|/|PFC GO| = 0.035 < 0.15`; `V1 GO prev = 1.04% ≤ 2.0%`; `PFC allE ΔP4 = +1.99 Hz > ΔP3 = +0.35 Hz > 0`).

---

## 2. Local Synaptic Adaptation vs Global Contextual Computation (`2×2 STD × Context` Factorial)

Active-channel stimulus-on means measured from `M_Confirm_Selected` across **all 4 slots `P1..P4`** (`t_skip = 30` steps / `60 ms`): **`x_std = 0.7517, x_ms = 0.4361`** (matching dev `0.7516 / 0.4352` to 3 decimals). All 4 cells remained strictly physiological (`V1 = 5.83–6.22 Hz`, `V4 = 5.26–6.04 Hz`, `PFC = 11.39–12.43 Hz`).

| Observable | `STD+ / Ctx+` | `STD+ / Ctx−` | `STD− / Ctx+` | `STD− / Ctx−` | `STD` main (95% CI, `d_z`, `p_sf`) | `Ctx` main (95% CI, `d_z`, `p_sf`) | `STD × Ctx` interaction (95% CI, `d_z`, `p_sf`) |
|---|---|---|---|---|---|---|---|
| **`V1 LO` (Hz)** | `+1.81` | `+1.81` | `+0.25` | `+0.25` | **`+1.562`** `[1.427, 1.696]`, `+9.74`, **`0.0078`** | `−0.000` `[−0.000, 0.000]`, `−0.21`, `0.6250` | `−0.000` `[−0.001, 0.000]`, `−0.32`, `0.4375` |
| **`V4 LO` (Hz)** | `+3.98` | `+3.97` | `+1.21` | `+1.20` | **`+2.773`** `[1.790, 3.755]`, `+2.36`, **`0.0078`** | `+0.007` `[−0.025, 0.039]`, `+0.18`, `0.6016` | `−0.012` `[−0.060, 0.037]`, `−0.20`, `0.5859` |
| **`PFC LO` (Hz)** | `+6.98` | `+6.88` | `+2.69` | `+2.18` | **`+4.495`** `[2.552, 6.437]`, `+1.94`, **`0.0078`** | `+0.304` `[−0.760, 1.369]`, `+0.24`, `0.5469` | `−0.412` `[−2.024, 1.201]`, `−0.21`, `0.5938` |
| **`PFC GO` (Hz)** | **`+1.64`** | `+0.52` | **`+3.52`** | `+0.34` | `−0.850` `[−1.855, 0.155]`, `−0.71`, `0.1016` | **`+2.152`** `[0.970, 3.334]`, `+1.52`, **`0.0078`** | **`−2.053`** `[−2.878, −1.229]`, `−2.08`, **`0.0078`** |
| **`PFC GO exc%`** | **`+5.61%`** | `−1.09%` | **`+14.39%`** | `+3.42%` | **`−6.65%`** `[−12.79, −0.51]`, `−0.91`, **`0.0312`** | **`+8.84%`** `[4.62, 13.06]`, `+1.75`, **`0.0078`** | **`−4.27%`** `[−7.89, −0.65]`, `−0.99`, **`0.0312`** |

### Mechanistic Specialization & Interaction
1. **Sensory LO specialization:** In `V1` and `V4`, `STD` drives virtually the entire LO response (`+1.562` and `+2.773 Hz`, `p_sf = 0.0078`), while contextual plasticity has no detectable effect (`−0.000` and `+0.007 Hz`, `p_sf ≥ 0.60`; note nonsignificance does not establish exact zero).
2. **Higher-order GO specialization:** In `PFC`, contextual cascade + online plasticity drives both GO magnitude (`+2.152 Hz`, `p_sf = 0.0078`) and GO prevalence above calibrated split-half null (`+8.84%`, `p_sf = 0.0078`). Item 3 verifies genuine `P4` generation: `PFC allE ΔP4 = +1.991 Hz (p = 0.0078)` vs `ΔP3 = +0.349 Hz (p = 0.1016 ns)`, driven by targeted extragranular neurons (`sp_pfc_tgt ΔP4 = +22.74 Hz, p = 0.0078` vs `sp_pfc_unt ΔP4 = +0.43 Hz, p = 0.0391`).
3. **Antagonistic `STD × Context` interaction:** Removing dynamic STD (`STD−`) while keeping mean conductance matched **more than doubled** `PFC GO` (`+1.64 → +3.52 Hz`) and nearly tripled `PFC GO` excess prevalence (`+5.61% → +14.39%`), producing a strong negative `STD × Context` interaction (`−2.053 Hz, p_sf = 0.0078; −4.27%, p_sf = 0.0312`). Biologically, sensory STD preserves local novelty signaling in `V1`/`V4` at the cost of dampening the repeated `P1 → P4` stimulus drive that charges the slow contextual cascade.
4. **Role of top-down feedback (direct paired contrasts, `Intact − Ablate`):**
   - `PFC → V4` ablation yields small modulatory shifts: `PFC LO = +0.124 Hz [0.032, 0.216], p_sf = 0.0312`; `V4 LO = +0.036 Hz [0.002, 0.070], p_sf = 0.0547`; `PFC GO = +0.061 Hz [−0.023, 0.145], p_sf = 0.1328`; `GC_GO_early = +0.014 [0.002, 0.026], p_sf = 0.0234`; `V1 LO/GO = 0.000 Hz`.
   - `V4 → V1` ablation yields negligible shifts across all 10 metrics (`PFC GO = −0.014 Hz [−0.041, 0.013], p_sf = 0.2969`; all Hz `|Δ| ≤ 0.014 Hz`; `PFC_GO_exc_pct = −0.434%`, all `p_sf ≥ 0.094`).
   - Thus, in `B8_A`, top-down feedback is **modulatory rather than the primary generator** of `PFC GO` magnitude (without claiming zero feedback role).

---

## 3. Verbatim Correspondence with Original Empirical Propositions (`PMC11741236`)

| ID | `CONF_SEEDS_8` | `DEV_SEEDS_8` | Key Verbatim `CONF_SEEDS_8` Metrics (`n = 8` seeds; `n = 6` for `P7` GO slope) |
|---|---|---|---|
| `P1` | **`REPRODUCED`** | `REPRODUCED` | `3/3` areas sig. pos. LO (`V1 +1.81, V4 +3.98, PFC +6.98 Hz`, all `p_sf = 0.0078`); median unit prev `69.1%` |
| `P2` | **`REPRODUCED`** | `REPRODUCED` | Ascending LO onset: `V1 0.0 < V4 17.5 < PFC 40.0 ms`; slope `+20.0 ms/step` (`p_sf = 0.0078`) |
| **`P3`** | **`FAILED`** | `FAILED` | `V1 S − M = −0.147 Hz [−1.169, 0.875], d_z = −0.12, p_sf = 0.7422`; `V1 S − D = +2.629 Hz [1.625, 3.633], p_sf = 0.0078` |
| `P4` | **`REPRODUCED`** | `REPRODUCED` | Inverse `p_LO` scaling sig. only in `PFC` (`V1=False, V4=False, PFC=True`) |
| `P5` | **`REPRODUCED`** | `REPRODUCED` | `PFC GO = +1.642 Hz [0.249, 3.035], p_sf = 0.0078, cluster p_min = 0.0060, onset = 140 ms`; `V1 GO = +0.057 Hz [0.018, 0.096], cluster sig = False (p_min = 1.00)`; `\|V1\|/\|PFC\| = 0.035` |
| **`P6`** | **`PARTIAL`** | `REPRODUCED` | Median GO prev across `[V1, V4, PFC]` = `1.56%` (`0.023 × LO_prev`, just below frozen `2.0%` floor). **Calibrated null GO prev:** `V1` `1.04% (+0.35/−0.69)` vs `1.09%` null (`exc = −0.05%, p = 0.9531`); `V4` `1.56% (+1.04/−0.52)` vs `1.46%` null (`exc = +0.10%, p = 0.9297`); **`PFC` `8.85% (+8.33/−0.52)` vs `3.25%` null (`exc = +5.61% [0.81, 10.40], d_z = +0.98, p_sf = 0.0391`; `exc_pos = +6.72%, p_sf = 0.0156`)** |
| `P7` | **`REPRODUCED`** | `REPRODUCED` | `LO − GO` slope interaction `= +154.6 ms/step [52.3, 256.9], d_z = +1.59, p_sf = 0.0312 (n = 6)`; `GO_slope = −134.6 [−236.9, −32.3], p_sf = 0.0625`; `PFC XG − M GO = +1.772 Hz [0.278, 3.266], p_sf = 0.0078` |
| `P8` | **`PARTIAL`** | `PARTIAL` | `LO ΔGC_early = +0.040 [−0.021, 0.101], p = 0.1719`, `late = −0.274, p = 0.0078`; `GO ΔGC_early = −0.286, p = 0.0078`, `late = −0.534, p = 0.0078`; **`LO − GO ΔGC_early = +0.326 [0.232, 0.420], p = 0.0078`**, `late = +0.260 [0.087, 0.433], p = 0.0312` |
| `P9` | **`PARTIAL`** | `PARTIAL` | `PV` & `SST` LO sig. pos. in all 3 areas. `PFC PV GO = +0.536 Hz [−0.005, 1.076], p_sf = 0.0156, cluster sig = False (p_min = 1.00), PV/E = 0.326`; `PFC SST GO = +0.204 Hz [−0.112, 0.520], p_sf = 0.1406, cluster sig = False (p_min = 0.210), SST/E = 0.124` |
| `P10` | **`INCONCLUSIVE`** | `INCONCLUSIVE` | Descriptive `first-5 − remaining GO`: `V1 +0.004, V4 −0.050, PFC −0.025 Hz` |

*(5 `REPRODUCED`, 3 `PARTIAL`, 1 `FAILED` [`P3`], 1 `INCONCLUSIVE` [`P10`]; 100% verbatim, no post-hoc adjustment.)*

---

## 4. Remaining Biological & Physiological Limitations

1. **`V1` superficial LO enrichment (`P3 = FAILED`):** Base `V1` produces `S − M = −0.147 Hz` (`95% CI [−1.169, 0.875]`), because `V1 M` (`14.30 Hz`) receives direct LGN drive whereas `V1 S` (`4.32 Hz`) receives depressed `M → S` input. Prior developmental variants (`B5_D`, `B8_B`) flipped `S − M` positive only at the cost of `V1` GO leakage and excessive `PFC_tgt` bursting.
2. **Sparsity threshold sensitivity (`P6 = PARTIAL`):** `PFC` GO prevalence (`8.85%`) sits squarely inside the empirical range (`7–8%` in `PMC11741236`) and significantly exceeds its calibrated null (`+5.61%, p = 0.0391`). The `PARTIAL` grade reflects taking the 3-area median (`1.56%`) across two intentionally silent/near-null lower areas (`V1 = 1.04%, V4 = 1.56%`).
3. **Subthreshold interneuron GO (`P9 = PARTIAL`):** Although neither `PFC PV` nor `SST` GO reached population cluster significance, `PFC PV` showed a modest positive scalar trend (`+0.536 Hz, p_sf = 0.0156, PV/E = 0.326`). Nonsignificance in `cluster_perm` does **not** establish absence of inhibitory GO recruitment.
4. **Weak top-down feedback dependence & `P8` late GC:** `LO` early `ΔGC` was nonsignificant (`+0.040, p = 0.1719`) and `LO` late `ΔGC` turned negative (`−0.274`). Top-down feedback played only a small modulatory role (`≤ 0.124 Hz`) in this isolated 3-area hierarchy.
5. **Single-seed-set consumption:** `CONF_SEEDS_8 = [2027..2034]` are now **permanently retired** (alongside `seed 2026`). Any future architectural revision (e.g., addressing `P3` or stronger interareal feedback loops) requires a fresh, newly pre-registered seed set and owner authorization.
6. **Note on `V1 GO` scalar contrast:** `V1 GO` showed a tiny positive scalar mean (`+0.057 Hz [0.018, 0.096], p_sf = 0.0234`) despite `cluster_perm sig = False (p_min = 1.00)`, `|V1|/|PFC| = 0.035`, and `obs = 1.04%` vs `1.09%` calibrated null. Report both facts transparently rather than claiming `V1 GO = 0`.
