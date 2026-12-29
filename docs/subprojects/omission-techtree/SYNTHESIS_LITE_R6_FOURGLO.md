# Tier 1 Lite Rung 6 — `fixation fourglo` Synthesis (`v1–v3` Preserved, `PARTIAL_NEGATIVE`)

**Author:** HN  
**Engine authority:** `jaxfne==0.5.19`  
**Disposition:** **`PARTIAL_NEGATIVE` (`passed = false`, zero waivers, zero gate relaxations)**  
**Total evaluated qualification data:** `3` independent, pre-registered 20-seed lineages (`v1`: `[14321..14340]`, `v2`: `[14341..14360]`, `v3`: `[14361..14380]`; **`60` fresh disjoint seeds**, `990` trials total = `900` `dt = 0.1 ms` + `90` `dt = 0.05 ms`).  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle stimulus/identity/slot/condition flags · continuous non-reset `state` carry · `g_om_pA = 0.0` · `g_fb = 0.0`.  
**Pre-execution spec:** [`SPEC_LITE_R6_FOURGLO.md`](SPEC_LITE_R6_FOURGLO.md) (critic `af439ef2-a33c-4b23-b16f-d416baedb210`: `v1` `ACCEPT 95/100`, `v2` `ACCEPT 96/100`, `v3` `ACCEPT 97/100`).  
**Next rung:** `R7` (`fixation dms`) remains **`LOCKED`** under the strict sequential, zero-waiver technology-tree rule.

## 1. Lineage & Gate Summary (Exact Receipt Values)

| Lineage | Seeds (`n=20`) | Receipt / SHA-256 | `g_ctx` / `eta_T` / `e_neg` / `x_static` | `dt=0.1` done / aborts | `R6-G1` | `R6-G2` | `R6-G3` | `R6-G4` | `R6-G5` | `R6-G6` | `passed` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`v1`** | `[14321..14340]` | [`v1.json`](../../../works/fixation-oglo/data/techtree_lite_r6_fourglo_v1.json) (`ab7d99d7...`, `16003` B) | `480 / 2.5 / quad / 1.00` | `288/300` (`14` ab; `0/260` non-NoSTD) | `False` | `False` | **`True`** | `False` | **`True`** | **`True`** | **`false`** |
| **`v2`** | `[14341..14360]` | [`v2.json`](../../../works/fixation-oglo/data/techtree_lite_r6_fourglo_v2.json) (`8ca688fb...`, `14732` B) | `480 / 3.0 / lin / 0.80` | `285/300` (`19` ab) | `False` | `False` | **`True`** | `False` | **`True`** | **`True`** | **`false`** |
| **`v3`** | `[14361..14380]` | [`v3.json`](../../../works/fixation-oglo/data/techtree_lite_r6_fourglo_v3.json) (`acec7aa0...`, `17470` B) | `360 / 2.5 / lin / 0.65` | **`300/300` (`0` ab)** | **`True`** | `False` | **`True`** | `False` | **`True`** | **`True`** | **`false`** |

Full SHA-256 checksums:
- `v1`: `ab7d99d7bfca675cfdcaa55cd37257e4fcee10a5f936718b587dee47f77e74c2` (`16003` bytes)
- `v2`: `8ca688fb3e1cf7451334e192058ff6c3daa5dffc2f52af96667aa0a5a0e1799a` (`14732` bytes)
- `v3`: `acec7aa080288aa7fd333e02c7b22a8c6977a8114cb5908ad95dd8c00cbf23be` (`17470` bytes)

## 2. Quantitative Findings (`v1` & `v3`; `v2` partial due to `15` incomplete trials)

All tests are exact paired two-sided sign-flip tests (`_exact_sign_flip_p`, `n = 20`, `2^20 = 1,048,576` permutations).

| Contrast / Metric | `v1` (`[14321..14340]`, `g_ctx=480`) | `v3` (`[14361..14380]`, `g_ctx=360`) |
|---|---|---|
| **Closure (`dt=0.1 ms`)** | `288/300` (`14` ab; `repeat_diff=0.0`) | **`300/300` (`0` ab; `max_r50=0.9097`, `max_rate=14.59 Hz`, `repeat_diff=0.0`)** |
| **Closure (`dt=0.05 ms`, `n=6`)** | **`30/30` (`0` ab, `dt005_t_sel=+0.0716`, `NS_yh=0.0000`)** | **`30/30` (`0` ab, `dt005_t_sel=+0.0878`, `NS_yh=0.00146`)** |
| **`T[A,B] - mean_off` (`AAAB_std`, `t=830`)** | **`+0.1055` (`18/20`, `p=0.000223`)** | **`+0.1483` (`18/20`, `p=5.34e-5`)** |
| **`T[A,B] - NoStim T[A,B]`** | **`+0.2098` (`20/20`, `p=1.91e-6`)** | **`+0.2641` (`20/20`, `p=1.91e-6`)** |
| **`NoStim` `yh_max_ev` / `e_sum_ev`** | **`0.00956` / `0.000293`** | **`0.00575` / `0.000614`** |
| **`ExpCh LO` `V1_ch(AAAB - AAAA)`** | **`+1.979 Hz` (`14/20`, `p=0.0222`)** | **`+2.083 Hz` (`13/20`, `p=0.00772`)** |
| **`ExpCh LO` `sSTD` ablation (`Full - NoSTD`)** | `NaN` (`NoSTD` aborts) | `+1.215 Hz` (`11/20`, `p=0.247`, **MISS**) |
| **`Pure SSA` `V1_ch(DCBA - AAAA)` (matched `P4=A`)** | **`+3.368 Hz` (`15/20`, `p=0.00189`, `p_holm=0.00757`)** | **`+2.049 Hz` (`10/20`, `p=0.0222`, `p_holm=0.0889`)** |
| **`Pure SSA` `sSTD` ablation (`Full - NoSTD`)** | `NaN` (`NoSTD` aborts) | `+1.840 Hz` (`12/20`, `p=0.0771`) |
| **`LO matched` `V1(AAAB - DCAB)` (`P4=B`)** | `-0.365 Hz` (`8/20`, `p=0.423`, `p_holm=0.796`) | `-0.087 Hz` (`10/20`, `p=0.864`, `p_holm=1.00`) |
| **`Rep GO` `PFC(AAAA - AAAB)`** | `+0.286 Hz` (`10/20`, `p=0.398`, `p_holm=0.796`) | `+0.104 Hz` (`11/20`, `p=0.822`, `p_holm=1.00`) |
| **`Rep GO` `ctx` ablation (`Full - NoCtx`)** | `+0.738 Hz` (`12/20`, `p=0.111`) | `+0.043 Hz` (`10/20`, `p=0.937`) |
| **`Nov GO` `PFC(AAAC - AAAB)`** | **`+1.415 Hz` (`14/20`, `p=0.00470`, `p_holm=0.0141`)** | `+0.668 Hz` (`10/20`, `p=0.296`, `p_holm=0.889`) |
| **`Nov GO` `ctx` ablation (`Full - NoCtx`)** | **`+1.536 Hz` (`12/20`, `p=0.0283`)** | `+0.339 Hz` (`7/20`, `p=0.655`) |
| **`Nov GO` vs `DBAC_ms` (`P4=C`)** | `+1.050 Hz` (`15/20`, `p=0.0617`) | `+0.434 Hz` (`12/20`, `p=0.578`) |
| **`Nov GO` `PFC(S)` layer** | **`+1.615 Hz` (`13/20`, `p=0.0128`)** | `+0.703 Hz` (`9/20`, `p=0.456`) |
| **Ephaptic `PFC(AAAB - Alpha0)`** | `+0.425 Hz` (`12/20`, `p=0.537`) | `+0.868 Hz` (`9/20`, `p=0.132`) |
| **Ephaptic `PFC(AAAC - Alpha0)`** | `+0.547 Hz` (`12/20`, `p=0.295`) | `+0.252 Hz` (`10/20`, `p=0.718`) |

### `Static-STD` Conductance Matching (`v2 -> v3`)
- In `v1` (`x_static = 1.00`, unmatched `NoSTD`), `NoSTD_AAAA_rep_go` and `NoSTD_AAAB_std` saturated `T_row0` to `[0.986, 0.934]` and `[0.973, 0.978]`, causing all `14` aborts.
- In `v2` (`x_static = 0.80`), `NoSTD_AAAA_rep_go` still reached `T_row0 = [0.736, 0.876]` (above `v2` `NoCtx`'s `x_syn_mean_active ≈ 0.772–0.774` and `v3` `Full`'s `0.761–0.762`, because the repeated-`A` channel adapts lower than the area mean).
- In `v3` (`x_static = 0.65`, `w_scale = 0.825`), `NoSTD` completed `100%` cleanly with `0` aborts across all `300/300` trials.

### Cross-Lineage Ephaptic Finding
Across `v1`, `v2`, and `v3`, ephaptic coupling (`alpha = 0.02 1/ms` vs `alpha = 0.0`) amplified `AAAB_std` transition memory `T[A, B]` by **`4.1×` (`v1`: `0.218` vs `0.053`)**, **`7.9×` (`v2`: `0.327` vs `0.042`)**, and **`5.0×` (`v3`: `0.271` vs `0.055`)**, and produced consistently positive mean `PFC` deltas in both `v1` (`+0.425 / +0.547 Hz`) and `v3` (`+0.868 / +0.252 Hz`).

## 3. Why `Lite` Stops Short of Full `R6` Qualification (Architectural Ceiling)

1. **Established in `Lite R6` (`3/3` or `2/2` replications):**
   - Zero-abort, deterministic (`repeat_diff = 0.0`), zero-omission 4-channel closed-loop operation (`v3`: `300/300`, `dt=0.05 ms`: `30/30`).
   - Highly selective 4-channel transition-memory learning `T[A, B]` (`p <= 2.2e-4`, `18/20` seeds; `20/20` vs `NoStim`, `p = 1.91e-6`).
   - Robust `V1_ch` adaptation (`Pure SSA`: `+3.37 Hz p=0.00189` in `v1`, `+2.05 Hz p=0.0222` in `v3`; `ExpCh LO`: `+1.98 Hz p=0.0222` in `v1`, `+2.08 Hz p=0.00772` in `v3`).
   - Significant `Nov GO` at `g_ctx_pA = 480 pA` (`v1`: `+1.415 Hz, p_holm = 0.0141`, ablation `p = 0.0283`).
2. **Genuine negative / unresolved boundary in `Lite` (`N = 3` E neurons/channel):**
   - **Stability-vs-sensitivity trade-off:** `g_ctx_pA = 480 pA` (`v1`/`v2`) achieves significant `Nov GO`, whereas `g_ctx_pA = 360 pA` (`v3`, needed for `0/300` aborts under linear `y_hat_dir`) under-powers `Nov GO` (`+0.668 Hz, p = 0.296`).
   - **Global repeat oddball (`Rep GO`):** Across both `v1` (`+0.286 Hz, p = 0.398`) and `v3` (`+0.104 Hz, p = 0.822`), `AAAA_rep_go` starts from an `sSTD`-adapted deficit on `P4 = A` and does not reach significance within the `3`-neuron/channel `PFC(M)` pool without destabilizing fixation.
   - **Bounded final pilot (`V4b_g240`, `V4b_g300`, reserved seeds `[14135..14138]`):** Increasing `tau_rep_s = 1.50, th_rep = 1.55` (keeping frozen `r_set_hz = 14.0 Hz`) still yielded `Rep GO = -0.09 Hz` at `g_ctx = 240` (`ab = 0`) and `ab = 3` at `g_ctx = 300`; lowering `r_set_hz = 10.0 Hz` starved `PFC(M)`.

## 4. Visualizations (`V0–V3`)

Generated from `v3` (`passed = False`, visually inspected):
- `V0`: [`docs/subprojects/omission-techtree/figures/lite_r6_v0_schematic.png`](figures/lite_r6_v0_schematic.png) — 3-area laminar schematic + ephaptic kernel (`0` cross-area / `2346` pairs).
- `V1`: [`docs/subprojects/omission-techtree/figures/lite_r6_v1_spont_raster.png`](figures/lite_r6_v1_spont_raster.png) — 1 s spontaneous raster (`alpha = 0.02 1/ms`).
- `V2`: [`docs/subprojects/omission-techtree/figures/lite_r6_v2_closed_loop.png`](figures/lite_r6_v2_closed_loop.png) — continuous `AAAC_nov_go` closed-loop trial (`seed = 14361`).
- `V3`: [`docs/subprojects/omission-techtree/figures/lite_r6_v3_atlas.png`](figures/lite_r6_v3_atlas.png) — 20-seed summary atlas (`passed=False`). *(Minor cosmetic note: leftmost x-axis labels `V1_ch(AB-AA)` and `V1_ch(DCBA-AA)` sit tightly adjacent.)*
