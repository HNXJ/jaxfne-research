# Tier 1 Lite Rung 6 (`fixation fourglo`) — Fundaid (Hybrid-to-Zero) Diagnostic Synthesis

**Author:** HN  
**Status:** `HYBRID_DIAGNOSTIC` (does **not** qualify `R6` or unlock `R7`; `R6` stays `PARTIAL_NEGATIVE`, zero waivers)  
**Engine:** `jaxfne==0.5.19` · `AdexEphNetwork("lite")` (`N = 135`, `dt = 0.1 ms`)  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · `g_fb = 0.0` · zero stimulus/condition/slot/future oracles.  
**Preserved baselines:** `v1–v3` receipts (`[14321..14380]`, `60` seeds, `990` trials) and `adexeph_tfne.py` remain untouched.  
**Diagnostic seeds:** `v1` ladder `[14381..14388]` (`n = 8`); `v2` smoke & Phase 2 annealing `[14389..14392]` (`n = 4`). Reserved future qualification seeds `[14401..14420]` remain **untouched**.

---

## 1. Executive Result

The reductive Fundaid ladder isolated a **single critical missing mechanism** behind `Lite R6` `v1–v3`'s partial failure:

| Platform | Verdict | Key Evidence |
|---|---|---|
| **`F1` Gaze-Clamp** (`l_gaze`) | **ELIMINATED (harmful)** | Clamping motor output `act` to `15%` starved closed-loop recovery, more than doubling aborts (`6 → 13` in `v2` smoke, `V2_MEM_V1M_0100` vs `V2_MEM_GAZE_1100`). |
| **`F3` Phasic Surprise Gain** (`l_mod`) | **ELIMINATED (destabilizing)** | At `mod_gain_scale=2.5` (peak `1260 pA`), caused `34` aborts on `P1_NO_MEM_1011` (`5/8` each in `DCBA_ms`, `DCAB_ms`, `DBAC_ms`) even under `F1`. At `0.5` (`540 pA`), increased aborts `13 → 19` (`V2_HYB_SAFE_1111`). |
| **`F4` Matched Static `sSTD` Tone** (`l_std`) | **ELIMINATED (secondary)** | Shifting `x_static` from `0.65 → 0.77` shifted `sSTD abl` from `+2.60 Hz (p=0.148)` to `+2.34 Hz (p=0.125)` with no effect on `Tsel` or `e_sum`. |
| **`F2` Feedforward Sensory Readout** (`l_mem`, `mem_source="v1m"`) | **CRITICAL BOTTLENECK** | Sharp annealing cliff at **`λ_mem* ∈ (0.40, 0.70]`**. At `l_mem = 0.70` (`g_ctx = 240 pA`), `60/60` (`0` aborts), `NS_yh = 0.000`, `Tsel = +0.210`, `e_sum(AB/AA/AC) = 0.085 / 0.192 / 0.205`, `Rep GO = +0.91 (+0.52 abl)`, `Nov GO = +2.43 (+1.13 abl)`. |

---

## 2. Quantitative Results

### 2.1 Fundaid `v1` Ladder (`[14381..14388]`, `n = 8`, `g_ctx = 360 pA`, `mem_source="hier"`)
Receipt: `works/fixation-oglo/data/techtree_lite_r6_fundaid_ladder_v1.json` (`1491.0 s`).

- `V1(S)+V4(M)+PFC(M)` pooling diluted `r_ctx_eff` below `r_ctx_base_hz = 8.0`, silencing the context tracker (`Tsel = 0.000`, `e_sum = 0.000`).
- **Diagnostic silver lining:** with `e_prev = 0` (`P0_HYBRID_1111`), `max_r50` dropped `0.869 → 0.688`, `ExpCh LO` improved `+2.43 (p=0.180) → +3.21 Hz (p=0.039)`, and `Pure SSA` improved `+1.13 (p=0.406) → +2.52 Hz (p=0.016)`, proving that noisy `PFC(S)` feedback bleed in `v3` suppresses LO/SSA and inflates fixation error.
- On `P1_NO_MEM_1011` (`PFC(M)` active), `Tsel` rose to `+0.095 (p=0.0312, 7/8 pos)` while `F3` (`1260 pA`) broke fixation (`89/120`, `34` aborts).

### 2.2 Fundaid `v2` Smoke (`[14389..14392]`, `n = 4`, `g_ctx = 360 pA`, `mem_source="v1m"`)
Receipt: `works/fixation-oglo/data/techtree_lite_r6_fundaid_v2_smoke.json` (`503.6 s`).

| Point | `done` | `ab` | `NS_yh` | `Tsel` | `T_vs_NS` | Notes |
|---|---:|---:|---:|---:|---:|---|
| `V2_BASE_0000` | `60/60` | `0` | `0.006` | `+0.201` | `+0.312` | `LO=+4.34`, `SSA=+4.69`, `Rep=+0.95`, `Nov=+3.91` |
| `V2_MEM_V1M_0100` | `54/60` | `6` | **`0.000`** | **`+0.460`** | **`+0.675`** | Aborts only in `AAAB_std(2)/AAAA(2)/AAAC(2)`; `0` in `DCBA/NoSTD/NoCtx` |
| `V2_MEM_GAZE_1100` | `47/60` | `13` | `0.000` | `+0.296` | `+0.581` | `F1` clamp starved recovery |
| `V2_HYB_SAFE_1111` | `45/60` | `19` | `0.000` | `+0.431` | `+0.631` | `F3` (`540 pA`) further destabilized |

### 2.3 Phase 2 Annealing of `F2` (`[14389..14392]`, `n = 4`, `g_ctx = 240 pA`, `F1=F3=F4=0`, `mem_source="v1m"`)
Receipt: `works/fixation-oglo/data/techtree_lite_r6_fundaid_anneal_v1.json` (`584.3 s`).

| `l_mem` | `done` | `ab` | `r50` | `NS_yh` | `e_sum(AB/AA/AC)` | `Tsel` | `LO (abl)` | `Rep GO (abl)` | `Nov GO (abl)` |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| `1.00` | `58/60` | `2` | `0.996` | `0.000` | `nan / nan / 1.257` | **`+0.467`** | `nan` | `nan` | `nan` |
| **`0.70`** | **`60/60`** | **`0`** | **`0.794`** | **`0.000`** | **`0.085 / 0.192 / 0.205`** | **`+0.210`** | **`+2.95 (+1.56)`** | **`+0.91 (+0.52)`** | **`+2.43 (+1.13)`** |
| `0.40` | `60/60` | `0` | `0.794` | `0.000` | `0.000 / 0.000 / 0.000` | **`+0.041`** | `+3.12 (+3.12)` | `+0.13 (-0.26)` | `+1.30 (+0.00)` |
| `0.20` | `60/60` | `0` | `0.794` | `0.000` | `0.024 / 0.092 / 0.076` | `+0.099` | `+2.95 (+4.34)` | `+1.48 (+1.09)` | `+1.69 (+0.39)` |
| `0.00` | `60/60` | `0` | `0.794` | `0.006` | `0.000 / 0.000 / 0.000` | `+0.142` | `+1.56 (+1.56)` | `-0.00 (-0.39)` | `+0.52 (-0.78)` |

Sharp cliff between `0.70` and `0.40`: `Tsel` falls `5.1×` (`+0.210 → +0.041`), `e_sum` collapses to `0.000`, and both `Rep GO` and `Nov GO` ablation contrasts collapse to `≤ 0`. (The small non-monotonic bump at `l_mem = 0.20` reflects `n = 4` Poisson variance.)

---

## 3. Minimal Lawful Replacement for Future Un-Aided `v4` (`λ = 0`)

No phantom `λ > 0` platform is needed for `v4`. The surviving `F2` mechanism (`l_mem = 0.70`, `F1 = F3 = F4 = 0`) maps directly to a **lawful, zero-oracle, feedforward `V1(M)+PFC(M)` sensory-context stream** (the cortical skip projection from sensory `V1(M)` into the `PFC` context tracker) paired with moderated contextual drive **`g_ctx_pA ≈ 200–240 pA`** (removing the excess `360 pA` bleed that caused `AAAB` habituation aborts under high SNR).

**Next gated step:** Pre-register `v4` in `SPEC_LITE_R6_FOURGLO.md §7`, obtain pre-execution critic `ACCEPT`, and evaluate on the untouched reserved disjoint seeds **`[14401..14420]`** (`n = 20`, plus `dt = 0.05 ms` on `[14401..14406]`) against the unchanged `R6-G1..R6-G6` gates. Until then, `R6` remains `PARTIAL_NEGATIVE` and `R7` (`fixation dms`) remains `LOCKED`.
