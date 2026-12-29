# Tier 1 Lite Rung 6 (`fixation fourglo`) — Fundaid (Hybrid-to-Zero) Diagnostic Synthesis

**Author:** HN  
**Status:** `HYBRID_DIAGNOSTIC` (does **not** qualify `R6` or unlock `R7`; `R6` stays `PARTIAL_NEGATIVE`, zero waivers)  
**Engine:** `jaxfne==0.5.19` · `AdexEphNetwork("lite")` (`N = 135`, `dt = 0.1 ms`)  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · `g_fb = 0.0` · zero stimulus/condition/slot/future oracles.  
**Preserved baselines:** `v1–v3` receipts (`[14321..14380]`, `60` seeds, `990` trials) and `adexeph_tfne.py` remain untouched.  
**Diagnostic seeds:** `v1` ladder `[14381..14388]` (`n = 8`); `v2` smoke & Phase 2 annealing `[14389..14392]` (`n = 4`). Reserved future qualification seeds `[14401..14420]` remain **untouched**.

---

## 1. Executive Result

The reductive Fundaid ladder isolated a **readout / noise-amplification bottleneck**, but the Phase 2 annealing curve alone was **non-monotonic / U-shaped** and confounded area source (`V1(M)` vs `PFC(M)`), temporal filter constant (`0.08 s` vs `0.12 s`), firing-rate scale, and motor-error input (`drives[:, ch]` into `V1(M)`). It is **preserved strictly as `HYBRID_DIAGNOSTIC`**, not as proof of a unique cliff or of stimulus-selectivity loss across the hierarchy.

| Platform | Verdict | Key Evidence |
|---|---|---|
| **`F1` Gaze-Clamp** (`l_gaze`) | **ELIMINATED (harmful)** | Clamping motor output `act` to `15%` starved closed-loop recovery, more than doubling aborts (`6 → 13` in `v2` smoke, `V2_MEM_V1M_0100` vs `V2_MEM_GAZE_1100`). |
| **`F3` Phasic Surprise Gain** (`l_mod`) | **ELIMINATED (destabilizing)** | At `mod_gain_scale=2.5` (peak `1260 pA`), caused `34` aborts on `P1_NO_MEM_1011` (`5/8` each in `DCBA_ms`, `DCAB_ms`, `DBAC_ms`) even under `F1`. At `0.5` (`540 pA`), increased aborts `13 → 19` (`V2_HYB_SAFE_1111`). |
| **`F4` Matched Static `sSTD` Tone** (`l_std`) | **ELIMINATED (secondary)** | Shifting `x_static` from `0.65 → 0.77` shifted `sSTD abl` from `+2.60 Hz (p=0.148)` to `+2.34 Hz (p=0.125)` with no effect on `Tsel` or `e_sum`. |
| **`F2` Feedforward Readout** (`l_mem`, `mem_source="v1m"`) | **PRIMARY CONFOUNDED LEAD** | Phase 2 annealing was **non-monotonic / U-shaped** (`Tsel`: `0.467 → 0.210 → 0.041 → 0.099 → 0.142`). Offline factorization (§2.4) shows **evoked peaks are preserved across `V1(M) → PFC(M)`**; what degrades is **spontaneous synchronous burst variance** (`NS_sd: 6.91 → 14.37 Hz`, `NS_p95: 16.67 → 50.00 Hz`) from the all-to-all `w_nS = 12.0` relay. |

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

**Note (correction of earlier interpretation):** The annealing curve is **non-monotonic / U-shaped** (`Tsel`: `0.467 → 0.210 → 0.041 → 0.099 → 0.142`) and **does not establish a unique cliff `λ_mem* ∈ (0.40, 0.70]`**. Nor can the `l_mem = 0.20` rebound be attributed solely to `n = 4` Poisson variance: `l_mem` simultaneously interpolated area source (`V1(M)` vs `PFC(M)`), temporal filter constant (`mem_tau_s = 0.08 s` vs `tau_r_ctx_s = 0.12 s`), firing-rate scale, and motor-error input (`drives[:, ch]` entering `V1(M)`). §2.4 factorizes these four variables on open-loop traces.

### 2.4 Offline Confounder Factorization & Rate-Matched Stream Comparison

Recorded open-loop (`g_ctx_pA = 0.0`, exact `NoCtx`, `20` trials, `64.7 s`) on pilot seeds `[14135..14138]` (`scratch/r6_multilayer_openloop_traces.npz`). Reserved qualification seeds `[14401..14420]` were **not** touched.

#### Factor 1 — Raw Tracker Drive (`NoStim` baseline & `AAAB_std` evoked peaks, Hz)

| Layer | `NS_mean` | `NS_sd` | `NS_p95` | `NS_p99` | `P1_tgt` | `P2_tgt` | `P3_tgt` | `P4_tgt` | `P1_nt` | `P4_nt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1_M` | `2.38` | **`6.91`** | **`16.67`** | **`33.33`** | `14.58` | `16.67` | `12.50` | `16.15` | `2.95` | `2.60` |
| `V1_S` | `4.30` | `13.16` | `50.00` | `50.00` | `14.06` | `17.19` | `12.50` | `17.19` | `4.17` | `3.47` |
| `V4_M` | `4.48` | `14.16` | `50.00` | `50.00` | `14.06` | `17.19` | `12.50` | `17.19` | `3.65` | `3.13` |
| `V4_S` | `4.52` | `14.30` | `50.00` | `50.00` | `14.06` | `17.19` | `12.50` | `17.19` | `3.13` | `2.60` |
| `PFC_M` | `4.53` | **`14.37`** | **`50.00`** | **`50.00`** | `14.06` | `17.19` | `12.50` | `17.19` | `3.13` | `3.12` |

**Finding:** Stimulus-evoked peaks (`P1–P4`) are **preserved identically** from `V1(S)` through `PFC(M)`. What doubles/triples downstream is **spontaneous synchronous burst variance** (`NS_mean: 2.38 → 4.53 Hz`, `NS_sd: 6.91 → 14.37 Hz`, `NS_p95: 16.67 → 50.00 Hz`) amplified by the all-to-all `w_nS = 12.0` laminar/inter-area relay (`adexeph_tfne.py:229-237`).

#### Factor 2 — Motor / Gaze Contamination (`drives[:, ch]` in pA)

| Layer | `NS r` | `NS R²` | `NonStim r` | `NonStim R²` | `frac(>8 Hz & drv ≥ p90)` | `frac(≤8 Hz & drv ≥ p90)` |
|---|---:|---:|---:|---:|---:|---:|
| `V1_M` | `+0.201` | `0.0405` | `+0.242` | `0.0587` | `0.209` | `0.085` |
| `V1_S` | `+0.129` | `0.0167` | `+0.133` | `0.0178` | `0.169` | `0.092` |
| `V4_M` | `+0.128` | `0.0164` | `+0.130` | `0.0169` | `0.177` | `0.092` |
| `V4_S` | `+0.129` | `0.0166` | `+0.131` | `0.0172` | `0.183` | `0.092` |
| `PFC_M` | `+0.133` | `0.0176` | `+0.130` | `0.0170` | `0.189` | `0.091` |

`NS_drv_p90 = 33.6 pA`. Gaze-error variance coupling is small everywhere (`R² < 6%`), ~`3×` higher in `V1_M` than in `V1_S..PFC_M`.

#### Factor 4 — Stimulus-Selectivity Across Hierarchy (`AAAB_std`, `[0..160) ms`)

| Layer | `P1 ctr` (`d'`) | `P2 ctr` (`d'`) | `P3 ctr` (`d'`) | `P4 ctr` (`d'`) |
|---|---:|---:|---:|---:|
| `V1_M` | `+7.81` (`0.70`) | `+11.46` (`1.02`) | `+3.12` (`0.61`) | `+9.37` (`0.84`) |
| `V1_S` | `+3.65` (`0.53`) | `+9.90` (`0.80`) | `+1.56` (`0.45`) | `+6.77` (`0.74`) |
| `V4_M` | `+4.69` (`0.56`) | `+9.38` (`0.78`) | `+1.56` (`0.45`) | `+7.81` (`0.75`) |
| `V4_S` | `+6.25` (`0.60`) | `+10.94` (`0.84`) | `+1.56` (`0.45`) | `+9.38` (`0.78`) |
| `PFC_M` | `+6.25` (`0.61`) | `+10.94` (`0.82`) | `+0.00` (`0.45`) | `+7.81` (`0.75`) |

Selectivity drops mainly across the single `V1(M) → V1(S)` relay (where `NS_sd` jumps `6.91 → 13.16 Hz`), then remains flat through `PFC(M)` (`d' = 0.74–0.78` at `P4`).

#### Factor 3 — Temporal Filtering Confound (matched `τ`, raw rates)

| Stream | `τ` (s) | `NS_yh` | `NS_e` | `DCBA_e` | `T_AB` | `T_sel` | `AB_e` | `AA_e` | `AC_e` | `AA-AB` | `AC-AB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PFC_M` (`w=0.00`) | `0.06` | `0.000` | `0.000` | `0.000` | `0.986` | `-0.007` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |
| `PFC_M` (`w=0.00`) | `0.08` | `0.304` | `0.277` | `0.000` | `0.986` | `+0.131` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |
| `mix_v1m_w=0.50` | `0.08` | **`0.000`** | **`0.000`** | **`0.000`** | `0.842` | **`+0.613`** | `0.017` | `0.894` | `1.390` | **`+0.877`** | **`+1.373`** |
| `V1_M` (`w=1.00`) | `0.08` | **`0.000`** | **`0.000`** | **`0.000`** | `0.793` | **`+0.645`** | `0.014` | `0.939` | `1.407` | **`+0.926`** | **`+1.394`** |
| `V1_S` | `0.08` | `0.131` | `0.118` | `0.301` | `0.986` | `+0.270` | `0.135` | `0.530` | `0.925` | `+0.395` | `+0.790` |
| `PFC_M` (`w=0.00`) | `0.10` | `0.004` | `0.000` | `0.237` | `0.874` | `+0.400` | `0.110` | `0.632` | `0.930` | `+0.522` | `+0.820` |
| `V1_S` | `0.10` | `0.022` | `0.007` | `0.187` | `0.750` | `+0.422` | `0.039` | `0.659` | `1.078` | `+0.620` | `+1.039` |
| `PFC_M` (`w=0.00`) | `0.12` | `0.000` | `0.000` | `0.019` | `0.410` | `+0.247` | `0.030` | `0.302` | `0.500` | `+0.272` | `+0.470` |
| `mix_v1m_w=0.50` | `0.12` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |
| `V1_M` (`w=1.00`) | `0.12` | `0.000` | `0.000` | `0.000` | `0.017` | `+0.015` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |

At matched `τ = 0.08 s`, `mix_v1m` improves cleanly without collapsing (`T_sel: 0.131 → 0.452 → 0.613 → 0.504 → 0.645`), whereas `τ = 0.12 s` starves `V1_M` (`NS_mean = 2.38 Hz` sits far below `r_ctx_base_hz = 8.0 Hz`).

#### Factor 5 — Rate-Matched Stream Comparison (affine-mapped to `V1_M`: `NS_mean=2.38 Hz`, `P1_tgt=14.58 Hz`)

| Stream | `τ` (s) | `scale` | `NS_yh` | `NS_e` | `DCBA_e` | `T_AB` | `T_sel` | `AB_e` | `AA_e` | `AC_e` | `AA-AB` | `AC-AB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PFC_M_only` | `0.08` | `1.28` | `0.000` | `0.000` | `0.000` | `0.986` | `-0.006` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |
| `V1_S_only` | `0.08` | `1.25` | `0.000` | `0.000` | `0.000` | `0.986` | `+0.003` | `0.000` | `0.000` | `0.000` | `+0.000` | `+0.000` |
| `V1_M_only` | `0.08` | `1.00` | **`0.000`** | **`0.000`** | **`0.000`** | `0.793` | **`+0.645`** | `0.014` | `0.939` | `1.407` | **`+0.926`** | **`+1.394`** |
| `mix_v1m_w=0.50` | `0.08` | `1.12` | **`0.000`** | **`0.000`** | `0.036` | `0.942` | **`+0.588`** | `0.020` | `0.950` | `1.423` | **`+0.930`** | **`+1.403`** |
| `PFC_M_only` | `0.12` | `1.28` | `0.059` | `0.012` | `0.434` | `0.987` | `+0.241` | `0.126` | `0.650` | `0.894` | `+0.525` | `+0.768` |
| `V1_S_only` | `0.12` | `1.25` | `0.098` | `0.090` | `0.237` | `0.964` | `+0.451` | `0.003` | `0.747` | `1.412` | `+0.744` | `+1.409` |
| `mix_v1s_w=0.50` | `0.12` | `1.26` | `0.000` | `0.000` | `0.266` | `0.648` | `+0.410` | `0.053` | `0.499` | `0.955` | `+0.446` | `+0.902` |

Even when rate-matched to `V1_M`, `PFC_M`-only and `V1_S`-only saturate `T_mat` at `τ = 0.08 s` and violate `NS_yh < 0.05` at `τ = 0.12 s` because of their `2×` higher spontaneous synchronous-burst SD (`14.37 / 13.16 Hz` vs `6.91 Hz`).

---

## 3. Pre-Freeze Mechanism Selection & Honest Structural Closure

Reserved qualification seeds **`[14401..14420]` remain 100% untouched**. `R6` remains **`PARTIAL_NEGATIVE`** and `R7` (`fixation dms`) remains **`LOCKED`**.

### 3.1 Three-Candidate Closed-Loop Pilot (`[14135..14138]`, `g_ctx_pA = 240.0`, `x_static_nostd = 0.65`)

| Candidate | `done` | `ab` | `r50` | `NS_yh` | `NS_e` | `e_sum (AB/AA/AC)` | `LO (abl)` | `SSA` | `Tsel (TvsNS)` | `Rep GO (abl)` | `Nov GO (abl)` |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
| `C_PFC_tau010` (`PFC_M`, `τ=0.10`) | `57/60` | `3` | `1.000` | `0.109` | `0.049` | `nan` | `nan` | `nan` | `+0.352 (+0.625)` | `nan` | `nan` |
| `C_MIX_v1m_050` (`0.5/0.5`, `τ=0.08`) | `60/60` | `0` | `0.883` | `0.000` | `0.000` | `0.038 / 1.029 / 1.388` | `+1.74 (+0.17)` | `+1.39` | `+0.540 (+0.755)` | `+1.61 (+2.78)` | `+6.77 (+6.90)` |
| **`C_V1M_100`** (`V1_M`, `τ=0.08`) | **`60/60`** | **`0`** | **`0.849`** | **`0.000`** | **`0.000`** | **`0.024 / 1.166 / 1.369`** | **`+4.34 (+5.38)`** | **`+3.82`** | **`+0.587 (+0.778)`** | **`+1.87 (+3.04)`** | **`+7.03 (+7.16)`** |

### 3.2 Pre-Freeze Dev Checks on `[14393..14400]` (`n = 8`, `g_ctx_pA = 240.0` unchanged)

| Check (Receipt, `DEV_CHECK_PRE_FREEZE`) | `done` | `ab` | `r50` | `NS_yh / NS_e` | `Tsel` (`p_sf`, pos) | `LO` (`abl`) | `SSA` | `Rep GO` (`abl`) | `Nov GO` (`abl`) | Freeze Gate |
|---|---:|---:|---:|---|---|---|---:|---|---|---|
| `C_V1M_100`, `th_rep=1.25` (`techtree_lite_r6_v4_devcheck_8.json`) | `117/120` | `3` | `0.990` | `0.000 / 0.000` | `+0.501` (`0.00781`, `8/8`) | `nan` (`5/8`, `6/8`) | `nan` (`3/8`) | `nan` (`7/8`, `7/8`) | `nan` (`7/8`, `7/8`) | **FAIL** (`1` seed `14396` aborted) |
| `C_V1M_100`, `th_rep=1.60` (`techtree_lite_r6_v4_devcheck_8_p3fix.json`) | `120/120` | `0` | `0.785` | `0.000 / 0.000` | `+0.212` (`0.01562`, `7/8`) | `+1.65` (`+1.91`) | `+2.08` (`p=0.0625`) | **`-0.13`** (`+1.04`) | `+2.52` (`+2.19`) | **FAIL** (`rep_go_pfc ≤ 0`) |

- **Abort root cause:** At `th_rep = 1.25`, **`8/8` seeds** on `[14393..14400]` showed premature **`P3=A e_neg_max = 1.000`** (seed `14396` reached `max_r50 = 1.011`, `ab = 1`).
- **Why raising `th_rep` failed:** At `tau_rep_s = 1.20 s`, `c_rep[0]` carries over across the `1.30 s` inter-sequence gap, so `P2`-post (`1.93–2.12`) in sequences `2–5` overlaps `P3`-post (`2.06–2.35`). Raising `th_rep` to `1.60` achieved `0` aborts (`r50 = 0.785`) and `Nov GO = +2.52 Hz (p=0.0469)`, but cut `P4 AAAA e_sum` `4×` (`1.166 → 0.288`), dropping `rep_go_pfc` to `-0.13 Hz`.

### 3.3 Offline `tau_rep_s × th_rep` Sequence-Reset Check (`[14135..14138]`, `V1_M`, `τ=0.08`)

A single exponential onset accumulator (`onset_gain = 1.2`) failed **0/20** grid points against the strict admission gate (`NS_yh == 0.000`, `DCBA_e ≤ 0.02`, `P3_eneg ≤ 0.45`, `T_sel ≥ 0.35`, `AA-AB ≥ 0.75`, `AC-AB ≥ 1.10`):

| `tau_rep_s` | `th_rep` | `NS_yh` | `DCBA_e` | `T_AB` | `T_sel` | `P3_eneg` | `AB_e / AA_e / AC_e` | `AA-AB` | `AC-AB` | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `0.55–0.75` | `1.25–1.55` | `0.000` | `0.000` | `0.000–0.053` | `0.000–0.050` | `0.000` | `0.000 / 0.000 / 0.000` | `+0.000` | `+0.000` | `-` |
| `0.85` | `1.25` | `0.000` | `0.000` | `0.184` | `0.175` | `0.268` | `0.084 / 0.120 / 0.162` | `+0.036` | `+0.077` | `-` |
| `0.85` | `1.35–1.55` | `0.000` | `0.000` | `0.025–0.077` | `0.023–0.072` | `0.000` | `0.000 / 0.000 / 0.000` | `+0.000` | `+0.000` | `-` |
| `0.95` | `1.25` | `0.000` | `0.000` | `0.454` | `0.427` | **`0.855`** | `0.060 / 0.837 / 1.166` | `+0.778` | `+1.106` | `-` |
| `0.95` | `1.35` | `0.000` | `0.000` | `0.244` | `0.231` | `0.445` | `0.114 / 0.276 / 0.392` | `+0.161` | `+0.277` | `-` |
| `0.95` | `1.45–1.55` | `0.000` | `0.000` | `0.051–0.110` | `0.048–0.104` | `0.000–0.002` | `0.000–0.013 / 0.000–0.021 / 0.000–0.028` | `≤+0.008` | `≤+0.015` | `-` |

### 3.4 Required Next Structural Mechanism (Future Horizon, Not Executed Here)

Two distinct circuit defects must be addressed structurally before any future `v4` freeze — neither is solvable by `g_ctx` tuning:

1. **Sequence-counting / silent-gap reset:** replace the single leaky `c_rep` accumulator with a **two-timescale (or gap-reset) repetition counter** that decays rapidly during silent inter-sequence gaps (`1.30 s`) while retaining count cleanly across `SOA = 0.50 s` pulses (`P1→P2→P3`), driving `P3=A e_neg → 0` without collapsing `P4` `AAAA/AAAC` `e_sum`.
2. **Relay burst-variance suppression:** attenuate the all-to-all `w_nS = 12.0` relay amplification (`NS_sd: 6.91 → 14.37 Hz`, `NS_p95: 16.67 → 50.00 Hz`) — or use the cleaner `V1(M)` sensory-context stream — so downstream `PFC(M)` does not violate `NoStim` false-prediction ceilings.

No further dev iteration was performed and reserved qualification seeds `[14401..14420]` were **not** consumed.
