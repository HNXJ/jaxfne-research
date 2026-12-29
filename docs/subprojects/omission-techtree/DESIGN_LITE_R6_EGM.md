# Tier 1 Lite Rung 6 — Endogenous Event-Gated Memory (EGM) Design & Dev Results

**Author:** HN  
**Status:** `QUALIFIED` (`Lite R6 v4`, `6/6 PASS`, zero waivers; preserves `v1–v3` historical negative receipts)  
**Engine:** `jaxfne==0.5.19` · `AdexEphNetwork("lite")` (`N = 135`, `dt = 0.1 ms`)  
**Afferent:** `V1(M)` (`tau_r_ctx_s = 0.08 s`, `g_ctx_pA = 240.0 pA`; relay burst suppression deferred separately)  
**Preserved untouched:** `adexeph_tfne.py`, `lite_r1..r5`, `lite_r6_fourglo.py`, `lite_r6_fundaid.py`, `v1–v3` receipts/PNGs, and Fundaid receipts (`HYBRID_DIAGNOSTIC`). (`[14401..14420]` was subsequently executed once as frozen `v4` qualification, §4.)  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · `g_fb = 0.0` · zero schedule/slot/stimulus oracles.

---

## 1. Mechanism Equations (Strictly Causal, Zero Oracle)

From the causal filtered `V1(M)` channel rate `r_ctx_f[m]` (`tau_r_ctx_s = 0.08 s`):

1. **Fast sensory activity & unitary refractory onset event:**
   - `y_abs = clip(max(0, r_ctx_f - 8.0) / 8.0, 0, 1)`
   - `y_tgt = clip(max(0, y_abs - second_max(y_abs) - 0.20), 0, 1)`
   - `y_env = max(0.85 * y_env, y_tgt)`
   - Unitary refractory event (`evt_thr = 0.32`, `ref_steps = 10` = `200 ms`): emits `u_evt[m] = 1.0` when `y_tgt[m] - y_env[m] >= 0.32` outside refractory.
   - Delayed by `onset_lag_steps = 12` (`240 ms`) so an arriving pulse never self-predicts or fires `e_neg` against its own lingering `r_ctx_f` tail.
2. **Within-sequence endogenous activity gate (`g_seq`, `g_hold`) & repetition state (`c_rep`):**
   - `g_seq = max(exp(-dt / tau_seq_s) * g_seq, min(1.0, sum(u_evt)))` (`tau_seq_s = 0.50 s`)
   - `g_hold = clip((g_seq - 0.20) / 0.08, 0, 1)`
   - `a_rep_eff = exp(-dt * (g_hold / 4.0 + (1 - g_hold) / 0.08))`
   - `switch_keep = max(0.0, 1.0 - 2.0 * (sum(u_del) - u_del))` (delayed channel-symmetric reset)
   - `c_rep = clip(a_rep_eff * switch_keep * c_rep + u_del, 0.0, 4.0)`
   - `phi = clip((c_rep - 2.20) / 0.25, 0, 1)`
3. **Persistent Hebbian transition memory (`T_mat`):** unchanged (`eta_T = 2.5`, `tau_T_s = 25.0 s`), exact existing `T_eff`, WTA `y_hat`, `p_pred`, `s_ch`, `e_pos`, `e_neg`, `e_prev`.

### Analytical Timing & Stability Bounds
- **NoStim zero fixed point:** `r_ctx_f = 0 → y_tgt = u_evt = g_seq = c_rep = phi = T_mat = y_hat = e_prev = 0`.
- **Within-sequence hold (`SOA <= 0.60 s`):** `exp(-0.50 / 0.50) = 0.368 > 0.28 = g_thr + g_width` → `g_hold = 1.0` across pulses.
- **Inter-sequence clear (`G_min = 1.00 s`):** `exp(-0.90 / 0.50) = 0.165 < 0.20 = g_thr` → `g_hold = 0.0`, clearing `c_rep` with `tau_gap_s = 0.08 s` before the next sequence.
- **P2 vs P3 separation (unitary events, `tau_hold_s = 4.0 s`):** `c_2 ≈ 1.88 < 2.20 = th_rep` vs `c_3 ≈ 2.66 > 2.45 = th_rep + th_width`.
- **Channel equivariance & boundedness:** verified by unit tests (`test_omission_techtree_lite_r6_egm.py`, `6/6 PASS`).

---

## 2. Offline Benchmark & Generalization Controls (`[14135..14138]`, `V1(M)`, `τ = 0.08 s`)

Empirical continuous onset integrals (`onset_gain = 1.2`) gave `c_2 ∈ [1.675, 2.070]` vs `c_3 ∈ [2.385, 2.809]` (`0.315`-unit non-overlapping gap).

| Model / Control | `NS_yh` | `DCBA_e` | `preP4` | `P3_en` | `T_sel` | `AB_e / AA_e / AC_e` | `AA-AB` | `AC-AB` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `ORIG_th125` (raw) | `0.000` | `0.000` | `0.910` | `1.000` | `0.645` | `0.014 / 0.939 / 1.407` | `+0.926` | `+1.394` |
| `ORIG_th160` (raw) | `0.000` | `0.000` | `0.515` | `0.500` | `0.326` | `0.061 / 0.594 / 0.830` | `+0.533` | `+0.768` |
| `EGM` (raw nominal) | `0.000` | `0.000` | `0.444` | `0.500`* | `0.444` | `0.011 / 0.533 / 0.665` | `+0.522` | `+0.654` |
| `EGM` `SOA_040` (spliced) | `-` | `-` | `1.000` | **`0.000`** | `0.679` | `0.000 / 1.046 / 1.381` | `+1.046` | `+1.381` |
| `EGM` `SOA_050` (spliced) | `-` | `-` | `1.000` | **`0.000`** | `0.732` | `0.000 / 1.201 / 1.262` | `+1.201` | `+1.262` |
| `EGM` `SOA_060` (spliced) | `-` | `-` | `0.906` | **`0.000`** | `0.481` | `0.018 / 1.089 / 1.381` | `+1.071` | `+1.363` |
| `EGM` `SOA_JITTER` | `-` | `-` | `1.000` | **`0.000`** | `0.698` | `0.000 / 1.098 / 1.196` | `+1.098` | `+1.196` |
| `EGM` `GAP_JITTER` | `-` | `-` | `1.000` | **`0.000`** | `0.705` | `0.000 / 1.201 / 1.262` | `+1.201` | `+1.262` |
| `EGM` `ORDER_BBBA` | `-` | `-` | `1.000` | **`0.000`** | `0.659` | `0.000 / 1.151 / 1.262` | `+1.151` | `+1.262` |
| `EGM` `ORDER_CCCD` | `-` | `-` | `1.000` | **`0.000`** | `0.725` | `0.000 / 1.077 / 1.387` | `+1.077` | `+1.387` |
| `EGM` `ORDER_DDDA` | `-` | `-` | `1.000` | `0.250` | `0.673` | `0.000 / 1.184 / 1.333` | `+1.184` | `+1.333` |

\*Residual `P3_en = 0.500` on `RAW_NOMINAL` arose from `2/80` isolated spontaneous `V1(M)` spikes preceding `P1` (`seed=14136 t=571`, `seed=14137 t=425`), shifting the unitary count by `+1`.

---

## 3. Closed-Loop Development Results (`184/184` Completed, `0` Aborts)

### 3.1 Bounded 8-Seed Dev Check (`[14393..14400]`, `g_ctx_pA = 240.0`)
Receipt: `works/fixation-oglo/data/techtree_lite_r6_egm_devcheck_8.json` (`263.2 s`, `tag = "DEV_CHECK_EGM"`).

- **Closure:** **`120/120`, `0` aborts**, `max_r50 = 0.802`, `max_rate = 14.7 Hz`.
- **Null & prediction:** `NS_yh = 0.0000`, `NS_e = 0.0000`, **`preP4 = 0.535`**, `P3_en = 0.464`, **`e_sum(AB/AA/AC) = 0.005 / 0.572 / 0.845`**.
- **Contrasts (`n = 8`, exact paired two-sided sign-flip `p_sf`):**
  - `T_sel`: **`+0.451`** (`p = 0.00781`, `8/8` pos) · `T_vs_NS`: **`+0.477`** (`p = 0.00781`, `8/8` pos)
  - `ExpCh LO`: `+1.128 Hz` (`p = 0.547`, `5/8` pos) · `sSTD abl`: `+1.215 Hz` (`p = 0.484`, `6/8` pos) · `Pure SSA`: `+2.517 Hz` (`p = 0.0781`, `6/8` pos)
  - **`Rep GO`:** **`+2.496 Hz`** (`p = 0.0625`, `6/8` pos) · **`Rep GO ctx abl`:** **`+3.668 Hz`** (`p = 0.02344`, `7/8` pos)
  - **`Nov GO`:** **`+5.751 Hz`** (`p = 0.03125`, `6/8` pos) · **`Nov GO ctx abl`:** **`+5.425 Hz`** (`p = 0.03906`, `7/8` pos)

### 3.2 Closed-Loop Anti-Memorization Controls (`[14135..14138]`, `n = 4`)
Receipt: `works/fixation-oglo/data/techtree_lite_r6_egm_genctrl_4.json` (`146.7 s`, `tag = "DEV_CHECK_EGM_GENCTRL"`).

| Suite | `done` | `ab` | `r50` | `preP4` | `P3_en` | `Tsel` | `Rep GO` | `Nov GO` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SOA_040` (`0.40 s`) | `16/16` | `0` | `0.870` | `0.341` | `0.055` | `+0.356` | `+1.35` | `+3.95` |
| `SOA_060` (`0.60 s`) | `16/16` | `0` | `0.578` | `0.546` | `0.233` | `+0.352` | `+2.56` | `+5.95` |
| `GAP_JITTER` (`[1.0..1.6] s`) | `16/16` | `0` | `0.657` | `0.598` | **`0.000`** | `+0.481` | `+3.52` | `+5.99` |
| `ORDER_BBBA` (`B → A`) | `16/16` | `0` | `0.592` | **`0.970`** | **`0.000`** | `+0.577` | `+4.56` | `+9.29` |

---

## 4. Remaining Limitations & Qualification Outcome (`v4` `QUALIFIED`, `6/6 PASS`)
- **Spontaneous `V1(M)` onset hits:** `P3_en = 0.464` on `[14393..14400]` dropped to `0.100` on fresh `[14401..14420]` (`0/330` aborts, `max_r50 = 0.835`, `NS_yh = 0.0`, `NS_e = 0.0`).
- **Relay burst suppression:** remains deferred to a separate study to restore a clean `PFC(M)` afferent without altering `adexeph_tfne.py` inside `R6`.
- **Single-shot `v4` qualification (`[14401..14420]`, `dt = 0.05 ms` on `[14401..14406]`):** `techtree_lite_r6_fourglo_v4.json` (`sha256: 3f009a30018cd3b9b302e613c986de48f708f3ee19df2cc65aa074c1907d876f`, `891.3 s`, pre-exec critic `ACCEPT 96/100`) passed **`6/6` unchanged `R6-G1..R6-G6` gates** with zero waivers (`ExpCh LO = +4.340 Hz p=6.48e-5`, `sSTD abl = +4.063 Hz p=1.35e-4`, `T_sel = +0.483 p=1.91e-6`, `Rep GO = +2.387 Hz p_holm=0.00220`, `Rep ctx abl = +2.205 Hz p=0.0158`, `Nov GO = +5.903 Hz p_holm=0.000458`, `Nov ctx abl = +4.861 Hz p=0.000248`). Preserved `v1–v3` negative receipts and Fundaid `HYBRID_DIAGNOSTIC` receipts remain untouched. `R7` (`fixation dms`) is eligible to begin after post-execution audit.
