# Confirmatory Result: `laminar-longterm-habituation` (v1, Single-Shot)

**Status:** `EXECUTED_RETIRED_SINGLE_SHOT` (public, firewall-clean)  
**Authorization:** `HN 2026-12-27` · **Protocol sealed before execution:** `c79fa037a07d2ce6752440e54ed7c402751a3f66`  
**Engine:** `jaxfne==0.5.19` (`JAX_PLATFORMS=cpu`, bit-exact repeat-run `seed=12327`: `max_abs_diff = 0.0`, `max_rel_diff = 0.0`)  
**Receipt:** [`works/fixation-oglo/data/laminar_longterm_habituation_conf_v1.json`](../../../works/fixation-oglo/data/laminar_longterm_habituation_conf_v1.json)  
**Seeds (RETIRED — do not reuse):** `LT_HAB_CONF_SEEDS_8 = [12327..12334]`  
**Design:** `100` continuous non-reset trials (`412.5 s` simulated/run, 4 alternating blocks × 25 trials: `AAAB`/`RRRR`/`BBBA`/`RRRR`, `decouple_surprise_baseline=True`, `tau_surp_base_s=20.0 s` rectified excess, zero oracle flags). Wall time: `43.54 s`, `peak_rss = 8320.8 MB`.

## Summary by Arm (`n = 8` Independent Seeds)

| Arm | Hab. Slope (Hz/trial, mean ± SD) | Struct. − Rand. (Hz) | T8B Hab. Gain Share | T8B S vs R Gain Share | Late/Early Ratio | Stationarity | PFC S Omit − Intact (Hz) |
|---|---:|---:|---:|---:|---:|:---:|---:|
| `Full` | `-0.00340 ± 0.00021` | `+0.0211 ± 0.0030` | `0.715` | `0.720` | `0.941` | PASS | `+0.255 ± 0.013` |
| `C0_FastOnly` | `-0.00057 ± 0.00020` | `-0.0121 ± 0.0046` | `0.149` | `0.315` | `0.997` | PASS | `+0.483 ± 0.016` |
| `C1_NoPlasticity` | `-0.00269 ± 0.00015` | `+0.0192 ± 0.0029` | `0.594` | `0.705` | `0.952` | PASS | `+0.441 ± 0.015` |
| `C2_RandomOnly` | `-0.00337 ± 0.00024` | `0.000` (n/a) | `0.665` | `0.000` (n/a) | `0.939` | PASS | `+0.246 ± 0.015` |

## Pre-Specified Paired `n = 8` Contrasts (Exact $2^8 = 256$ Sign-Flip, Holm-Bonferroni)

| Contrast | Mean Diff | 95% CI | `dz` | `n+` | `p_sf` | `p_sf,Holm` | `MDE_80` | 90% TOST | Outcome |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `H1`: Slope (`Full − C0`) | `-0.00283` | `[-0.00296, -0.00269]` | `-17.71` | `0/8` | `0.0078` | **`0.0391`** | `0.00018` | `0.00293` | **CONFIRMED** (`5.97×` stronger) |
| `H2`: S−R div. (`Full − C0`) | `+0.03314` | `[+0.03144, +0.03485]` | `+16.22` | `8/8` | `0.0078` | **`0.0391`** | `0.00236` | `0.03451` | **CONFIRMED** (sign flip vs `C0`) |
| `H3`: Slope (`Full − C2`) | `-0.00003` | `[-0.00031, +0.00025]` | `-0.08` | `3/8` | `0.8047` | **`0.8047`** | `0.00039` | `0.00025` | **NULL** (drive-driven) |
| `H4`: PFC omit (`Full` vs 0) | `+0.25537` | `[+0.24415, +0.26660]` | `+19.02` | `8/8` | `0.0078` | **`0.0391`** | `0.01552` | `0.26437` | **CONFIRMED** (preserved) |
| `H5`: T8B S−R (`Full − C1`) | `+0.01514` | `[+0.00507, +0.02522]` | `+1.26` | `8/8` | `0.0078` | **`0.0391`** | `0.01393` | `0.02321` | **OPPOSITE SIGN** vs pilot |

## Honest Scientific Interpretation

1. **Slow-tier habituation and stationarity hold over `412.5 s` (`32/32` runs pass):** `Full` increases within-block habituation `5.97×` over `C0_FastOnly` (`H1`) and generates structured-vs-random divergence (`H2`) while remaining tightly stationary (`rate_ratio = 0.941`).
2. **`H3` null preserved verbatim:** `Full` and `C2_RandomOnly` exhibit statistically indistinguishable within-block slopes (`-0.00340` vs `-0.00337 Hz/trial`, `p_sf,Holm = 0.805`, 90% TOST `0.00025 Hz/trial`). In this reduced-rate 7-area model, slow within-block habituation is **drive-driven (`h_hab`) rather than sequence-structure-specific**.
3. **Decoupled surprise baseline (`H4`) restores omission contrast:** rectified excess surprise (`max(0, surp_tr - surp_ema_20s)`) preserves a robust `+0.255 Hz` `PFC S` omit-minus-intact response (`8/8` positive; `p_t,Holm = 1.00e-9`), up from `+0.015 Hz` in the uncoupled pilot.
4. **`H5` direction reversal preserved verbatim:** unlike the uncoupled 60-trial pilot (where `w_slow` dropped `T8B` S-vs-R gain share from `0.774` to `0.395`), the decoupled 100-trial confirmatory protocol yields a small **increase** (`0.705 → 0.720`, `+0.0151`, `p_sf,Holm = 0.0391`). Both `T8B` shares remain below the `0.90` pure amplitude-modulation falsifier (`~28%` compositional share).

## Figures

- `figures/V2_conf_multiblock_snapshots.png` — early, mid, and late 100-trial laminar snapshots (`seed 12327`, `Full`).
- `figures/V3_conf_session_atlas.png` — `412.5 s` continuous rate trajectories, paired `n=8` Cohen's `dz` contrasts, within-block slopes, and `LANSA T8B` gain-share decomposition.
