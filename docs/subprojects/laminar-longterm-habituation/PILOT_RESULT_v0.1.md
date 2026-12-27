# Pilot Result: `laminar-longterm-habituation` (v0.1, Dev Seeds Only)

**Status:** `PILOT_EXECUTED` (public, firewall-clean; confirmatory `LT_HAB_CONF_SEEDS_8 = [12327..12334]` remain **`LOCKED_UNEXECUTED`**)  
**Engine:** `jaxfne==0.5.19` (`JAX_PLATFORMS=cpu`, bit-exact repeat-run `max_rel_diff = 0.0`)  
**Receipt:** [`works/fixation-oglo/data/laminar_longterm_habituation_pilot_v1.json`](../../../works/fixation-oglo/data/laminar_longterm_habituation_pilot_v1.json)  
**Code:** [`jomission/fixation_oglo/longterm_habituation.py`](../../../jomission/fixation_oglo/longterm_habituation.py)  
**Tests:** [`tests/test_laminar_longterm_habituation.py`](../../../tests/test_laminar_longterm_habituation.py) (`4 passed`)  
**Design:** 20-trial smoke (`82.9 s` sim, `0.61 s` wall) followed by 60-trial (`247.7 s` continuous, `530 ms` discretized stim / `500 ms` delay, 4 alternating blocks × 15 trials: `AAAB`/`RRRR`/`BBBA`/`RRRR`, zero state resets, zero oracle flags) across dev seeds `[12301, 12302, 12303]`. Total pilot wall time: `11.98 s` (`peak_rss = 861.5 MB`).

## Summary by Arm (`n = 3` Dev Seeds)

| Arm | Hab. Slope (Hz/trial, mean ± SD) | Struct. − Rand. (Hz) | T8B Hab. Gain Share | T8B S vs R Gain Share | Late/Early Rate Ratio | Stationarity | PFC S Omit − Intact (Hz) |
|---|---:|---:|---:|---:|---:|:---:|---:|
| `Full` | `-0.00879 ± 0.00061` | `+0.0196 ± 0.0032` | `0.727` | `0.395` | `0.946` | PASS | `+0.015` |
| `C0_FastOnly` | `-0.00207 ± 0.00086` | `-0.0128 ± 0.0056` | `0.194` | `0.222` | `0.998` | PASS | `+0.473` |
| `C1_NoPlasticity` | `-0.00639 ± 0.00069` | `+0.0348 ± 0.0041` | `0.556` | `0.774` | `0.953` | PASS | `+0.424` |
| `C2_RandomOnly` | `-0.00809 ± 0.00097` | `0.000` (n/a) | `0.681` | `0.000` (n/a) | `0.937` | PASS | `-0.034` |

## Falsifiers & Honest Negative/Diagnostic Findings

- **`stationarity_all_pass = True`:** all 12 continuous 60-trial runs stay finite, weight-bounded (`w_slow in [0, 1.0]`), and tightly inside `[0.2, 2.0]` baseline rate ratio (`0.937–0.998`).
- **`c0_eliminates_slow_hab = True`:** freezing slow tiers (`C0_FastOnly`) reduces within-block habituation slope by `4.25×` (`-0.00879` → `-0.00207 Hz/trial`).
- **`t8b_hab_amplitude_modulation_gt_090 = False` & `t8b_sr_amplitude_modulation_gt_090 = False`:** slow habituation in `Full` is `72.7%` gain / `27.3%` compositional. Adding slow predictive plasticity `w_slow` lowers structured-vs-random gain share from `77.4%` (`C1_NoPlasticity`) to `39.5%` (`60.5%` compositional) and reverses the `C0_FastOnly` sign (`-0.0128` → `+0.0196 Hz`).
- **Diagnostic caveat (`C2_RandomOnly`):** the continuous random-only control shows a similar within-block slope (`-0.00809 Hz/trial`) to `Full` (`-0.00879 Hz/trial`), indicating that the slow within-block slope in this pilot is dominated by drive-driven habituation (`h_hab`) rather than sequence-structure-specific habituation.
- **Diagnostic caveat (`PFC S` omission contrast):** enabling `w_slow` reduces the raw `PFC S` omit-minus-intact firing-rate difference from `+0.473 Hz` (`C0_FastOnly`) and `+0.424 Hz` (`C1_NoPlasticity`) to `+0.015 Hz` (`Full`), because ongoing transition-surprise drive elevates intact-trial firing in higher areas. Preserved verbatim without retuning.
- **Determinism:** repeat-run `seed=12301` (`Full`) matched bit-for-bit (`max_abs_diff = 0.0`, `max_rel_diff = 0.0`).

## Figures (`V0`–`V3`)

- `figures/V0_timescale_schematic.png` — four nested timescale tiers (`0.95 s`, `2.4 s`, `25 s`, `60 s / 120 s`).
- `figures/V1_initial_1s_laminar.png` — initial 1 s laminar onset (`500 ms` fixation → `p1` onset).
- `figures/V2_multiblock_snapshots.png` — early, mid, and late multi-block laminar snapshots (zero resets).
- `figures/V3_continuous_session_atlas.png` — continuous rate trajectories, slow states (`h_hab`, `w_slow`), habituation slopes, and `LANSA T8B` gain-share decomposition.

## Next (Owner-Gated)

- Decide whether to run the prospective confirmatory battery (`LT_HAB_CONF_SEEDS_8 = [12327..12334]`) at `100` or `200` trials/session and whether to keep `w_slow` surprise-routing decoupled from intact-trial baseline before locking confirmatory parameters.
