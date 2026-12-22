# Fixation-OGLO Stage 4 — Final Blind Developmental Qualification Synthesis (v1)

- **Spec:** `docs/programme/SPEC_FIXATION_OGLO_STAGE4_DEV_QUAL_V1.md` (sealed at `29022e6f`)
- **Receipt:** `results/fixation_oglo/fixation_oglo_stage4_dev_qual_v1.json` (`673.1 s` via `suite_lock.py`, `OGLO_DEV_SEEDS_8 = [3018..3025]`)
- **Firewall:** `empirical_omission_data_accessed = False`, `oglo_conf_seeds_executed = False`, `seed_2026_executed = False`, `use_is_stim_flag = False`, continuous exponential ITI decay across all dynamical states.
- **Frozen Reference:** `Fixation-GLO` `B8_A` (`2f8b1ac9`) and Stages 0–3 untouched.

---

## 1. Consolidated Prospective-Confirmation Decision

**Verdict: `CONDITIONAL_READY` for single-shot blind confirmation on `OGLO_CONF_SEEDS_8 = [3027..3034]`** (awaiting explicit separate owner authorization; `OGLO_CONF_SEEDS_8` and `/mnt/f/nwb-omission` remain **LOCKED**).

- **Frozen candidate architecture:** `S3_C_RelEnv_DivNormH_Quad` (`S4_A_Ref_S3C` reproduced Stage 3 bit-for-bit across all headline metrics).
- **Primary condition for confirmation spec:** Preserve honest, separate 4-family endpoints (`Temporal`, `Identity`, `Local Oddball`, `Mechanistic Ablations`) — **do not** hide or redefine `p3` (`−0.49 Hz` under dynamic STD), and use the **rate-preserving** static-STD control (`x_std = 0.7517, x_ms = 0.4361` from Stage 3 `S3_D`, `all_pass = True`) rather than single-pass `S4_B` (`x_ms = 0.3504`, which under-drove `V4`/`PFC` and failed admissibility).

---

## 2. Verbatim Stage 4 Results (`OGLO_DEV_SEEDS_8`, `120/120/120/120`)

| Arm | `E(p1–4)` (V1/V4/PFC) | `E(p4)` (V1/V4/PFC) | Admiss. | `gate` (`fx / D / O / sel`) | `O_fx / O_del` PFC (Hz) | `O_ident` PFC (`p2 / p3 / p4 / pooled`) | `LO_V1` (Hz) |
|---|---|---|---|---|---|---|---|
| `S4_A_Ref_S3C` | 5.6 / 4.6 / 9.4 | 6.5 / 5.9 / 12.1 | `PASS` | `0.000 / 0.117 / 0.658 / +0.541` | **`+1.82 / +1.48`** | **`+1.00 / −0.49 / +0.46 / +0.32`** | `+1.70` |
| `S4_B_MatchedStaticSTD` | 4.9 / 1.5 / 3.1 | 4.9 / 1.2 / 2.6 | **`FAIL`** (`V4<2`) | `0.003 / 0.072 / 0.641 / +0.569` | `+0.27 / −0.34` | `+0.37 / +0.05 / −0.08 / +0.11` | `+0.01` |
| `S4_C_Freq_0p75Hz` | 5.6 / 4.6 / 9.5 | 6.5 / 5.9 / 11.9 | `PASS` | `0.000 / 0.008 / 0.431 / +0.422` | `+1.17 / +1.10` | `+0.88 / −0.42 / +0.13 / +0.20` | `+1.70` |
| `S4_D_Freq_1p25Hz` | 5.6 / 4.6 / 9.2 | 6.5 / 5.9 / 11.9 | `PASS` | `0.000 / 0.517 / 0.104 / −0.412` | `+0.32 / −1.23` | `+0.27 / −0.12 / +0.11 / +0.09` | `+1.70` |
| `S4_E_Freq_1p50Hz` | 5.6 / 4.6 / 9.0 | 6.5 / 5.9 / 11.6 | `PASS` | `0.000 / 0.491 / 0.246 / −0.245` | `+0.72 / −0.91` | `+0.50 / −0.44 / +0.18 / +0.08` | `+1.70` |
| `S4_F_AmpMatched_NoPhase` | 5.6 / 4.6 / 9.2 | 6.5 / 5.9 / 11.8 | `PASS` | `0.000 / 0.388 / 0.387 / −0.001` | `+0.45 / −0.28` | `+0.34 / −0.15 / +0.31 / +0.17` | `+1.70` |
| `S4_G_Grid531ms` | 5.5 / 4.3 / 8.9 | 6.3 / 5.6 / 11.4 | `PASS` | `0.000 / 0.195 / 0.546 / +0.352` | **`+1.28 / +0.81`** | **`+0.76 / −0.37 / +0.39 / +0.26`** | `+1.63` |

---

## 3. Core Scientific Findings

### 3.1 Operating-Point-Matched Static STD (`S4_B` vs `S4_A`, Plus Stage 3 `S3_D` Comparison)
- Clamping static `(x_std, x_ms)` to `S4_A`'s exact `p1..p4` active-slot means (`0.7361, 0.3504`) **failed operating-point rate matching**: because spike-driven `x_ms` enters `V1 M → S` nonlinearly, `V4 E(p1–4)` dropped `4.60 → 1.51 Hz` (`−3.09 Hz`, `p_sf = 0.0078`) and `PFC E(p1–4)` dropped `9.35 → 3.10 Hz` (`−6.26 Hz`, `p_sf = 0.0078`), causing `S4_B` to fail `rates_E_in_2_20_hz` (`V4 p4 = 1.24 Hz`).
- **Even under that 3× rate drop**, `p3` `O_ident_PFC` still flipped sign from `−0.49` to **`+0.05 Hz`** (`+0.5428 Hz, p_sf = 0.0156`), and `p3` `log_mag_term` flipped from `−0.272` to **`+0.174`**!
- By contrast, Stage 3 **`S3_D`** (`x_std = 0.7517, x_ms = 0.4361`) preserved physiological rates (`5.7 / 4.0 / 8.2 Hz`, `all_pass = True`) and flipped pooled `O_ident_PFC` from `+0.32` to **`+1.31 Hz`** (`+2.23 / +0.94 / +0.77 Hz`, all positive). Thus adaptation-dependent suppression of `p3` (and overall `O_ident` under `S3_D`) **is confirmed**, while single-pass `x_ms` clamping is documented as insufficient for exact nonlinear rate matching.

### 3.2 Four-Layer `p3` Identity-Selectivity Diagnosis (`S4_A_Ref_S3C`)

| Factor | `p2` (`O_ident = +1.00 Hz`) | **`p3` (`O_ident = −0.49 Hz`)** | `p4` (`O_ident = +0.46 Hz`) |
|---|---|---|---|
| **Basis geometry (`h_norm`)** | `0.835` vs `0.836` | `0.823` vs `0.846` | `0.828` vs `0.856` |
| **Log factorization (`log(m_l2 / c_l2)`)** | **`+0.409` = `+0.036` (mag) + `+0.373` (sharp)** | **`−0.222` = `−0.272` (mag) + `+0.050` (sharp)** | **`+0.160` = `−0.069` (mag) + `+0.229` (sharp)** |
| **Per-channel `(std, dev)`** | `(0.654, 0.071)` vs `(0.363, 0.348)` | `(0.402, 0.288)` vs `(0.406, 0.384)` | `(0.201, 0.637)` vs `(0.449, 0.422)` |
| **Adaptation (`x_std`, `main` vs `ctrl`)** | `0.698` vs `0.735` (`−0.037`) | **`0.689` vs `0.730` (`−0.040`, peak)** | `0.773` vs `0.731` (`+0.042`, unadapted `B`) |
| **Readout (`||W_p||_F` & `err_neg_omit`)** | `1.68` vs `1.32`; `0.593` vs `0.384` | `1.67` vs `1.35`; **`0.377` vs `0.460`** | `1.68` vs `1.34`; `0.656` vs `0.546` |

- **Primary cause of `p3` negativity:** Prediction **magnitude** (`log_mag_term = −0.272` accounts for `>100%` of `log_l2_rat = −0.222`), NOT basis geometry (`Δh_norm = −0.023`), NOT readout collapse (`||W_p||_F` is larger in `main`: `1.67` vs `1.35`), and NOT sharpness (`+0.050`). Peak `x_std` depression at `p3` (`0.689` vs `0.730`) combines with `C3` trace overlap between `A`-repeating `p2` and `B`-terminating `p4` (`main cos(h_p3, h_p4) = 0.698`), producing mixed `(0.402, 0.288)` predictions.

### 3.3 Symmetric Entrainment Sweep & Amplitude-Matched No-Phase Control (All `p_sf = 0.0078`, 8/8 Seeds)
- `0.75 Hz` (`−25%`): `sel = +0.422`, `O_del = +1.10 Hz` (`S4_A − S4_C`: `+0.1184` / `+0.3741 Hz`)
- **`1.00 Hz` (`S4_A`)**: **`sel = +0.541`**, **`O_del = +1.48 Hz`**, **`O_fx = +1.82 Hz`** *(bandpass peak)*
- `1.25 Hz` (`+25%`): `sel = −0.412`, `O_del = −1.23 Hz` (`S4_A − S4_D`: **`+0.9530` / `+2.7133 Hz`**)
- `1.50 Hz` (`+50%`): `sel = −0.245`, `O_del = −0.91 Hz` (`S4_A − S4_E`: **`+0.7859` / `+2.3859 Hz`**)
- **No-phase control (`S4_F`, matched duty `g_duty = 0.3876`, closely matched `amp` & `amp_env`, max diff `0.039 / 0.021`):** `sel = −0.001`, `O_del = −0.28 Hz`, `O_fx = +0.45 Hz` (`S4_A − S4_F`: **`+0.5416` sel / `+1.7603 Hz` `O_del` / `+1.3720 Hz` `O_fx`**, all `p_sf = 0.0078`).

### 3.4 Canonical `531 ms` (`532 / 500 ms`) Grid Robustness (`S4_G`, Zero Retuning)
- Every qualitative signature survives without retuning `f_osc = 1.00 Hz`: `fx = 0.000`, `sel = +0.352`, `O_fx = +1.28 Hz`, `O_del = +0.81 Hz`, `O_ident = +0.76 / −0.37 / +0.39 / +0.26 Hz` (`grid531_O_ident_pooled = −0.0599, p_sf = 0.1797`), `LO_V1 = +1.63 Hz`.

---

## 4. Biophysical Plausibility Qualification (Phenomenological vs Established Biology)

| Component in `S3_C` | Classification | Biological Analogue / Limitation |
|---|---|---|
| **2D damped oscillator `(ox, oy)`** | **Phenomenological macroscopic operator** | Abstractly represents an entrainable subthreshold rhythmic population gate driven by `V4` onset transients (consistent with phase-resetting cortical entrainment), **not** an emergent spiking oscillation generated by the 288-neuron LIF circuit. |
| **Slow envelope `amp_env` (`τ = 4.0 s`)** | **Phenomenological macroscopic operator** | Analogous to slow homeostatic/intrinsic gain adaptation normalizing sensitivity to recent stimulus energy, implemented here as a scalar low-pass filter. |
| **Divisive basis normalization `h_tilde = h / (||h||_2 + 0.25)`** | **Phenomenological algebraic operator with strong biological analogue** | Mirrors canonical cortical shunting divisive normalization (Carandini & Heeger, 2012), though implemented algebraically on the trace vector rather than via explicit shunting inhibitory interneurons. |
| **Dynamic STD (`x_std`, `x_ms`) & quadratic `err_neg`** | **Established biophysical mechanism / threshold analogue** | Presynaptic vesicle depletion/recovery and supralinear firing-rate transfer (`f-I` convexity) are standard cortical mechanisms; exact parameters remain uncalibrated to empirical omission data. |
