# Biophysical OED / Inverse MEG–EEG — Mechanistic Diagnosis & Repair of Motor/Cognitive Failure (v1)

**Work:** `works/biophys-oed/` (`S6`)  
**Engine authority:** `jaxfne==0.5.19` (`jax==0.10.2`, CPU)  
**Script:** [`works/biophys-oed/info/diagnose_inverse_bias_and_oed_0519.py`](../../works/biophys-oed/info/diagnose_inverse_bias_and_oed_0519.py)  
**Receipt:** [`works/biophys-oed/data/biophys_oed_inverse_bias_diagnosis_v1.json`](../../works/biophys-oed/data/biophys_oed_inverse_bias_diagnosis_v1.json)  
**Test:** [`tests/test_biophys_oed_inverse_bias.py`](../../tests/test_biophys_oed_inverse_bias.py)  
**Status:** `OBSERVED` (`passed=true`, `all_finite=true`, `elapsed=262.66 s`, repeat-run `max_rel_diff=0.000000`, `empirical_omission_data_accessed=false`, `empirical_human_or_macaque_data_accessed=false`)

## 1. Question & Scope

Under `jaxfne==0.5.19` at `10 dB` sensor SNR (`works/biophys-oed/data/biophys_oed_0519_10seed_reproducibility.json`), the canonical passive inverse solver (`jomission/integrated/inverse_meg_eeg_spiking.py`, left unmodified for backward parity) achieved `lm_e_r2 = +0.8257` on `sensory`, but failed on `motor` (`-1.3872`) and `cognitive` (`-0.8090`), with `g_sst_scale` frequently pinned at its `2.50` upper bound.

We tested whether the failure originates from (a) structural non-identifiability / optimizer trapping, (b) nonlinear feature noise bias in `_extract_feature_vector` (rectified `|meg|` and un-debiased quadratic `log1p(sum(|rfft|^2))` PSD bins), or (c) single-condition passive under-constraint, via a `2×2` common-random-numbers (CRN) factorial `{Passive, OED} × {Raw, LinearUnbiased}` across disjoint seeds `[1001..1010]` (blocking `_FORBIDDEN_RANGES`, `_FORBIDDEN_C3_RANGES`, and `[12127..12534]`).

The replacement operator `extract_unbiased_linear_features` maps `(meg_t, eeg_t)` linearly to 20 temporal-window signed contrasts per modality: `(mean(x[:, :8]) - mean(x[:, 8:]))` scaled to pT (MEG) and µV (EEG). Exact linearity passed numerically (`a=1.73`, `b=-0.61`, `max_abs_err = 8.94e-08 < 1e-5`).

## 2. Arm 1 — Noiseless Identifiability Control (`SNR = ∞`)

All 4 cells and all 3 domains recover the true parameters from the neutral start `theta = (1, 1, 1, 1)` with zero bound hits:

| Domain | Cell | `lm_e_r2` | `lm_pv_r2` | `lm_sst_r2` | `mac_lfp_r2` | `theta_rel_err` | `g_sst>=2.49` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `sensory` | `Passive_Raw` / `OED_Raw` / `Passive_Lin` / `OED_Lin` | `+1.00000` | `+1.00000` | `+1.00000` | `+1.00000` | `0.00002–0.00033` | `0/4` |
| `motor` | `Passive_Raw` / `OED_Raw` / `Passive_Lin` / `OED_Lin` | `+0.99958–+1.00000` | `+1.00000` | `+0.99997–+1.00000` | `+0.99995–+1.00000` | `0.00013–0.00334` | `0/4` |
| `cognitive` | `Passive_Raw` / `OED_Raw` / `Passive_Lin` / `OED_Lin` | `+1.00000` | `+1.00000` | `+0.99999–+1.00000` | `+0.99997–+1.00000` | `0.00004–0.00115` | `0/4` |

Structural non-identifiability and local-minimum trapping are ruled out in the noiseless regime.

## 3. Arm 2 — Feature-Bias Decomposition at `10 dB` (`n = 10`)

The dominant finite-SNR bias is **un-debiased quadratic `raw.eeg_psd`**, not rectified `raw.meg_wins`:

| Domain | `raw.meg_wins` (`|meg|`) | `raw.meg_psd` | `raw.eeg_wins` (linear) | **`raw.eeg_psd` (quadratic)** | `lin.meg_contrast` | `lin.eeg_contrast` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sensory` | `+0.00187` (`+5.95%`) | `-0.00176` (`-8.34%`) | `+0.00305` (`+0.87%`) | **`+0.18660` (`+12.04%`)** | `-0.00030` (`-2.71%`) | `+0.00305` (`+0.87%`) |
| `motor` | `+0.00249` (`+3.16%`) | `-0.00103` (`-5.54%`) | `+0.01169` (`+1.23%`) | **`+0.78340` (`+75.66%`)** | `+0.00020` (`+0.67%`) | `+0.01169` (`+1.23%`) |
| `cognitive` | `+0.00300` (`+3.39%`) | `-0.00123` (`-3.92%`) | `-0.00395` (`-0.37%`) | **`+0.78755` (`+58.34%`)** | `+0.00011` (`+0.32%`) | `-0.00395` (`-0.37%`) |

Elementwise peak mean bias in `raw.eeg_psd` reaches `2.14353` (`motor`) and `2.19990` (`cognitive`), versus `0.64679` (`sensory`), directly explaining the domain asymmetry.

## 4. Arm 3 — `2×2` CRN Factorial at `10 dB` (`n = 10`, `n_iter = 35`)

| Domain | Cell | `lm_e_r2` [95% `t_9`-CI] | `r_e` | `offset_e` (Hz) | `scale_e` | `pv_r2` | `sst_r2` | `mac_lfp_r2` | `theta_rel_err` | `g_sst>=2.49` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sensory` | `Passive_Raw` | `+0.8255` [`+0.7571, +0.8939`] | `+0.9929` | `-0.619` | `1.119` | `+0.9876` | `+0.9853` | `+0.8719` | `0.1681` | `0/10` |
| `sensory` | `OED_Raw` | `+0.8754` [`+0.8342, +0.9167`] | `+0.9954` | `-0.556` | `1.179` | `+0.9804` | `+0.9822` | `+0.9056` | `0.1756` | `0/10` |
| `sensory` | `Passive_LinearUnbiased` | `+0.8634` [`+0.7480, +0.9789`] | `+0.9913` | `+0.018` | `1.001` | `+0.9984` | `+0.9846` | `+0.8069` | `0.0835` | `0/10` |
| `sensory` | **`OED_LinearUnbiased`** | **`+0.9611` [`+0.9317, +0.9906`]** | **`+0.9977`** | **`+0.042`** | **`1.001`** | **`+0.9994`** | **`+0.9973`** | **`+0.9644`** | **`0.0470`** | **`0/10`** |
| `motor` | `Passive_Raw` | `-1.4684` [`-1.5088, -1.4281`] | `+0.8439` | `-2.122` | `0.829` | `+0.8671` | `+0.8368` | `+0.6134` | `0.8012` | `10/10` |
| `motor` | `OED_Raw` | `-0.9755` [`-1.0676, -0.8835`] | `+0.8951` | `-1.914` | `0.855` | `+0.9176` | `+0.9128` | `+0.8876` | `0.5250` | `1/10` |
| `motor` | `Passive_LinearUnbiased` | `+0.3827` [`-0.1492, +0.9146`] | `+0.9653` | `+0.276` | `0.991` | `+0.9721` | `+0.8266` | `-0.0615` | `0.1843` | `0/10` |
| `motor` | **`OED_LinearUnbiased`** | **`+0.8956` [`+0.8093, +0.9820`]** | **`+0.9932`** | **`-0.087`** | **`0.999`** | **`+0.9988`** | **`+0.9950`** | **`+0.9865`** | **`0.0523`** | **`0/10`** |
| `cognitive` | `Passive_Raw` | `-0.8132` [`-0.8617, -0.7647`] | `+0.9304` | `-2.622` | `1.140` | `+0.8760` | `+0.5285` | `-0.0835` | `0.8313` | `9/10` |
| `cognitive` | `OED_Raw` | `-0.6513` [`-0.7527, -0.5499`] | `+0.9313` | `-2.522` | `1.046` | `+0.9222` | `+0.5772` | `+0.1298` | `0.6475` | `0/10` |
| `cognitive` | `Passive_LinearUnbiased` | `+0.7423` [`+0.3828, +1.1018`] | `+0.9823` | `-0.514` | `0.976` | `+0.9833` | `+0.8850` | `+0.7634` | `0.1342` | `0/10` |
| `cognitive` | **`OED_LinearUnbiased`** | **`+0.9790` [`+0.9501, +1.0079`]** | **`+0.9978`** | **`-0.121`** | **`0.983`** | **`+0.9982`** | **`+0.9953`** | **`+0.9896`** | **`0.0277`** | **`0/10`** |

Kirchhoff residual remained `0.0e+00 nA` in every cell and domain. Notice that the `t_9` upper CI on `cognitive` `OED_LinearUnbiased` (`+1.0079`) and `Passive_LinearUnbiased` (`+1.1018`) exceeds `1.0` solely because the symmetric Gaussian `t`-interval ignores the `R^2 <= 1` ceiling.

### Paired CRN Contrasts (`lm_e_r2`, exact `2^10 = 1,024` two-sided sign-flip + Holm across 3 domains)

| Contrast | `sensory` (diff, `n+`, `p_sf`, `p_holm`) | `motor` (diff, `n+`, `p_sf`, `p_holm`) | `cognitive` (diff, `n+`, `p_sf`, `p_holm`) |
| --- | --- | --- | --- |
| `LinearUnbiased − Raw` (Passive) | `+0.0379` (`7/10`, `0.57031`, `0.57031`) | **`+1.8511` (`10/10`, `0.00195`, `0.00586`)** | **`+1.5555` (`10/10`, `0.00195`, `0.00586`)** |
| `LinearUnbiased − Raw` (OED) | **`+0.0857` (`10/10`, `0.00195`, `0.00586`)** | **`+1.8712` (`10/10`, `0.00195`, `0.00586`)** | **`+1.6303` (`10/10`, `0.00195`, `0.00586`)** |
| `OED − Passive` (Raw) | `+0.0499` (`6/10`, `0.13867`, `0.13867`) | **`+0.4929` (`10/10`, `0.00195`, `0.00586`)** | `+0.1619` (`8/10`, `0.02539`, `0.05078`) |
| `OED − Passive` (LinearUnbiased) | `+0.0977` (`8/10`, `0.07031`, `0.08984`) | `+0.5129` (`8/10`, `0.04492`, `0.08984`) | `+0.2367` (`8/10`, `0.02148`, `0.06445`) |
| `Interaction (OED × LinearUnbiased)` | `+0.0478` (`4/10`, `0.45703`, `1.00000`) | `+0.0200` (`4/10`, `0.93555`, `1.00000`) | `+0.0748` (`5/10`, `0.71680`, `1.00000`) |

### Fisher Information (`jax.jacfwd`) Tradeoff

All 4 cells have full `rank = 4`. Discarding PSD features lowers local noiseless `log_det_fim` slightly (`Passive_LinearUnbiased − Passive_Raw`: `-2.857` sensory, `-2.542` motor, `-0.730` cognitive), while OED raises `log_det_fim` sharply under both operators (`+6.604` sensory, `+6.044` motor, `+6.002` cognitive for `OED_LinearUnbiased − Passive_LinearUnbiased`). This quantifies a classic **bias–variance tradeoff**: `Raw`'s quadratic PSD increases noiseless Fisher curvature but introduces catastrophic positive noise-floor bias under finite SNR.

## 5. Arm 4 — SNR Sweep (`seed = 1001`)

| Domain | SNR | `Passive_Raw` | `OED_Raw` | `Passive_LinearUnbiased` | `OED_LinearUnbiased` |
| --- | :---: | ---: | ---: | ---: | ---: |
| `motor` | `∞ dB` | `+1.000` (0) | `+1.000` (0) | `+1.000` (0) | `+1.000` (0) |
| `motor` | `20 dB` | `+0.521` (0) | `+0.772` (0) | `+0.832` (0) | **`+0.978` (0)** |
| `motor` | `10 dB` | `-1.396` (1) | `-1.117` (1) | `+0.173` (0) | **`+0.821` (0)** |
| `motor` | `5 dB` | `-1.505` (1) | `-1.154` (1) | `-0.447` (0) | **`+0.555` (0)** |
| `cognitive` | `∞ dB` | `+1.000` (0) | `+1.000` (0) | `+1.000` (0) | `+1.000` (0) |
| `cognitive` | `20 dB` | `-0.105` (0) | `+0.733` (0) | `+0.997` (0) | **`+0.999` (0)** |
| `cognitive` | `10 dB` | `-0.877` (1) | `-0.661` (0) | `+0.973` (0) | **`+0.992` (0)** |
| `cognitive` | `5 dB` | `-0.926` (1) | `-0.818` (1) | `-0.803` (0) | **`+0.967` (0)** |

Parentheses show `g_sst >= 2.49` bound hit (`0` or `1`). Note: `snr_sweep_seed1001` uses a separate noise stream offset (`seed + 999 + 31 * domain_idx`) from `factorial_10db` (`seed + 31 * domain_idx`).

## 6. Reproducibility & Scientific Limits

- **Backward parity preserved:** `jomission/integrated/inverse_meg_eeg_spiking.py` is unmodified.
- **Repeat-run determinism:** `seed=1001`, `motor`, `OED_LinearUnbiased` reproduced with `max_rel_diff = 0.000000` (limit `<= 0.01`).
- **Scope limits:** All data are synthetic forward-inverse benchmarks under matched head/circuit dynamics (`empirical_human_or_macaque_data_accessed = false`). Under `LinearUnbiased`, `OED − Passive` improves `lm_e_r2` on `8/10` seeds in every domain (`p_holm = 0.06445–0.08984`), which is nominally suggestive but not Holm-significant at `n = 10` (and `Passive_LinearUnbiased` still shows negative `mac_lfp_r2 = -0.0615` on `motor` without OED). Debiased PSD subtraction (subtracting known white-noise floor `σ^2`) is an alternative future test if spectral-band information is needed alongside linear temporal contrasts.
- **Holds preserved:** Prospective confirmation and empirical macaque LFP–spiking validation remain pending; no omission data were accessed.
