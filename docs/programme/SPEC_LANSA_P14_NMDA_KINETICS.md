# SPEC_LANSA_P14_NMDA_KINETICS — Confirmatory `n = 8` Interareal NMDA Kinetics & AMPA-Suppression Mechanism Study

**Status:** CLOSED (`NULL_OR_INCONCLUSIVE`, `n = 8`, `origin/dev @ b74c457`; sealed pre-execution `6ea9e6b`)  
**Programme:** `LANSA` (Follow-up to `LANSA-P13` `origin/dev @ 0e8fc61`)  
**Execution Authority:** `jaxfne==0.5.17` (`/home/hamm/.venvs/jomission0517gpu`, `envbind` digest `c0a211045f9587e5f55e6c69542c14a976d650482286310f01ddde72547e508f`), 2-area (`V1 <-> V4`, 10,000 neurons, `D_rt = 30 ms`), finite LSA `O1_LSA_excl0.030`, `JAX_DEFAULT_MATMUL_PRECISION=highest`.  
**Memory Safety Contract:** Subprocess-per-seed isolation (`--seed <S>` checkpoints to `~/.cache/claude-tmp/jomission_p14/seed_<S>.json` and exits to return 100% of JAX/XLA/numpy memory to the OS; peak RSS logged per seed; abort if system available RAM `< 25 GiB`).  
**Scope & Firewall:** Zero prescribed theta input; zero adaptive retuning across arms/seeds; never touch `manifests/sealed_artifacts.json`, `paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`, `seed 2026`, or `origin/main`.

---

## 1. Motivation & OCMA Analytical Prediction (`(+1,-1)` + `(+1,+1)` EMS)

In `LANSA-P13` (`n = 3, df = 2`), switching `V4_D_E -> V1_S_SST` feedback from `50/50 AMPA 2ms + NMDA 50ms` (`K0`) to charge-conserving `100% NMDA 100ms` (`K1`) significantly increased net $\Delta_{\theta-\alpha\beta}$ (`main_K = +0.0496 [+0.0169, +0.0824]`, $d_z = +3.77$) and $\Gamma$ (`+0.1252 [+0.0839, +0.1666]`, $d_z = +7.53$), with `F10_K1_R0` reaching $\Delta_{\theta-\alpha\beta} = +0.0891 \pm 0.0634$ (approaching empirical `PROTO = +0.1018`) by collapsing superficial $\alpha/\beta$ covariance bias $\Delta_{\mathrm{coh},S}$ (`-0.1752 -> -0.0456`). However, `P13` closed `INCONCLUSIVE` under its frozen rule because `df = 2` ($t_{0.975,2} = 4.303$) left $\Delta_{\mathrm{coh},S}$ CI wide (`[-0.0544, +0.1542]`).

For a charge-conserving (`Q = w * tau = 6.0 nS*ms`) feedback kernel $|H(f)|^2$, comparing band-averaged power at $\theta$ (`4–8 Hz`, center `6 Hz`) versus $\alpha/\beta$ (`10–30 Hz`, center `20 Hz`) yields a sharp analytical discrimination between **AMPA-drive removal** and **slow-time-constant tuning**:

| Arm | `V4_D_E -> V1_S_SST` Synaptic Composition | Exact Charge (`w * tau`) | Analytical $|H(\theta)|^2 / |H(\alpha\beta)|^2$ | Mechanistic Role |
|---|---|---:|---:|---|
| `K0_AMPA50_NMDA50` | `50% AMPA (2 ms, 1.50 nS) + 50% NMDA (50 ms, 0.06 nS)` | `3.0 + 3.0 = 6.0 nS*ms` | `+1.98 dB` | Exact `P12 A3` / `P13 F00` baseline (`parity < 1e-4` on `s1001–s1003`) |
| `K1_NMDA50` | `100% NMDA (50 ms, 0.12 nS)` | `6.0 nS*ms` | `+9.44 dB` (`+7.46 dB` vs `K0`) | **Pure AMPA removal** without slowing NMDA beyond `50 ms` |
| `K2_NMDA100` | `100% NMDA (100 ms, 0.06 nS)` | `6.0 nS*ms` | `+10.19 dB` (`+0.75 dB` vs `K1`) | Exact `P13 F10` confirmatory arm (`n = 8`) |
| `K3_NMDA150` | `100% NMDA (150 ms, 0.04 nS)` | `6.0 nS*ms` | `+10.35 dB` (`+0.16 dB` vs `K2`) | Saturation / over-filtering control |

**Falsifiable Mechanism Discrimination:**
- **H-AMPA (AMPA-removal dominates):** `K1_NMDA50 - K0` captures the majority (`>= 60%`) of the $\Delta_{\mathrm{coh},S}$ and $\Delta_{\theta-\alpha\beta}$ rescue achieved by `K2_NMDA100 - K0`, with `K2` and `K3` saturating cleanly.
- **H-SLOW (100+ ms slow resonance required):** `K1_NMDA50 - K0` is near zero while `K2_NMDA100 - K1_NMDA50` drives the rescue.

---

## 2. Frozen Experimental Protocol & Decision Rules

- **Seeds:** `n = 8` paired development seeds `[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]` (`df = 7`, $t_{0.975,7} = 2.36462$). `seed 2026` strictly untouched.
- **Exact Theorem P13-M1 Closure Check:** $\max |\Delta_{\theta-\alpha\beta} - (\Delta_0 + \Delta_{\mathrm{coh},S} - \Delta_{\mathrm{coh},D})| < 10^{-12}$ across all 32 realizations (`8 seeds × 4 arms`).
- **Exact Baseline Parity Check:** `K0_AMPA50_NMDA50` on seeds `[1001, 1002, 1003]` must match `results/lansa_divergence/lansa_p13_factorial_v1.json` `F00_K0_R0` (`max_abs_err < 1e-4`), and `K2_NMDA100` on `[1001, 1002, 1003]` must match `F10_K1_R0` (`max_abs_err < 1e-4`).
- **Pre-Specified Paired Contrasts (`df = 7`, 95% $t$-CI, Cohen's $d_z$):**
  - `C1 (K2_NMDA100 - K0)`: Confirmatory `n = 8` test of `P13 F10` rescue on `delta_th_minus_ab_log10`, `Delta_coh_S`, `neg_Delta_coh_D`, `Gamma`, `fb_theta_over_ab_db`, `r_gm40`, `ssim_100`.
  - `C2 (K1_NMDA50 - K0)`: Pure AMPA-removal effect.
  - `C3 (K2_NMDA100 - K1_NMDA50)`: Incremental slowing (`50 -> 100 ms`) effect.
  - `C4 (K3_NMDA150 - K2_NMDA100)`: Saturation / over-filtering (`100 -> 150 ms`) test.
- **Frozen Verdict Rule:**
  - `CONFIRMED_AMPA_REMOVAL`: `C1` (`delta_th_minus_ab_log10` and `Delta_coh_S` 95% CIs strictly > 0) AND `C2` (`delta_th_minus_ab_log10` 95% CI strictly > 0).
  - `CONFIRMED_SLOW_NMDA_SPECIFIC`: `C1` (both CIs > 0) AND `C3` (`delta_th_minus_ab_log10` 95% CI strictly > 0) while `C2` spans 0.
  - `PARTIAL_NMDA_RESCUE`: `C1` (`delta_th_minus_ab_log10` 95% CI > 0) but `Delta_coh_S` CI spans 0.
  - `NULL_OR_INCONCLUSIVE`: `C1` (`delta_th_minus_ab_log10` 95% CI) spans 0 or is negative.

---

## 3. Outputs & Verification
- Script: `scripts/run_lansa_p14_nmda_kinetics.py` (supports `--seed <S>` single-seed isolated worker and `--aggregate` / full orchestrator launching isolated subprocesses sequentially).
- Tests: `tests/test_lansa_p14_nmda_kinetics.py`
- Receipt: `results/lansa_divergence/lansa_p14_nmda_kinetics_v1.json`
- Figure: `results/lansa_divergence/fig_lansa_p14_nmda_kinetics.png`

---

## 4. Observed `n = 8` Results (`NULL_OR_INCONCLUSIVE`, `jaxfne==0.5.17`)

- **Receipt:** `results/lansa_divergence/lansa_p14_nmda_kinetics_v1.json` (`fig_lansa_p14_nmda_kinetics.png`, `jaxfne==0.5.17`, `envbind` digest `c0a211045f95`, `seeds = [1001..1008]`, `p13_parity_max_abs_err = 0.0`, `max_theorem_p13_m1_closure_err = 1.94e-16`, `kirchhoff_err = 1.67e-16`, `max_seed_peak_rss_mib = 5769.4 MiB`, `external_theta_drive = false`).
- **Frozen Decision Verdict:** **`NULL_OR_INCONCLUSIVE`** — the `n = 3` apparent lift in `LANSA-P13` (`F10_K1_R0`) did **not** replicate at `n = 8` (`df = 7`).

### 4.1 `n = 8` Per-Arm Summary (`mean` across `[1001..1008]`)

| Arm | Analyt. FB (dB) | Realized FB (dB) | $\Delta_0$ | $\Delta_{\mathrm{coh},S}$ | $-\Delta_{\mathrm{coh},D}$ | Net $\Delta_{\theta-\alpha\beta}$ (± SEM) | $\Gamma$ | `r_gm40` | `ssim_100` | `V1_S_E` / `V1_S_SST` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K0_AMPA50_NMDA50` | `+2.02` | `-2.64` | `+0.0204` | `-0.1368` | `+0.1330` | `+0.0167 ± 0.0200` | `1.000` | `0.338` | `0.337` | `1.59 / 5.87` |
| `K1_NMDA50` | `+8.60` | `+6.00` | `+0.0116` | `-0.1214` | `+0.0669` | `-0.0429 ± 0.0442` | `0.919` | `0.370` | `0.344` | `1.60 / 5.72` |
| `K2_NMDA100` | `+9.40` | `+8.45` | `+0.0137` | `-0.1134` | `+0.0603` | `-0.0394 ± 0.0662` | `0.944` | `0.329` | `0.324` | `1.60 / 5.71` |
| `K3_NMDA150` | `+9.58` | `+9.52` | `+0.0111` | `-0.1698` | `+0.1386` | `-0.0201 ± 0.0534` | `0.980` | `0.310` | `0.322` | `1.61 / 5.71` |

### 4.2 Pre-Specified Paired Contrasts (`n = 8`, `df = 7`, 95% $t$-CI, Cohen's $d_z$)

| Contrast | Net $\Delta_{\theta-\alpha\beta}$ (95% CI, $d_z$) | $\Delta_{\mathrm{coh},S}$ (95% CI, $d_z$) | $-\Delta_{\mathrm{coh},D}$ (95% CI, $d_z$) | FB $\theta/\alpha\beta$ dB (95% CI, $d_z$) |
|---|---|---|---|---|
| `C1 (K2 - K0)` | `-0.0561 [-0.2535, +0.1413]` ($-0.24$) | `+0.0234 [-0.1394, +0.1863]` ($+0.12$) | **`-0.0728 [-0.1371, -0.0084]`** ($-0.95$) | **`+11.09 [+9.82, +12.35]`** ($+7.32$) |
| `C2 (K1 - K0)` | `-0.0595 [-0.1816, +0.0626]` ($-0.41$) | `+0.0154 [-0.0787, +0.1095]` ($+0.14$) | `-0.0662 [-0.1389, +0.0066]` ($-0.76$) | **`+8.64 [+6.92, +10.36]`** ($+4.20$) |
| `C3 (K2 - K1)` | `+0.0034 [-0.1932, +0.2001]` ($+0.01$) | `+0.0080 [-0.1151, +0.1311]` ($+0.05$) | `-0.0066 [-0.1093, +0.0961]` ($-0.05$) | **`+2.45 [+1.58, +3.33]`** ($+2.34$) |
| `C4 (K3 - K2)` | `+0.0193 [-0.1987, +0.2374]` ($+0.07$) | `-0.0564 [-0.2048, +0.0919]` ($-0.32$) | `+0.0783 [-0.0393, +0.1960]` ($+0.56$) | **`+1.07 [+0.37, +1.77]`** ($+1.27$) |

### 4.3 Mechanistic Interpretation

- **Feedback filtering succeeded, but laminar inversion did not:** Replacing `50%` AMPA feedback with `100%` NMDA (`50–150 ms`) monotonically increased realized feedback $\theta/\alpha\beta$ selectivity from `-2.64 dB` (`K0`) to `+9.52 dB` (`K3`), matching the analytical curve.
- **Why the `n = 3` signal failed at `n = 8`:** Across `n = 8` seeds, removing fast AMPA feedback (`K1`, `K2`) failed to significantly reduce superficial $\alpha/\beta$ covariance bias ($\Delta_{\mathrm{coh},S}$ CI `[-0.1394, +0.1863]`) while **significantly reducing the favorable deep coherence contribution** ($-\Delta_{\mathrm{coh},D}$ dropped from `+0.1330` to `+0.0603`, `C1 = -0.0728 [-0.1371, -0.0084]`, $d_z = -0.95$). Thus, tuning interareal `V4_D_E -> V1_S_SST` receptor kinetics alone is **insufficient** to produce robust superficial theta-over-alpha/beta inversion.
