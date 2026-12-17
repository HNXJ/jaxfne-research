# SPEC_LANSA_P14_NMDA_KINETICS — Confirmatory `n = 8` Interareal NMDA Kinetics & AMPA-Suppression Mechanism Study

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-17`)  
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

## 4. Observed `n = 8` Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_divergence/lansa_p14_nmda_kinetics_v1.json` after GPU execution and independent referee audit.)*
