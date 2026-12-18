# SPEC_LANSA_P16_IH_RESONANCE — Intrinsic Superficial $I_h$/HCN Subthreshold Theta Resonance & Current-Channel Decomposition of $\Delta_{\mathrm{coh},S}$

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-18`)  
**Programme:** `LANSA` (Follow-up to `LANSA-P14` `b74c457` and `LANSA-P15` `3de739b`)  
**Execution Authority:** `jaxfne==0.5.17` (`/home/hamm/.venvs/jomission0517gpu`, `envbind` digest `c0a211045f9587e5f55e6c69542c14a976d650482286310f01ddde72547e508f`), single 5,000-neuron macaque `V1` column, finite LSA `O1_LSA_excl0.030`, `JAX_DEFAULT_MATMUL_PRECISION=highest`.  
**Memory Safety Contract:** Subprocess-per-seed isolation routed strictly through `/home/hamm/.cache/claude-tmp/gpu_queue_run.py` (`~/.claude/suite.lock` + `MemAvailable >= 60 GiB` + `systemd-run --user --scope -p MemoryHigh=10G -p MemoryMax=12G -p MemorySwapMax=0`, checkpoints in `~/.cache/claude-tmp/jomission_p16/seed_<S>.json`).  
**Scope & Firewall:** Zero imposed theta input; zero adaptive retuning across seeds; never touch `manifests/sealed_artifacts.json`, `paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`, `seed 2026`, or `origin/main`.

---

## 1. Scientific Question & OCMA Analytical Derivation (`(+1,-1)` + `(+1,+1)` EMS)

`LANSA-P11`–`P15` established under Theorem P13-M1 ($\Delta_{\theta-\alpha\beta} = \Delta_0 + \Delta_{\mathrm{coh},S} - \Delta_{\mathrm{coh},D}$) that single-cell self-power ($\Delta_0 > 0$) and deep coherence ($-\Delta_{\mathrm{coh},D} > 0$) already favor superficial $\theta > \alpha\beta$ inversion, whereas superficial cross-cell coherence ($\Delta_{\mathrm{coh},S} \in [-0.175, -0.078]$) is the universal opposing bottleneck. Neither local slow NMDA/spike-adaptation (`P11`) nor interareal `V4_D_E -> V1_S_SST` NMDA kinetics (`P14`, `n = 8`) resolved $\Delta_{\mathrm{coh},S} < 0$.

In JaxFNE's `AdEx` model, baseline `E` neurons (`C = 200 pF, gL = 10 nS, a = 4 nS, tauw = 500 ms`) have an overdamped subthreshold impedance peak at `1.55 Hz` ($Q = 1.37$, delta band). By contrast, primate L2/3 pyramidal neurons express prominent HCN/$I_h$ channels generating subthreshold theta resonance (`4–8 Hz`, Kalmbach et al. 2018; Moradi Chameh et al. 2021). Exact linearized AdEx impedance analysis:

$$Z(\omega) = \frac{1 + i\omega\tau_w}{(g_L + a - C_m\tau_w\omega^2) + i\omega(C_m + g_L\tau_w)}$$

identifies a physiologically admissible subthreshold theta-resonant regime for superficial `S_E` neurons (`gL = 10 nS, a = 12 nS, tauw = 80 ms`: $f_{\mathrm{pk}} = 5.43\text{ Hz}$, $Q = 1.865$, $R_{\mathrm{in}} = 45.5\text{ M}\Omega$, $\theta/\alpha\beta = +5.68\text{ dB}$) paired with an **exact DC-input-resistance-matched non-resonant control** (`gL = 22 nS, a = 0 nS, tauw = 500 ms`: identical $R_{\mathrm{in}} = 45.5\text{ M}\Omega$, $f_{\mathrm{pk}} = 0.50\text{ Hz}$, $Q = 1.000$):

| Arm (on `S_E` / `S_SST`, homeostatically rate-matched) | `S_E` `(gL, a, tauw)` | `S_SST -> S_E` | $R_{\mathrm{in}}$ (M$\Omega$) | $f_{\mathrm{pk}}$ (Hz) | $Q$ | Mechanistic Role |
|---|---|---:|---:|---:|---:|---|
| `R0_Baseline` | `(10, 4, 500)` | `1.0×` | `71.4` | `1.55` | `1.37` | Baseline single-column `V1` |
| `R1_Sup_Ih_Theta` | `(10, 12, 80)` | `1.0×` | `45.5` | **`5.43`** | **`1.87`** | Primate L2/3 subthreshold $I_h$ theta resonance |
| `R2_Sup_LeakControl` | `(22, 0, 500)` | `1.0×` | **`45.5`** | `0.50` | `1.00` | Exact DC-resistance-matched non-resonant control |
| `R3_Sup_Ih_Plus_SST` | `(10, 12, 80)` | `1.5×` | `45.5` | `5.43` | `1.87` | $I_h$ resonance + dendritic `S_SST` $\alpha/\beta$ damping |

---

## 2. Frozen Protocol, Current-Channel Attribution & Decision Rules

- **Seeds:** `n = 5` paired development seeds `[1001, 1002, 1003, 1004, 1005]` (`df = 4`, $t_{0.975,4} = 2.77645$).
- **Primary Observables:**
  1. Theorem P13-M1 exact decomposition ($\Delta_0$, $\Delta_{\mathrm{coh},S}$, $-\Delta_{\mathrm{coh},D}$, net $\Delta_{\theta-\alpha\beta}$, max closure error `< 1e-12`).
  2. **Exact 5-component synaptic current-channel attribution** (`AMPA_local`, `AMPA_S2D`, `PV`, `SST_VIP`, `cross_component`) in **superficial $\theta$ (`4–8 Hz`)** and **superficial $\alpha/\beta$ (`10–30 Hz`)** separately — directly identifying which current channel drives $\Delta_{\mathrm{coh},S} < 0$.
  3. Full spectrolaminar map metrics: `r_th`, `r_ab`, `r_gm40`, `ssim_100`, plus all 12 population firing rates.
- **Pre-Specified Paired Contrasts (`df = 4`, 95% $t$-CI, Cohen's $d_z$):**
  - `C1_Ih_vs_Base` (`R1 - R0`): Total effect of superficial $I_h$ theta resonance.
  - `C2_Ih_vs_Leak` (`R1 - R2`): **Pure bandpass resonance** above matched DC input resistance.
  - `C3_SST_Synergy` (`R3 - R1`): Incremental effect of `1.5×` `S_SST -> S_E` dendritic inhibition.
  - `C4_Joint_vs_Base` (`R3 - R0`): Joint $I_h$ + `S_SST` effect.
- **Frozen Verdict Rule:**
  - `IH_RESONANCE_CONFIRMED`: `C1` and `C2` 95% CIs on `delta_th_minus_ab_log10` strictly > 0.
  - `LEAK_CONFOUND_ONLY`: `C1` > 0 but `C2` spans 0 or < 0.
  - `JOINT_IH_SST_SUPPORTED`: `C4` > 0 while `C1` spans 0.
  - `NULL_OR_INCONCLUSIVE`: Otherwise.

---

## 3. Outputs & Verification
- Script: `scripts/run_lansa_p16_ih_resonance.py`
- Tests: `tests/test_lansa_p16_ih_resonance.py`
- Receipt: `results/lansa_divergence/lansa_p16_ih_resonance_v1.json`
- Figure: `results/lansa_divergence/fig_lansa_p16_ih_resonance.png`

---

## 4. Observed `n = 5` Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_divergence/lansa_p16_ih_resonance_v1.json` after GPU execution and independent referee audit.)*
