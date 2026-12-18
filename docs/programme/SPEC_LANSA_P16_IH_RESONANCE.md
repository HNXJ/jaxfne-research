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

## 4. Observed `n = 5` Results (`COMPLETED`, `verdict = NULL_OR_INCONCLUSIVE`)

- **Receipt:** `results/lansa_divergence/lansa_p16_ih_resonance_v1.json`
- **Figure:** `results/lansa_divergence/fig_lansa_p16_ih_resonance.png`
- **Provenance:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), `n = 5` paired seeds `[1001..1005]`, `max_closure_err = 1.39e-16`, `max_kcl_err = 1.18e-16`, `max_peak_rss_mib = 5905.7 MiB` (isolated `gpu_queue_run.py` subprocesses).

### Arm Summary (`n = 5`, mean ± SD)

| Arm | $\Delta_{\theta-\alpha\beta}$ | $\Delta_0$ | $\Delta_{\mathrm{coh},S}$ | $-\Delta_{\mathrm{coh},D}$ | $r_\theta$ | $r_{\gamma 40}$ | $\mathrm{SSIM}_{100}$ | `S_E` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_Baseline` | `+0.0394 ± 0.1061` | `+0.0165 ± 0.0179` | `-0.0439 ± 0.0714` | `+0.0668 ± 0.0525` | `+0.864 ± 0.036` | `+0.434 ± 0.113` | `0.367 ± 0.037` | `1.77` |
| `R1_Sup_Ih_Theta` | `-0.0438 ± 0.0809` | `+0.0077 ± 0.0108` | `-0.1673 ± 0.0534` | `+0.1158 ± 0.1050` | `+0.834 ± 0.044` | `+0.365 ± 0.142` | `0.343 ± 0.049` | `1.86` |
| `R2_Sup_LeakControl` | `+0.0484 ± 0.0953` | `+0.0196 ± 0.0225` | `-0.0852 ± 0.1066` | `+0.1140 ± 0.1098` | `+0.922 ± 0.027` | `+0.397 ± 0.170` | `0.341 ± 0.066` | `1.80` |
| `R3_Sup_Ih_Plus_SST` | `+0.1267 ± 0.1245` | `+0.0300 ± 0.0193` | `-0.0916 ± 0.0750` | `+0.1883 ± 0.1869` | `+0.883 ± 0.072` | `+0.441 ± 0.123` | `0.355 ± 0.042` | `1.83` |

### Pre-Specified Paired Contrasts (`n = 5`, `df = 4`, 95% $t$-CI)

| Contrast | $\Delta(\Delta_{\theta-\alpha\beta})$ | $\Delta(\Delta_0)$ | $\Delta(\Delta_{\mathrm{coh},S})$ | $\Delta r_\theta$ |
|---|---:|---:|---:|---:|
| `C1_Ih_vs_Base` (`R1 - R0`) | `-0.0832 [-0.2952, +0.1288]` ($d_z=-0.49$) | `-0.0089 [-0.0217, +0.0039]` | **`-0.1234 [-0.2272, -0.0195]`** ($d_z=-1.48$) | `-0.0305 [-0.0887, +0.0276]` |
| `C2_Ih_vs_Leak` (`R1 - R2`) | **`-0.0922 [-0.1576, -0.0268]`** ($d_z=-1.75$) | `-0.0119 [-0.0289, +0.0050]` | `-0.0821 [-0.2167, +0.0525]` | **`-0.0886 [-0.1149, -0.0622]`** ($d_z=-4.17$) |
| `C3_SST_Synergy` (`R3 - R1`) | `+0.1705 [-0.0320, +0.3730]` ($d_z=+1.05$) | **`+0.0223 [+0.0085, +0.0362]`** ($d_z=+2.00$) | `+0.0757 [-0.0742, +0.2256]` | `+0.0489 [-0.0400, +0.1378]` |
| `C4_Joint_vs_Base` (`R3 - R0`) | `+0.0873 [-0.1526, +0.3272]` ($d_z=+0.45$) | **`+0.0134 [+0.0013, +0.0256]`** ($d_z=+1.37$) | `-0.0477 [-0.1778, +0.0825]` | `+0.0184 [-0.0835, +0.1204]` |

### Exact 5-Component Superficial Synaptic Current-Channel Attribution (`R0_Baseline`, mean fraction of band power)

| Band | `AMPA_local` | `AMPA_S2D` | `PV` | `SST_VIP` | `cross_component` |
|---|---:|---:|---:|---:|---:|
| Superficial $\theta$ (`4–8 Hz`) | `+0.0095` | `+0.0003` | `+0.2045` | `+0.4186` | **`+0.3671`** (constructive) |
| Superficial $\alpha/\beta$ (`10–30 Hz`) | `+0.0785` | `+0.0004` | `+0.7650` | `+0.8842` | **`-0.7282`** (destructive) |

### Mechanistic Interpretation
1. **Standalone superficial $I_h$/HCN subthreshold theta resonance is falsified:** Relative to the exact DC-resistance-matched non-resonant control (`R2`), `R1_Sup_Ih_Theta` significantly *degrades* both net $\Delta_{\theta-\alpha\beta}$ (`-0.0922`, $d_z = -1.75$) and $r_\theta$ (`-0.0886`, $d_z = -4.17$), and significantly degrades $\Delta_{\mathrm{coh},S}$ relative to `R0` (`-0.1234`, $d_z = -1.48$).
2. **Inhibitory current-channel dominance explains why:** Exact 5-component attribution shows superficial $\theta$ and $\alpha/\beta$ LFP power are overwhelmingly governed by `SST_VIP` and `PV` synaptic currents and their cross-component interference (`+36.7%` constructive in $\theta$ vs `-72.8%` destructive in $\alpha/\beta$), while `AMPA_local` accounts for `< 1%` of $\theta$ power. Enhancing `S_SST -> S_E` (`1.5×`, `R3`) significantly elevates single-cell self-power inversion $\Delta_0$ (`+0.0223` vs `R1`, $d_z = +2.00$; `+0.0134` vs `R0`, $d_z = +1.37$), though net $\Delta_{\theta-\alpha\beta}$ CIs span zero at `n = 5` (`NULL_OR_INCONCLUSIVE`).
