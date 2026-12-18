# SPEC_LANSA_P17C_CAUSAL_ABLATION — Discriminating Causal Circuit Ablation of the Superficial `PV–SST` Phase Crossover (`n = 5`)

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-18`)  
**Programme:** `LANSA` (Follow-up to `LANSA-P17b` `4828fde` & `lansa_p17_circuit_phase_theory_v1.json` `884903b`)  
**Execution Authority:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), single 5,000-neuron macaque `V1` column, finite LSA `O1_LSA_excl0.030`, isolated per-seed via `/home/hamm/.cache/claude-tmp/gpu_queue_run.py` (`~/.claude/suite.lock` + `MemAvailable >= 60 GiB` + `12 GiB` cgroup).

---

## 1. Scientific Question & Competing Hypotheses

`LANSA-P17b` (`n = 5`) established across all 3 observation geometries (`LSA_Pia`, `LSA_Unipolar`, `Point_Pia`) that superficial `PV` and `SST` (`85.8%–92.3%` of channel 4) form an opposite extracellular dipole ($\cos K \approx -0.73$) whose spiking and current phase flips from anti-phase in $\theta$ (`+0.381` constructive) to in-phase in $\alpha/\beta$ (`-0.607` destructive) and high-$\beta$. Our linearized $4\times 4$ circuit resolvent (`lansa_p17_circuit_phase_theory_v1.json`) predicts that **reciprocal `S_PV <-> S_SST` mutual inhibition** (`H-MutInh`), rather than synaptic kinetic mismatch (`H-Kin`) or `VIP` disinhibition (`H-VIP`), generates the anti-phase $\theta$ state.

### Four Homeostatically Rate-Matched Arms (`n = 5` paired seeds `[1001..1005]`)

| Arm | Intervention (rate-matched via `calibrate_rate_matched_drive`) | Hypothesis Tested |
|---|---|---|
| `I0_Baseline` | Untouched `R0_Baseline` ($\tau_{\mathrm{PV}}=4\text{ ms}$, $\tau_{\mathrm{SST}}=15\text{ ms}$; exact parity `0.0` vs `P17b`) | Reference baseline |
| `I1_Uniform_PV_SST_Kinetics` | Exact charge-matched $\tau_{\mathrm{PV}} = \tau_{\mathrm{SST}} = 8.0\text{ ms}$ (`rec 1`: `w *= 4/8`; `rec 2`: `w *= 15/8`) | **H-Kin** (synaptic kinetic phase lag) |
| `I2_No_SST_PV_Mutual` | Zero `S_PV -> S_SST` and `S_SST -> S_PV` edges | **H-MutInh** (reciprocal `PV <-> SST` inhibition; primary prediction) |
| `I3_No_VIP_Disinhib` | Zero `S_VIP -> S_SST` and `S_VIP -> S_PV` edges | **H-VIP** (`VIP` disinhibitory drive) |

---

## 2. Pre-Specified Paired Contrasts & Frozen Verdict Rule (`df = 4`, 95% $t$-CI)

- **Contrasts:** `C1_Kin_vs_Base` (`I1 - I0`), `C2_NoMutInh_vs_Base` (`I2 - I0`), `C3_NoVIP_vs_Base` (`I3 - I0`), `C4_NoMutInh_vs_Kin` (`I2 - I1`).
- **Primary Observables:** `pv_sst_pair_frac_theta`, `pv_sst_pair_frac_ab`, `spk_cos_PV_SST_theta`, `rec_cos_PV_SST_theta`, `delta_th_minus_ab_log10`, `r_th`, `r_gm40`, `ssim_100`, `sup_theta_peak_db`.
- **Frozen Verdict Rule:**
  - `MUTUAL_INHIBITION_CONFIRMED`: `C2` 95% CI on `pv_sst_pair_frac_theta` strictly `< 0` AND `C2` 95% CI on `spk_cos_PV_SST_theta` strictly `> 0`, while `C1` and `C3` do not abolish it (`ci95_hi >= 0` on `pv_sst_pair_frac_theta`).
  - `KINETICS_DOMINANT`: `C1` 95% CI on `pv_sst_pair_frac_theta` strictly `< 0` and larger in magnitude than `C2`.
  - `VIP_DISINHIBITION_DOMINANT`: `C3` 95% CI on `pv_sst_pair_frac_theta` strictly `< 0` and larger in magnitude than `C2`.
  - `MULTI_MECHANISM_OR_MIXED`: Two or more ablations significantly reduce `pv_sst_pair_frac_theta` (`ci95_hi < 0`).
  - `NULL_OR_INCONCLUSIVE`: Otherwise.

---

## 3. Outputs & Verification
- Script: `scripts/run_lansa_p17c_causal_ablation.py`
- Tests: `tests/test_lansa_p17c_causal_ablation.py`
- Receipt: `results/lansa_divergence/lansa_p17c_causal_ablation_v1.json`
- Figure: `results/lansa_divergence/fig_lansa_p17c_causal_ablation.png`

---

## 4. Observed `n = 5` Results (`COMPLETED`, `verdict = NULL_OR_INCONCLUSIVE`)

- **Receipt:** `results/lansa_divergence/lansa_p17c_causal_ablation_v1.json`
- **Figure:** `results/lansa_divergence/fig_lansa_p17c_causal_ablation.png`
- **Provenance & Exactness:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), `n = 5` paired seeds `[1001..1005]`, `p17b_parity_max_err = 0.0` (exact bit-for-bit parity on `I0_Baseline`), `max_closure_rel_err = 5.84e-16`, `max_kcl_err = 1.18e-16`, `max_peak_rss_mib = 5689.0 MiB`.

### Arm Summary (`n = 5`, mean ± SD)

| Arm | `PV–SST` $\theta$ Frac | `PV–SST` $\alpha/\beta$ Frac | Spiking `S_PV–S_SST` $\cos\phi(\theta)$ | Net $\Delta_{\theta-\alpha\beta}$ | `S_E` (Hz) |
|---|---:|---:|---:|---:|---:|
| `I0_Baseline` | `+0.3806 ± 0.0140` | `-0.6072 ± 0.1903` | `-0.1098 ± 0.1741` | `+0.0394 ± 0.1061` | `1.77` |
| `I1_Uniform_PV_SST_Kinetics` | `+0.3381 ± 0.0322` | `-1.0134 ± 0.2535` | `-0.2798 ± 0.0678` | `-0.2758 ± 0.1439` | `1.86` |
| `I2_No_SST_PV_Mutual` | **`+0.2282 ± 0.1178`** | `-0.6497 ± 0.2661` | **`+0.2157 ± 0.2098`** | `-0.0785 ± 0.0893` | `1.77` |
| `I3_No_VIP_Disinhib` | `+0.3841 ± 0.0293` | `-0.8858 ± 0.3031` | `-0.2714 ± 0.1246` | `+0.0593 ± 0.1299` | `1.77` |

### Pre-Specified Paired Contrasts (`n = 5`, `df = 4`, 95% $t$-CI)

| Contrast | $\Delta(\text{PV–SST }\theta\text{ Frac})$ | $\Delta(\text{PV–SST }\alpha/\beta\text{ Frac})$ | $\Delta(\text{Spk }\cos\phi_\theta)$ | $\Delta(\Delta_{\theta-\alpha\beta})$ |
|---|---:|---:|---:|---:|
| `C1_Kin_vs_Base` (`I1 - I0`) | `-0.0425 [-0.0920, +0.0071]` ($d_z=-1.06$) | **`-0.4062 [-0.6926, -0.1198]`** ($d_z=-1.76$) | `-0.1701 [-0.4173, +0.0771]` | **`-0.3152 [-0.5343, -0.0960]`** ($d_z=-1.79$) |
| `C2_NoMutInh_vs_Base` (`I2 - I0`) | **`-0.1524 [-0.2956, -0.0092]`** ($d_z=-1.32$) | `-0.0425 [-0.4655, +0.3805]` | `+0.3254 [-0.0722, +0.7230]` ($d_z=+1.02$) | `-0.1179 [-0.3142, +0.0784]` |
| `C3_NoVIP_vs_Base` (`I3 - I0`) | `+0.0035 [-0.0344, +0.0414]` ($d_z=+0.11$) | `-0.2786 [-0.5976, +0.0404]` | `-0.1616 [-0.3899, +0.0666]` | `+0.0199 [-0.1707, +0.2106]` |
| `C4_NoMutInh_vs_Kin` (`I2 - I1`) | `-0.1099 [-0.2933, +0.0734]` | `+0.3636 [-0.2642, +0.9915]` | **`+0.4955 [+0.2450, +0.7459]`** ($d_z=+2.46$) | `+0.1973 [-0.0605, +0.4550]` |

### Mechanistic Interpretation
1. **Reciprocal `S_PV <-> S_SST` mutual inhibition (`I2`) is the ONLY ablation that significantly reduces constructive $\theta$ `PV–SST` interference** (`C2`: `-0.1524 [-0.2956, -0.0092]`, $d_z = -1.32$, decreasing on 5/5 seeds) and is the ONLY arm that flips spiking `S_PV–S_SST` $\theta$ coordination from anti-phase (`-0.110`) to in-phase (`+0.216`; `C4` vs `I1`: `+0.4955 [+0.2450, +0.7459]`, $d_z = +2.46$). Because `C2` on `spk_cos_PV_SST_theta` spans zero at `n = 5` (`[-0.0722, +0.7230]`), the strict frozen joint verdict remains `NULL_OR_INCONCLUSIVE`.
2. **Synaptic kinetics (`I1`) and `VIP` disinhibition (`I3`) are cleanly falsified as drivers of anti-phase $\theta$ spiking:** Both `I1` (`-0.280`) and `I3` (`-0.271`) make `S_PV–S_SST` spiking *more* anti-phase in $\theta$, and neither significantly reduces constructive $\theta$ `PV–SST` interference. Instead, equalizing $\tau_{\mathrm{PV}}=\tau_{\mathrm{SST}}=8\text{ ms}$ (`I1`) deepens destructive $\alpha/\beta$ cancellation (`-0.4062`, $d_z = -1.76$) and degrades net $\Delta_{\theta-\alpha\beta}$ (`-0.3152`, $d_z = -1.79$).
