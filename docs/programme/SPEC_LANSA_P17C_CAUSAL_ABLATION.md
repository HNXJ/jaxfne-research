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

## 4. Observed `n = 5` Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_divergence/lansa_p17c_causal_ablation_v1.json` after GPU execution and independent referee audit.)*
