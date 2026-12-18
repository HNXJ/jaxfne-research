# SPEC_SCZ_M2B_DUAL_AMPA_NMDA — Dual-Component AMPA+NMDA Excitatory-to-PV Hypofunction Discrimination (Pre-Execution Specification)

**Status:** PREPARED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-18`; NOT YET EXECUTED)  
**Programme:** `LANSA-SCZ` (Follow-up to `SCZ-M1–M4`, `SCZ-M3b`, and `SCZ-M3c`)  
**Execution Authority:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), single 5,000-neuron macaque `V1` column, finite LSA `O1_LSA_excl0.030`, isolated per-seed via `/home/hamm/.cache/claude-tmp/gpu_queue_run.py` (`~/.claude/suite.lock` + `MemAvailable >= 60 GiB` + `12 GiB` cgroup).

---

## 1. Scientific Motivation & Scope Separation

In `SCZ-M1–M4`, arm `M2` reduced fast exponential AMPA conductance ($g_{E\to\mathrm{PV}}\times 0.5$, $\tau_{\mathrm{AMPA}}=2.0\text{ ms}$) because the baseline column contained no slow NMDA receptor channel. Consequently, `M2` tested *excitatory-drive-onto-PV reduction*, not kinetic NMDAR hypofunction (Gonzalez-Burgos & Lewis 2012).

**Strict Epistemic Separation:**
- **Mechanistic Identification (this specification):** Tests whether selective loss of slow NMDA vs. fast AMPA conductance onto superficial PV interneurons produces distinct laminar gamma ($r_{\gamma 40}$), E--PV gamma coherence, and perisomatic PV current power signatures at matched firing rates.
- **External Biological / Clinical Validation (held separate):** Parameterizing cortical pathology from human postmortem meta-analysis (`SCZ-P0–P3`, Mulvey et al. 2025 `media-2.xlsx`) remains strictly held pending licensed human placement of `media-2.xlsx`; zero clinical values are estimated or assumed here.

---

## 2. Receptor Architecture & Four Rate-Matched Arms (`n = 5` paired seeds `[1001..1005]`)

In `JaxFNE 0.5.17`, excitatory-to-PV (`{S_E, M_E, D_E} -> S_PV`) synapses are split into two parallel charge-matched receptor channels at healthy baseline (50% fast AMPA, 50% slow NMDA):
- **Fast AMPA (`rec 0`):** $\tau_{\mathrm{AMPA}} = 2.0\text{ ms}$, $E_{\mathrm{exc}} = 0\text{ mV}$, weight $w_{\mathrm{AMPA}} = 0.5 \cdot q_{E\to I} = 1.50\text{ nS}$ ($Q_{\mathrm{AMPA}} = 3.0\text{ nS}\cdot\text{ms}$).
- **Slow NMDA (`rec 7`):** $\tau_{\mathrm{NMDA}} = 80.0\text{ ms}$, $E_{\mathrm{exc}} = 0\text{ mV}$, charge-matched weight $w_{\mathrm{NMDA}} = 3.0 / 80.0 = 0.0375\text{ nS}$ ($Q_{\mathrm{NMDA}} = 3.0\text{ nS}\cdot\text{ms}$; note linearized conductance baseline without explicit $\mathrm{Mg}^{2+}$ voltage gate in Stage 1, with Jahr–Stevens $B(V) = [1 + ([\mathrm{Mg}^{2+}]/3.57) e^{-0.062 V}]^{-1}$ as Stage 2 if Stage 1 shows kinetic separation).

| Arm (all rate-matched via `calibrate_rate_matched_drive`) | `E -> S_PV` AMPA | `E -> S_PV` NMDA | `S_PV` Output | Mechanistic Role |
|---|---:|---:|---:|---|
| `N0_Healthy_Dual` | `1.0×` | `1.0×` | `1.0×` | Dual-component healthy baseline |
| `N1_NMDA_on_PV_50pct` | `1.0×` | **`0.5×`** | `1.0×` | Selective slow NMDAR-on-PV hypofunction |
| `N2_AMPA_on_PV_50pct` | **`0.5×`** | `1.0×` | `1.0×` | Charge-matched fast AMPA-on-PV control |
| `N3_PV_Output_50pct` | `1.0×` | `1.0×` | **`0.5×`** | Perisomatic PV output-loss benchmark |

---

## 3. Pre-Specified Contrasts & Falsification Rules (`df = 4`, 95% $t$-CI)

- **Contrasts (`StimDC`):** `C1 = N1 - N0` (NMDA effect), `C2 = N2 - N0` (AMPA effect), `C3 = N1 - N2` (**kinetic NMDA vs. AMPA discrimination at matched charge loss**), `C4 = N1 - N3` (NMDA-on-PV vs. PV-output loss).
- **Primary Observables:** $r_{\gamma 40}$, $\mathrm{SSIM}_{100}$, superficial E--PV gamma coherence (`S_epv_gamma_coh`), perisomatic PV current power (`comp_PV`), and full 12-population realized firing rates (stored per seed).
- **Verdict Rule:**
  - `NMDA_KINETIC_SPECIFICITY`: `C3` 95% CI excludes zero on `S_epv_gamma_coh` or `r_gm40`.
  - `CHARGE_EQUIVALENT_DRIVE_LOSS`: `C1` and `C2` both exclude zero in the same direction while `C3` spans zero.
  - `NULL_OR_INCONCLUSIVE`: Otherwise.
