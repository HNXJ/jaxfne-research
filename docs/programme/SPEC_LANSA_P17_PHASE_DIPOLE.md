# SPEC_LANSA_P17_PHASE_DIPOLE — Dipolar Two-Channel Phase-Interference Law (`T9`–`T12`) & Exact 6-Pair Current-Channel Dissection (`LANSA-P17a`)

**Status:** COMPLETED DIAGNOSTIC (`LANSA-P17a`, `dev`, `2026-12-18`)  
**Programme:** `LANSA` (Follow-up to `LANSA-P16` `3190ac6`)  
**Formal Verification:** `formal/lansa_lean/LansaLean/CovarianceModal.lean` (`T9`–`T12`, Lean 4.28.0 + Mathlib `v4.28.0`, `8029 jobs`, zero `sorry`, zero custom axioms)  
**Execution Authority:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), single 5,000-neuron macaque `V1` column, finite LSA `O1_LSA_excl0.030`, `seed = 1001`, isolated via `gpu_queue_run.py` (`~/.claude/suite.lock` + `12 GiB` cgroup).

---

## 1. Formal Mathematics (`LansaLean` Theorems `T9`–`T12`)

For two synaptic channels with real spatial extracellular transfer weights $(k_1, k_2)$, single-channel spectral powers $(s_1, s_2)$, cross-spectral magnitude $r > 0$, and phase cosine $c_\phi = \cos\phi(\omega)$, total extracellular power is
$$P_{\mathrm{tot}}(\omega) = k_1^2 s_1 + k_2^2 s_2 + \underbrace{2 k_1 k_2 r c_\phi}_{P_{\mathrm{cross}}(\omega)}.$$

Four machine-checked theorems in `formal/lansa_lean/LansaLean/CovarianceModal.lean` establish:
1. **`T9` (`opposite_dipole_constructive_iff_antiphase`):** For $k_1 k_2 < 0$ and $r > 0$, $P_{\mathrm{cross}} > 0 \iff \cos\phi < 0$.
2. **`T10` (`opposite_dipole_destructive_iff_inphase`):** For $k_1 k_2 < 0$ and $r > 0$, $P_{\mathrm{cross}} < 0 \iff \cos\phi > 0$.
3. **`T11` (`same_dipole_constructive_iff_inphase`):** For $k_1 k_2 > 0$ and $r > 0$, $P_{\mathrm{cross}} > 0 \iff \cos\phi > 0$.
4. **`T12` (`dipolar_band_contrast_amplification`):** If an opposite-dipole pair ($k_1 k_2 < 0$) is anti-phase in $\theta$ ($\cos\phi_\theta < 0$) and in-phase in $\alpha/\beta$ ($\cos\phi_{\alpha\beta} > 0$), cross-component interference strictly amplifies $P_{\mathrm{tot}}(\theta) / P_{\mathrm{tot}}(\alpha/\beta)$ above the independent-channel ratio $P_{\mathrm{ind}}(\theta) / P_{\mathrm{ind}}(\alpha/\beta)$.

---

## 2. Observed `LANSA-P17a` 6-Pair Dissection (`seed = 1001`, `R0_Baseline` & `R3_Sup_Ih_Plus_SST`)

- **Receipt:** `results/lansa_divergence/lansa_p17a_pairwise_phase_dipole_v1.json`
- **Figure:** `results/lansa_divergence/fig_lansa_p17a_pairwise_phase_dipole.png`
- **Exactness & Memory:** `max_closure_rel_err = 1.66e-16` (`0.0` on `R0_Baseline`), `max_kcl_err = 1.18e-16`, `peak_rss_mib = 5006.8 MiB`, `elapsed_s = 61.9 s`.

### Exact 6-Pair Superficial Interference Breakdown (`R0_Baseline`, fraction of `P_exact`)

| Channel Pair | Spatial Dipole $\cos(K_a, K_b)$ | $\theta$ (`4–8 Hz`) Pair Frac | $\alpha/\beta$ (`10–30 Hz`) Pair Frac | $\theta$ Current $\cos\phi$ | $\alpha/\beta$ Current $\cos\phi$ |
|---|---:|---:|---:|---:|---:|
| **`PV__SST_VIP`** | **`-0.686`** (opposite) | **`+0.3844`** | **`-0.6361`** | **`-0.446`** | `-0.149` (flips `+0.27` at `24–30 Hz`) |
| `AMPA_local__PV` | `+0.911` (same) | `-0.0098` | `-0.1848` | `-0.430` | `-0.719` |
| `AMPA_local__SST_VIP` | `-0.753` (opposite) | `-0.0147` | `+0.0361` | `-0.127` | `+0.266` |
| `AMPA_S2D__PV` | `-0.716` | `+0.0016` | `+0.0076` | `-0.343` | `-0.380` |
| `AMPA_S2D__SST_VIP` | `+0.777` | `+0.0005` | `-0.0045` | `+0.448` | `-0.356` |
| `AMPA_local__AMPA_S2D` | `-0.777` | `-0.0001` | `-0.0008` | `+0.343` | `+0.193` |
| **Sum (Total Cross)** | — | **`+0.3619`** | **`-0.7824`** | — | — |

### Key Mechanistic Discovery
1. **`PV–SST_VIP` dominates the superficial $\theta$ vs $\alpha/\beta$ interference sign flip:** Perisomatic `PV` and apical `SST_VIP` form a frequency-invariant opposite extracellular dipole ($\cos K = -0.686$). In $\theta$ (`4–8 Hz`), `PV` and `SST_VIP` currents are strongly anti-phase ($\cos\phi = -0.446$ in `R0`, `-0.694` in `R3`), generating **`+38.4%` (`R0`) / `+40.1%` (`R3`) constructive interference** (`T9`).
2. **High-beta (`22–30 Hz`) phase crossover drives massive destructive cancellation:** Between `22–30 Hz`, `PV` and `SST_VIP` currents flip in-phase ($\cos\phi > 0$, up to `+0.27`), causing `PV–SST_VIP` destructive interference to plunge to **`-3.4×` total LFP power** (`T10`), pulling the `10–30 Hz` band average to **`-63.6%`** (`R0`) / **`-41.2%`** (`R3`).
3. **Secondary `AMPA_local–PV` cancellation in $\alpha/\beta$:** Same-dipole perisomatic `AMPA_local` and `PV` ($\cos K = +0.910$) carry strongly anti-phase currents ($\cos\phi = -0.719$), contributing `-18.5%` destructive interference (`T11`).
