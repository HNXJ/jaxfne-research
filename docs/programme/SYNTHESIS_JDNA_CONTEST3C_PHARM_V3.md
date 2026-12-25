# Synthesis: Autonomous Discovery Contest 3C — Non-Collapse Live In-Circuit Multi-Receptor & Co-Admin Pharmacology v3

- **Schema:** `jdna_contest3c_pharm_v3`
- **Outcome:** `top_public_candidate = null`, `winner = null` (honest negative on frozen 10-gate contract; zero gates relaxed)
- **Empirical omission data accessed:** `false`
- **Seeds:** public `[10501, 10502]`; forbidden `< 10500` (`RuntimeError`); 7 SHA-256 ledger-derived hidden seeds reserved in `[10510..10599]` (unexecuted because no public candidate passed all 10 gates)
- **Elapsed:** `387.52 s` (CPU, `jax_enable_x64=True`, `jaxfne==0.5.19`)
- **Primary artifacts:**
  - [contest3c_pharm_v3.py](../../jomission/integrated/contest3c_pharm_v3.py)
  - [run_jdna_contest3c_pharm_v3.py](../../scripts/run_jdna_contest3c_pharm_v3.py)
  - [contest3c_pharm_ledger.jsonl](../../results/integrated_city/contest3c_pharm_ledger.jsonl)
  - [jdna_contest3c_pharm_v3.json](../../results/integrated_city/jdna_contest3c_pharm_v3.json)

## 1. Frozen 10 Noncompensatory Gates

1. `physics_and_pk`: Kirchhoff `< 1e-12`, Sarvas radial MEG null `< 1e-15`, Parseval `< 1e-4`, PK bolus+infusion mass balance `< 1e-13`, all 11 receptor constructors exact zero-dose `== 0.0`.
2. `calm_baseline`: `4.0 <= E_base <= 18.0 Hz` and `PV_base >= 8.0 Hz`.
3. `propofol_suppression`: `delta_E_prop <= -2.0 Hz`.
4. `ketamine_inverted_u_rate`: `delta_E_ket_sub > +0.5 Hz` and `delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz`.
5. `ketamine_inverted_u_gamma_strict`: `LFP_gamma_ket_sub > LFP_gamma_base` and `LFP_gamma_ket_sub > LFP_gamma_ket_anes`.
6. `ach_enhancement`: `delta_E_ach > +0.5 Hz`.
7. `serotonin_bidirectional_non_collapse`: `delta_E_5ht2a > +0.5 Hz` and `delta_E_5ht1a <= -0.5 Hz` and `E_5ht1a >= 0.5 Hz`.
8. `in_circuit_da_and_ne_inverted_u`: live `mean_i_nmda_e(DA_opt_0p5) > mean_i_nmda_e(DA_excess_1p8)`, `E_ne_opt > E_ne_excess`, and `var_v_e(NE_excess) > var_v_e(NE_opt)`.
9. `extended_receptor_panel_live`: live `delta_E_gabab <= -0.5 Hz`, `delta_E_ampakine >= +0.5 Hz`, `delta_E_cb1 > +0.2 Hz`, and `|delta_E_hcn| >= 0.2 Hz`.
10. `coadmin_interactions_live`: live `E_ket_prop < E_ket_sub - 1.5 Hz` (`Ketamine_Subanes + Propofol`) and `E_5ht1a < E_5ht2a_1a < E_5ht2a` (`5-HT2A + 5-HT1A`).

## 2. Circuit Enhancements (Exact Identity `1.0` at Baseline)

- `g_hcn_mult`: wired into `i_hcn_e = (g_hcn_base * g_hcn_mult) * (-40.0 - v_e)`.
- `ne_snr_gain_mult`: wired into `g_ff_l4 = g_ff_l4_mult * ne_snr_gain_mult`.
- `ne_stress_noise_mult`: wired into E membrane noise scale `4.5 * ne_stress_noise_mult`.
- `cb1_pre_inh_mult`: wired into presynaptic GABA_A release `g_gabaa = g_gabaa_mult * g_da_d1_gabaa_mult * cb1_pre_inh_mult`.
- Per-condition live readouts recorded: `mean_i_nmda_e` and `var_v_e` alongside E/PV/SST/VIP firing rates and 4-modality LFP/CSD/EEG/MEG spectra.

## 3. Public Seed Results (`[10501, 10502]`)

All 6 candidates passed `physics_and_pk` (`pk_rel_err = 2.44e-15`), `calm_baseline`, `ach_enhancement`, and `coadmin_interactions_live`.

| Candidate | Bytes | E_base | PV_base | dProp | dKetSub | dKetAnes | gap | gBase | gSub | gAnes | E_5HT1A | d5HT1A | d5HT2A | dCB1 | dHCN | Failed gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_C3B_P5_Carryover_Ctrl` | 110 | 5.66 | 20.50 | -2.34 | +1.05 | +0.32 | +0.73 | 5.17e-15 | 3.93e-15 | 2.74e-15 | 0.00 | -5.66 | +1.88 | -0.21 | -0.73 | `ket_gamma_strict`, `5ht_non_collapse`, `da_ne_live`, `ext_panel_live` |
| `C1_NonCollapse_SoftGIRK` | 127 | 6.25 | 22.57 | -1.91 | +1.82 | +2.07 | -0.25 | 3.71e-15 | 3.71e-15 | 3.69e-15 | 4.46 | -1.79 | +2.59 | +0.13 | -0.11 | `propofol`, `ket_rate`, `da_ne_live`, `ext_panel_live` |
| `C2_NonCollapse_StrongGamma` | 128 | 7.21 | 31.29 | -2.30 | +1.36 | +1.55 | -0.20 | 7.53e-15 | 4.51e-15 | 3.93e-15 | 4.80 | -2.41 | +0.93 | -0.62 | -0.95 | `ket_rate`, `ket_gamma_strict`, `da_ne_live`, `ext_panel_live` |
| `C3_NonCollapse_WarmBasin` | 127 | 7.64 | 33.50 | -3.07 | +2.29 | +2.27 | +0.02 | 6.51e-15 | 6.73e-15 | 4.84e-15 | 5.82 | -1.82 | +0.95 | -0.32 | -1.21 | `ket_rate`, `da_ne_live`, `ext_panel_live` |
| `C4_NonCollapse_TightHCN` | 162 | 7.32 | 32.14 | -3.18 | +2.66 | +2.18 | +0.48 | 6.68e-15 | 7.08e-15 | 3.64e-15 | 5.80 | -1.52 | +1.59 | -0.41 | -0.71 | `ket_rate`, `da_ne_live`, `ext_panel_live` |
| `C5_Compact_NonCollapse` | 109 | 6.82 | 28.64 | -2.07 | +1.32 | +2.20 | -0.88 | 5.42e-15 | 4.86e-15 | 2.97e-15 | 5.09 | -1.73 | +1.77 | -0.37 | -0.34 | `ket_rate`, `ket_gamma_strict`, `da_ne_live`, `ext_panel_live` |

## 4. Mechanistic Diagnosis of Resolved & Remaining Qualifications

- **Resolved cleanly:**
  1. **5-HT1A non-collapse:** `C0` collapsed to `E_5HT1A = 0.00 Hz` as predicted; all `C1..C5` preserved non-collapse firing (`E_5HT1A = 4.46..5.82 Hz`) with meaningful suppression (`-1.52..-2.41 Hz`) and positive 5-HT2A drive (`+0.93..+2.59 Hz`).
  2. **Strict Ketamine gamma inverted-U:** `C1`, `C3`, and `C4` achieved `LFP_gamma_ket_sub > LFP_gamma_base` and `> LFP_gamma_ket_anes` (e.g., `C4`: `7.08e-15 > 6.68e-15` and `> 3.64e-15`).
  3. **Live DA NMDA inverted-U & NE noise variance:** `mean_i_nmda_e(DA_opt_0p5) > mean_i_nmda_e(DA_excess_1p8)` passed on all 6/6 (`3.32..3.69` vs `2.62..2.88`), and `var_v_e(NE_excess) > var_v_e(NE_opt)` passed on all 6/6 (`7.51..8.24` vs `6.25..6.91`).
  4. **Live co-administration interactions:** `E_ket_prop < E_ket_sub - 1.5` and `E_5ht1a < E_5ht2a_1a < E_5ht2a` passed on all 6/6 (e.g., `C4`: `4.98 < 9.98 - 1.5` and `5.80 < 7.68 < 8.91`).
- **Remaining failures (why `winner = None`):**
  1. **NE rate inverted-U (`E_ne_opt > E_ne_excess`):** Failed on all 6/6 (`10.38..11.43 Hz` vs `10.98..12.02 Hz`). In `receptors_v2.norepinephrine_ne_modulation`, both `g_ff_l4_mult` and `ne_snr_gain_mult` are monotonic Hill functions of NE level (`ec50_a2a = 0.35`, continuing to rise from `0.5` to `2.0`), overpowering the alpha1/beta `g_m_adapt_mult` increase at `2.0`.
  2. **CB1 live disinhibition (`delta_E_cb1 > +0.2 Hz`):** Failed on all 6/6 (`-0.62..+0.13 Hz`). In `receptors_v2.endocannabinoid_cb1_modulation`, CB1 also suppresses `g_ee_lat_mult`; in the high-`k_nmda_ee` (`3.5..3.8`) regime required for Ketamine inverted-U, the loss of recurrent E->E NMDA outweighs presynaptic GABA_A suppression.
  3. **Ketamine rate gap (`delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz`):** `C0` passed (`+0.73 Hz`), `C4` narrowly missed (`+0.48 Hz` vs `+0.50 Hz`), while raising `tonic_e` in `C1/C2/C3/C5` increased disinhibition relative to pyramidal NMDA turnover.

## 5. Next Lineage Recommendation (Contest 3D)

Do **not** alter `receptors_v2.py` retroactively under Contest 3C. A future Contest 3D lineage should:
1. Introduce a non-monotonic alpha1/beta stress shunt on `g_ff_l4_mult` or stronger M-adaptation weight `g_m_base`,
2. Decouple CB1 E->E vs GABA_A sensitivity at the receptor constructor level **and fix the latent CB1 double-suppression** (`g_gabaa = mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult * mod.cb1_pre_inh_mult` in `contest3c_pharm_v3.py:180` and `dendritic_pharmacology_v2.py:62` multiplies both fields even though `receptors_v2.endocannabinoid_cb1_modulation` lowers both), and
3. Evaluate the `C4` basin with slightly stronger `k_nmda_ee` / lower `tonic_e` to close the `+0.018 Hz` Ketamine rate gap.

## 6. Independent Critic Qualifications (`ACCEPT`, `91/100`)

- **Tight `C1` Ketamine gamma margin:** `C1` clears `γ_sub > γ_base` by `+0.14%` (`3.712e-15` vs `3.707e-15 V^2`), whereas `C3` and `C4` clear it with wider margins.
- **Full-CSD dendritic pharmacology v2 (`8/8 PASS`):** `Baseline` runs supra-physiologically (`E=31.7`, `PV=40.5 Hz`; `5-HT2A` `E=73.8`, `PV=81.5 Hz`), and all 3 populations share identical `(idx_soma, idx_dend)` contacts in `laminar_csd_from_dipole`, so `M` is collinear across contacts `0..2` and `5..8` with contact 4 as the zero-crossing midpoint.
