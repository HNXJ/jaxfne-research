# Synthesis: Autonomous Discovery Contest 3E — 14-Receptor Pharmacology v5 (Closing `ketamine_inverted_u_rate`)

- **Schema:** `jdna_contest3e_pharm_v5`
- **Outcome:** `top_public_candidate = E5_MinPV_MaxEE` (`E4_LowPV_HighEE_HCN` and `E5_MinPV_MaxEE` both cleared **10/10** public gates; `E5` selected by genome byte tiebreak `127B` vs `128B`); **`winner = None`** (honest hidden-seed negative: `E5` cleared **8/10** frozen gates on the 7 SHA-256 ledger-derived hidden seeds, including `ketamine_inverted_u_rate` at `+1.30 Hz`; zero gates relaxed, no post-hoc selection of `E4`)
- **Empirical omission data accessed:** `false`
- **Seeds:** public `[11001, 11002]`; forbidden `< 11000` (`RuntimeError`); 7 SHA-256 ledger-derived hidden seeds in `[11010..11099]`: `[11032, 11014, 11016, 11036, 11084, 11059, 11063]`
- **Elapsed:** `543.12 s` (CPU, `jax_enable_x64=True`, `jaxfne==0.5.19`)
- **Primary artifacts:**
  - [contest3e_pharm_v5.py](../../jomission/integrated/contest3e_pharm_v5.py)
  - [run_jdna_contest3e_pharm_v5.py](../../scripts/run_jdna_contest3e_pharm_v5.py)
  - [contest3e_pharm_ledger.jsonl](../../results/integrated_city/contest3e_pharm_ledger.jsonl)
  - [jdna_contest3e_pharm_v5.json](../../results/integrated_city/jdna_contest3e_pharm_v5.json)

## 1. Frozen 10 Noncompensatory Gates (Unchanged from Contest 3D)

1. `physics_and_pk`: Kirchhoff `< 1e-12`, Sarvas radial MEG null `< 1e-15`, Parseval `< 1e-4`, PK bolus+infusion mass balance `< 1e-13`, all **14** receptor constructors exact zero-dose `== 0.0`.
2. `calm_baseline`: `4.0 <= E_base <= 18.0 Hz` and `PV_base >= 8.0 Hz`.
3. `propofol_suppression`: `delta_E_prop <= -2.0 Hz`.
4. `ketamine_inverted_u_rate`: `delta_E_ket_sub > +0.5 Hz` and `delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz`.
5. `ketamine_inverted_u_gamma_strict`: `LFP_gamma_ket_sub > LFP_gamma_base` and `LFP_gamma_ket_sub > LFP_gamma_ket_anes`.
6. `ach_enhancement`: `delta_E_ach > +0.5 Hz`.
7. `serotonin_bidirectional_non_collapse`: `delta_E_5ht2a > +0.5 Hz` and `delta_E_5ht1a <= -0.5 Hz` and `E_5ht1a >= 0.5 Hz`.
8. `in_circuit_da_and_ne_inverted_u`: live `mean_i_nmda_e(DA_opt_0p5) > mean_i_nmda_e(DA_excess_1p8)`, `E_ne_opt > E_ne_excess`, and `var_v_e(NE_excess) > var_v_e(NE_opt)`.
9. `extended_receptor_panel_live`: live `delta_E_gabab <= -0.5 Hz`, `delta_E_ampakine >= +0.5 Hz`, `delta_E_cb1 > +0.2 Hz`, and `|delta_E_hcn| >= 0.2 Hz`.
10. `coadmin_interactions_live`: live `E_ket_prop < E_ket_sub - 1.5 Hz` (`Ketamine_Subanes + Propofol`) and `E_5ht1a < E_5ht2a_1a < E_5ht2a` (`5-HT2A + 5-HT1A`).

## 2. Public Seed Results (`[11001, 11002]`) & Hidden Seed Evaluation (`[11032, 11014, 11016, 11036, 11084, 11059, 11063]`)

All 6 candidates cleared `physics_and_pk` (`pk_rel_err = 2.44e-15`, Kirchhoff `0.0`, Sarvas radial MEG null `0.0`, Parseval `max = 6.60e-16` across public candidates / `6.39e-16` on `E0`, all 14 receptor zero-dose deltas `== 0.0`, CB1 `g_gabaa_mult == 1.0`), `calm_baseline`, `propofol_suppression`, `ach_enhancement`, `serotonin_bidirectional_non_collapse`, and `coadmin_interactions_live`.

| Split | Candidate | Bytes | E_base | PV_base | dProp | dKetSub | dKetAnes | gap | gBase | gSub | gAnes | E_5HT1A | d5HT1A | d5HT2A | NE_opt | NE_exc | dCB1 | dHCN | Failed gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PUB | `E0_C3D_D5_Carryover` | 110 | 6.39 | 27.14 | -2.45 | +1.75 | +1.63 | +0.13 | 4.26e-15 | 4.81e-15 | 3.78e-15 | 4.45 | -1.95 | +1.52 | 11.66 | 5.63 | +0.09 | +0.09 | `ket_rate`, `ext_panel_live` |
| PUB | `E1_LowPV_ModEE` | 128 | 7.54 | 28.29 | -2.68 | +2.25 | +1.52 | +0.73 | 5.56e-15 | 5.26e-15 | 3.54e-15 | 5.32 | -2.21 | +2.34 | 14.11 | 6.63 | +0.09 | -0.98 | `ket_gamma_strict`, `ext_panel_live` |
| PUB | `E2_LowerPV_StrongEE` | 127 | 7.68 | 28.64 | -3.21 | +2.16 | +1.11 | +1.05 | 4.16e-15 | 4.80e-15 | 3.64e-15 | 5.34 | -2.34 | +2.68 | 14.36 | 6.43 | -0.14 | -0.91 | `ext_panel_live` |
| PUB | `E3_DeepEE_Compact` | 127 | 6.95 | 22.64 | -2.57 | +1.93 | +0.36 | +1.57 | 5.25e-15 | 6.19e-15 | 2.80e-15 | 4.29 | -2.66 | +3.20 | 14.55 | 7.05 | +0.32 | -0.96 | `da_ne_inverted_u` |
| PUB | **`E4_LowPV_HighEE_HCN`** | 128 | 7.45 | 26.43 | -3.16 | +2.50 | +0.09 | +2.41 | 4.70e-15 | 5.54e-15 | 2.84e-15 | 4.43 | -3.02 | +2.93 | 14.70 | 7.16 | +0.63 | -0.70 | **none (10/10)** |
| PUB | **`E5_MinPV_MaxEE`** | 127 | 7.09 | 23.50 | -3.34 | +3.02 | +0.54 | +2.48 | 2.73e-15 | 5.05e-15 | 2.83e-15 | 4.16 | -2.93 | +3.59 | 14.98 | 7.11 | +0.30 | -1.45 | **none (10/10)** |
| HID | `E5_MinPV_MaxEE` | 127 | 7.42 | 24.24 | -3.36 | +1.23 | -0.07 | +1.30 | 4.24e-15 | 3.35e-15 | 3.85e-15 | 4.48 | -2.93 | +3.76 | 15.76 | 6.86 | -0.18 | -1.49 | `ket_gamma_strict`, `ext_panel_live` |

## 3. Diagnostic Live Readouts for 3 New Receptors & Ketamine + mGluR2/3 Co-Administration

| Split | Candidate | dBenzo (Hz) | dmGluR2/3 (Hz) | dM1 (Hz) | Ket+mGluR2/3 vs KetSub (Hz) |
|---|---|---:|---:|---:|---:|
| PUB | `E0_C3D_D5_Carryover` | -1.07 | -1.79 | +0.36 | -2.48 |
| PUB | `E1_LowPV_ModEE` | -1.46 | -1.48 | +0.36 | -2.09 |
| PUB | `E2_LowerPV_StrongEE` | -1.82 | -1.89 | +0.23 | -3.11 |
| PUB | `E3_DeepEE_Compact` | -1.45 | -1.68 | +1.23 | -2.46 |
| PUB | `E4_LowPV_HighEE_HCN` | -1.59 | -1.71 | +0.66 | -3.41 |
| PUB | `E5_MinPV_MaxEE` | -1.36 | -1.54 | +0.96 | -4.02 |
| HID | `E5_MinPV_MaxEE` | -1.97 | -2.10 | +0.44 | -2.45 |

## 4. What Resolved vs Remaining Hidden-Seed Generalization Gap

- **Resolved cleanly in Contest 3E:**
  1. `ketamine_inverted_u_rate`: flipped from `0/6` in Contest 3D to **`5/6` pass on public seeds** (`E1..E5`, `gap = +0.73..+2.48 Hz`) AND **`+1.30 Hz` PASS on all 7 SHA-256 hidden seeds** (`dKetSub = +1.23 Hz`, `dKetAnes = -0.07 Hz`). Lowering `k_nmda_epv` (`3.4..4.0`) and `w_pve` (`1.22..1.34`) while raising pyramidal `k_nmda_ee` (`4.4..5.2`) cleanly causes anesthetic Ketamine's pyramidal NMDA blockade to overwhelm PV disinhibition.
  2. First **10/10 public-gate passes** on the 14-receptor noncompensatory contract (`E4_LowPV_HighEE_HCN` and `E5_MinPV_MaxEE`).
  3. All 4 new drug diagnostics remain directionally consistent across public and hidden splits (`Benzodiazepine` mild suppression, `mGluR2/3` suppression, `M1` activation, `Ketamine_Subanes + mGluR2/3` blunting).
- **Remaining hidden-seed failures (`winner = None`, zero gate relaxation):**
  - On the 7 hidden seeds, `E5_MinPV_MaxEE` failed `ketamine_inverted_u_gamma_strict` (`gBase = 4.24e-15`, `gSub = 3.35e-15`, `gAnes = 3.85e-15`) and `extended_receptor_panel_live` (`dCB1 = -0.18 Hz`, threshold `> +0.2 Hz`), indicating that `CB1` DSI margin (`+0.30 Hz` on public vs `-0.18 Hz` on hidden) and sub-anesthetic gamma elevation require stronger seed-robustness margin (e.g., more public seeds or slightly higher CB1 presynaptic disinhibition contrast).
