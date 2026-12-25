# Synthesis: Autonomous Discovery Contest 3F — 10/10 Live In-Circuit 14-Receptor 4-Seed Generalization

- **Schema:** `jdna_contest3f_pharm_v6`
- **Outcome:** `top_public_candidate = F2_E4Basin_HighTC` (`F2_E4Basin_HighTC` and `F3_E4Basin_MaxInhEE` both cleared **10/10** frozen gates across all **4** fresh public seeds; `F2` selected by submission-order tiebreak since both are `144B` / `9` numeric constants); **`winner = None`** (honest hidden-seed negative: `F2_E4Basin_HighTC` cleared **8/10** frozen gates on the 7 SHA-256 ledger-derived hidden seeds, including `ketamine_inverted_u_rate` at `+1.82 Hz`; zero gates relaxed, no post-hoc selection of `F3`)
- **Empirical omission data accessed:** `false`
- **Seeds:** public `[11401, 11402, 11403, 11404]` (4-seed public screening); forbidden `< 11400` (`RuntimeError`); 7 SHA-256 ledger-derived hidden seeds in `[11410..11499]`: `[11489, 11494, 11429, 11427, 11450, 11464, 11455]`
- **Elapsed:** `71.66 s` (CPU, `jax_enable_x64=True`, `jaxfne==0.5.19`; module-level cached `jax.jit(jax.vmap(...))` kernel verified bit-consistent against un-cached ledger for `F0..F4`)
- **Primary artifacts:**
  - [contest3f_pharm_v6.py](../../jomission/integrated/contest3f_pharm_v6.py)
  - [run_jdna_contest3f_pharm_v6.py](../../scripts/run_jdna_contest3f_pharm_v6.py)
  - [contest3f_pharm_ledger.jsonl](../../results/integrated_city/contest3f_pharm_ledger.jsonl)
  - [jdna_contest3f_pharm_v6.json](../../results/integrated_city/jdna_contest3f_pharm_v6.json)

## 1. Frozen 10 Noncompensatory Gates (Unchanged from Contest 3D & 3E)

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

## 2. Public Seed Results (`[11401, 11402, 11403, 11404]`) & Hidden Seed Evaluation (`[11489, 11494, 11429, 11427, 11450, 11464, 11455]`)

All 6 candidates cleared `physics_and_pk` (`pk_rel_err = 2.44e-15`, Kirchhoff `0.0`, Sarvas radial MEG null `0.0`, Parseval `4.31e-16..6.18e-16`, all 14 receptor zero-dose deltas `== 0.0`, CB1 `g_gabaa_mult == 1.0`), `calm_baseline`, `propofol_suppression`, `ach_enhancement`, `serotonin_bidirectional_non_collapse`, `in_circuit_da_and_ne_inverted_u`, and `coadmin_interactions_live`.

| Split | Candidate | Bytes | E_base | PV_base | dProp | dKetSub | dKetAnes | gap | gBase | gSub | gAnes | E_5HT1A | d5HT1A | d5HT2A | NE_opt | NE_exc | dCB1 | dHCN | Failed gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PUB | `F0_C3E_E4_Carryover` | 128 | 7.75 | 27.36 | -3.53 | +1.43 | +0.25 | +1.18 | 3.93e-15 | 6.05e-15 | 2.66e-15 | 4.64 | -3.11 | +2.76 | 14.89 | 7.13 | +0.09 | -0.97 | `ext_panel_live` |
| PUB | `F1_E4Basin_BalPV` | 144 | 7.82 | 27.46 | -2.92 | +1.60 | +0.42 | +1.18 | 6.33e-15 | 3.62e-15 | 2.96e-15 | 5.58 | -2.24 | +3.11 | 15.02 | 7.41 | +0.30 | -0.95 | `ket_gamma_strict` |
| PUB | **`F2_E4Basin_HighTC`** | 144 | 6.98 | 25.00 | -2.60 | +1.96 | +0.61 | +1.36 | 3.73e-15 | 3.99e-15 | 2.88e-15 | 4.73 | -2.25 | +2.65 | 14.46 | 6.88 | +0.38 | -0.30 | **none (10/10)** |
| PUB | **`F3_E4Basin_MaxInhEE`** | 144 | 7.07 | 25.64 | -3.05 | +1.84 | +0.01 | +1.83 | 4.34e-15 | 4.99e-15 | 2.95e-15 | 4.38 | -2.70 | +3.12 | 14.37 | 6.62 | +0.38 | -1.00 | **none (10/10)** |
| PUB | `F4_E4Basin_HighDrive` | 143 | 7.30 | 28.39 | -2.74 | +1.87 | +0.56 | +1.30 | 7.03e-15 | 4.22e-15 | 3.84e-15 | 5.18 | -2.13 | +2.59 | 13.73 | 6.59 | -0.01 | -0.49 | `ket_gamma_strict`, `ext_panel_live` |
| PUB | `F5_E4Basin_LowTC` | 143 | 6.38 | 21.93 | -2.92 | +0.72 | +0.50 | +0.22 | 4.17e-15 | 3.10e-15 | 2.64e-15 | 3.82 | -2.56 | +2.38 | 12.82 | 6.19 | +0.16 | -1.18 | `ket_rate`, `ket_gamma_strict`, `ext_panel_live` |
| HID | `F2_E4Basin_HighTC` | 144 | 7.29 | 26.76 | -3.10 | +1.83 | +0.02 | +1.82 | 6.40e-15 | 4.76e-15 | 3.42e-15 | 4.60 | -2.69 | +2.72 | 14.31 | 6.68 | +0.06 | -0.80 | `ket_gamma_strict`, `ext_panel_live` |

## 3. Diagnostic Live Readouts for 3 New Receptors & Ketamine + mGluR2/3 Co-Administration

All 6 public evaluations and the hidden evaluation satisfy both `mglur23_blunts_ket_nmda == true` and `mglur23_blunts_ket_rate == true`.

| Split | Candidate | dBenzo (Hz) | dmGluR2/3 (Hz) | dM1 (Hz) | Ket+mGluR2/3 vs KetSub (Hz) | NMDA blunting |
|---|---|---:|---:|---:|---:|---|
| PUB | `F0_C3E_E4_Carryover` | -1.46 | -2.23 | +0.51 | -2.34 | `true` |
| PUB | `F1_E4Basin_BalPV` | -1.46 | -1.81 | +0.20 | -2.01 | `true` |
| PUB | `F2_E4Basin_HighTC` | -1.25 | -1.55 | +1.10 | -2.64 | `true` |
| PUB | `F3_E4Basin_MaxInhEE` | -1.49 | -1.71 | +0.69 | -2.64 | `true` |
| PUB | `F4_E4Basin_HighDrive` | -1.38 | -1.45 | +0.45 | -2.03 | `true` |
| PUB | `F5_E4Basin_LowTC` | -1.30 | -1.50 | +0.12 | -1.67 | `true` |
| HID | `F2_E4Basin_HighTC` | -1.37 | -1.91 | +0.27 | -2.57 | `true` (`3.49 -> 1.53`) |

## 4. What Resolved vs Remaining Hidden-Seed Generalization Gap

- **Key findings in Contest 3F:**
  1. **4-seed public firewall immediately exposed 2-seed luck:** Contest 3E's `E4_LowPV_HighEE_HCN` carryover (`F0_C3E_E4_Carryover`) dropped from `dCB1 = +0.63 Hz` (2 seeds) to `+0.09 Hz` (4 fresh seeds), failing `extended_receptor_panel_live`.
  2. **Raising `w_pve` and `g_tc_ctx` recovered 10/10 on 4 public seeds:** `F2_E4Basin_HighTC` (`w_pve=1.34`, `g_tc_ctx=0.38`) and `F3_E4Basin_MaxInhEE` (`w_pve=1.38`, `g_tc_ctx=0.36`, `k_nmda_ee=5.20`) both cleared **10/10** public gates with `dCB1 = +0.38 Hz` and `ket_gap = +1.36 Hz` / `+1.83 Hz`.
  3. **`ketamine_inverted_u_rate` is strongly seed-robust:** `F2_E4Basin_HighTC` achieved `dKetSub = +1.83 Hz`, `dKetAnes = +0.02 Hz`, `gap = +1.82 Hz` on the 7 SHA-256 hidden seeds.
  4. **All 4 new drug diagnostics remain directionally consistent across public and hidden splits** (`Benzodiazepine` suppression, `mGluR2/3` suppression, `M1` activation, `Ketamine_Subanes + mGluR2/3` NMDA & rate blunting).
- **Remaining hidden-seed failures (`winner = None`, zero gate relaxation):**
  - On the 7 hidden seeds, `F2_E4Basin_HighTC` failed `ketamine_inverted_u_gamma_strict` (`gBase = 6.40e-15 > gSub = 4.76e-15 > gAnes = 3.42e-15`; `gSub > gAnes` passed, while `gSub > gBase` inverted) and `extended_receptor_panel_live` (`dCB1 = +0.06 Hz` vs `> +0.2 Hz`, while `dHCN = -0.80 Hz` passed). Closing both cleanly across arbitrary seeds requires a wider intrinsic `CB1_DSI` disinhibition gain and lower baseline-gamma variance (e.g., stronger `g_nmda_epv`-dependent gamma shift or multi-trial/larger `n_e` column).
