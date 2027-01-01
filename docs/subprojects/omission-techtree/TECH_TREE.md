# Multi-Area Laminar `AdexEph TFNE` Omission Technology Tree

**Author:** HN  
**Engine authority:** `jaxfne==0.5.19` (`Lite`/`Mid`, pinned-venv continuity) · `jaxfne==0.5.20` (`Large`/`Extra`, `pyproject.toml`) (`make_adex_params`, `ephaptic_kernel`, `ephaptic_rule_params`, `simulate_adex_hdp_registered(..., dt_ms=0.1, decay="exp", hdp_rule="ephaptic_field", return_state=True)`)  
**Principle:** Strictly sequential mastery — each rung must reach independent `VERDICT: ACCEPT` against its frozen pre-execution gates before the next rung begins.  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus flags · continuous `state` carry with zero membrane resets across task epochs.

## 1. Architecture Tiers (`N = 45` neurons/area = 3 layers `S/M/D` × `(12 E + 3 PV)`)

| Tier | Areas | Total Neurons (`N`) | Seed Namespace (Confirmatory Locked) | Status |
|---|---|---:|---|---|
| **Lite** | `V1, V4, PFC` (3 areas) | `135` | `[14100..14899]` (`[14127..14134]` locked) | **COMPLETE (`R1–R8` `QUALIFIED`)** |
| **Mid** | `V1, V4, TEO, FEF, PFC` (5 areas) | `225` | `[15100..15899]` (`[15127..15134]` locked) | **COMPLETE (`R1–R8` `QUALIFIED`)** |
| **Large** | `V1, V2, V4, TEO, LIP, FEF, PFC` (7 areas) | `315` | `[16100..16899]` (`[16127..16134]` locked) | **COMPLETE (`R1–R8` `QUALIFIED`)** |
| **Extra** | `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC` (10 areas) | `450` | `[17100..17899]` (`[17127..17134]` locked) | `ACTIVE` (`R1 v2` **`QUALIFIED`**; `R2` `flash` next on `[17111..17120]`) |

Each cortical area spans `S` (superficial L2/3), `M` (middle L4), and `D` (deep L5/6) layers with `12 E` (3 per cardinal direction `+x, -x, +y, -y`) and `3 PV` interneurons per layer (`E:PV = 4:1`, `dt = 0.1 ms`, `decay = "exp"`). Ephaptic coupling uses a sparse 3D Gaussian kernel (`sigma = 100 µm`, `cutoff = 300 µm`, `normalize = "row"`, `v_rest = -65.0 mV`) with `5000 µm` inter-area spacing along `x`, guaranteeing strictly within-column lateral voltage coupling and zero cross-area ephaptic leakage.

## 2. Sequential Rung Progression (`Lite` Tier)

| Rung | Task | Core Requirement | Status | Spec / Receipt |
|---:|---|---|---|---|
| **R1** | `fixation task` | Autonomous closed-loop 2D fixation (`FixationBoat`) with continuous `AdexEph` (`dt = 0.1 ms`), `alpha = 0` bitwise parity, `V0–V3` | **QUALIFIED (6/6 PASS, critic ACCEPT 93/100)** | [`SPEC_LITE_R1_FIXATION.md`](SPEC_LITE_R1_FIXATION.md) · [`SYNTHESIS_LITE_R1_FIXATION.md`](SYNTHESIS_LITE_R1_FIXATION.md) |
| **R2** | `fixation flash` | Fixation + luminance/contrast flash transient propagation `V1(M→S)→V4(M→S)→PFC(M→S→D)` | **QUALIFIED (6/6 PASS, critic ACCEPT 91/100)** | [`SPEC_LITE_R2_FLASH.md`](SPEC_LITE_R2_FLASH.md) · [`SYNTHESIS_LITE_R2_FLASH.md`](SYNTHESIS_LITE_R2_FLASH.md) |
| **R3** | `fixation longterm habituation` | Continuous non-reset multi-block adaptation & habituation without losing fixation | **QUALIFIED (6/6 PASS, 9/9 sub-gates, critic ACCEPT 95/100)** | [`SPEC_LITE_R3_LTHAB.md`](SPEC_LITE_R3_LTHAB.md) · [`SYNTHESIS_LITE_R3_LTHAB.md`](SYNTHESIS_LITE_R3_LTHAB.md) |
| **R4** | `fixation glo` | Local–global oddball dissociation (`LO` vs `GO`) in autonomous `AdexEph` | **QUALIFIED (`v2`, 6/6 PASS, 10/10 gate keys, critic ACCEPT 93/100)** | [`SPEC_LITE_R4_GLO.md`](SPEC_LITE_R4_GLO.md) · [`SYNTHESIS_LITE_R4_GLO.md`](SYNTHESIS_LITE_R4_GLO.md) |
| **R5** | `fixation oglo` | Omitted-stimulus paradigm (`OGLO`) with zero oracle flags and strict firewall | **QUALIFIED (`v9`, `n=20`, 6/6 PASS, 10/10 gate keys, `dt=0.05` `n=6`, critic `ACCEPT` 97/100; `v1–v8` negatives preserved)** | [`SPEC_LITE_R5_OGLO.md`](SPEC_LITE_R5_OGLO.md) · [`SYNTHESIS_LITE_R5_OGLO.md`](SYNTHESIS_LITE_R5_OGLO.md) |
| **R6** | `fixation fourglo` | Four-stimulus `GLO` sequence structure | **QUALIFIED (`v4` EGM, `6/6` PASS, `300/300` `0` ab, `dt=0.05` `30/30` `0` ab; `v1–v3` preserved)** | [`SPEC_LITE_R6_FOURGLO.md`](SPEC_LITE_R6_FOURGLO.md) · [`DESIGN_LITE_R6_EGM.md`](DESIGN_LITE_R6_EGM.md) · [`SYNTHESIS_LITE_R6_FOURGLO.md`](SYNTHESIS_LITE_R6_FOURGLO.md) |
| **R7** | `fixation dms` | Delayed match-to-sample (`DMS`) working memory & motor choice | **QUALIFIED (`v3` dwell-Schmitt, `6/6` PASS, `0/660` ab, `y_ortho_acc=1.00`, `dt=0.05` `30/30`; `v1–v2` preserved)** | [`SPEC_LITE_R7_DMS_V3.md`](SPEC_LITE_R7_DMS_V3.md) · [`SYNTHESIS_LITE_R7_DMS_V3.md`](SYNTHESIS_LITE_R7_DMS_V3.md) |
| **R8** | `fixation gdms` | Graded/generalized `DMS` (`GDMS`) | **QUALIFIED (`EGM-GWM`, `6/6` PASS, `0/600` ab, `rho=1.000`, `y_ortho_acc=1.00`, `dt=0.05` `36/36`)** | [`DESIGN_LITE_R8_GDMS.md`](DESIGN_LITE_R8_GDMS.md) · [`SPEC_LITE_R8_GDMS.md`](SPEC_LITE_R8_GDMS.md) · [`SYNTHESIS_LITE_R8_GDMS.md`](SYNTHESIS_LITE_R8_GDMS.md) |

## 3. Sequential Rung Progression (`Mid` Tier, 5 Areas, `N = 225`)

| Rung | Task | Core Requirement | Status | Spec / Receipt |
|---:|---|---|---|---|
| **R1** | `fixation task` | Zero-shot 5-area closed-loop 2D fixation (`LiteR1Params` frozen, `dt = 0.1 ms`), `alpha = 0` bitwise parity, `V0–V3` | **QUALIFIED (6/6 PASS, `10/10`, `err=0.4560`, critic `ACCEPT` 97/100)** | [`SPEC_MID_R1_FIXATION.md`](SPEC_MID_R1_FIXATION.md) · [`SYNTHESIS_MID_R1_FIXATION.md`](SYNTHESIS_MID_R1_FIXATION.md) |
| **R2** | `fixation flash` | Fixation + ascending luminance flash transient `V1→V4→TEO→FEF→PFC` | **QUALIFIED (`v2` 60 ms, 6/6 PASS, critic `ACCEPT` 95/100; `v1` `PARTIAL_NEGATIVE` preserved)** | [`SPEC_MID_R2_FLASH_V2.md`](SPEC_MID_R2_FLASH_V2.md) · [`SYNTHESIS_MID_R2_FLASH_V2.md`](SYNTHESIS_MID_R2_FLASH_V2.md) · [`SYNTHESIS_MID_R2_FLASH.md`](SYNTHESIS_MID_R2_FLASH.md) |
| **R3** | `fixation longterm habituation` | Continuous non-reset multi-block adaptation & habituation in 5-area `Mid` | **QUALIFIED (`v3` lag-aligned `120 ms`, 6/6 PASS, critic `ACCEPT` 99/100; `v1–v2` `PARTIAL_NEGATIVE` preserved)** | [`SPEC_MID_R3_LTHAB_V3.md`](SPEC_MID_R3_LTHAB_V3.md) · [`SYNTHESIS_MID_R3_LTHAB_V3.md`](SYNTHESIS_MID_R3_LTHAB_V3.md) · [`SYNTHESIS_MID_R3_LTHAB_V2.md`](SYNTHESIS_MID_R3_LTHAB_V2.md) · [`SYNTHESIS_MID_R3_LTHAB.md`](SYNTHESIS_MID_R3_LTHAB.md) |
| **R4** | `fixation glo` | Local–global oddball dissociation (`LO` vs `GO`) in 5-area `Mid` | **QUALIFIED (`v1` zero-shot frozen `LiteR4Params`, 6/6 PASS, 10/10 keys, `H×O=+2.448 Hz`, critic `ACCEPT` 98/100)** | [`SPEC_MID_R4_GLO.md`](SPEC_MID_R4_GLO.md) · [`SYNTHESIS_MID_R4_GLO.md`](SYNTHESIS_MID_R4_GLO.md) |
| **R5** | `fixation oglo` | Omitted-stimulus paradigm (`OGLO`) with zero oracle flags and strict firewall | **QUALIFIED (`v2`, `n=20`, 6/6 PASS, 10/10 keys, `id_flip=+22.135 Hz`, `0/270` ab, critic `ACCEPT` 99/100; `v1` `PARTIAL_NEGATIVE` preserved)** | [`SPEC_MID_R5_OGLO_V2.md`](SPEC_MID_R5_OGLO_V2.md) · [`SYNTHESIS_MID_R5_OGLO_V2.md`](SYNTHESIS_MID_R5_OGLO_V2.md) · [`SYNTHESIS_MID_R5_OGLO.md`](SYNTHESIS_MID_R5_OGLO.md) |
| **R6** | `fixation fourglo` | Four-stimulus `GLO` sequence structure in 5-area `Mid` | **QUALIFIED (`v1` zero-shot frozen `EGMParams`, `6/6` PASS, `0/330` ab, `SSA=+4.583`, `Rep=+1.901`, `Nov=+4.948 Hz`, critic `ACCEPT` 94/100)** | [`SPEC_MID_R6_EGM.md`](SPEC_MID_R6_EGM.md) · [`SYNTHESIS_MID_R6_EGM.md`](SYNTHESIS_MID_R6_EGM.md) |
| **R7** | `fixation dms` | Delayed match-to-sample (`DMS`) working memory & motor choice in 5-area `Mid` | **QUALIFIED (`v2` `g_wm=25 pA`, `6/6` PASS, `0/660` ab, `max_r50=0.7904`, `y_ortho_acc=0.975`, `dt=0.05` `30/30`; `v1` `PARTIAL_NEGATIVE` preserved)** | [`SPEC_MID_R7_DMS_V2.md`](SPEC_MID_R7_DMS_V2.md) · [`SYNTHESIS_MID_R7_DMS_V2.md`](SYNTHESIS_MID_R7_DMS_V2.md) · [`SYNTHESIS_MID_R7_DMS.md`](SYNTHESIS_MID_R7_DMS.md) |
| **R8** | `fixation gdms` | Graded/generalized `DMS` (`GDMS`) in 5-area `Mid` | **QUALIFIED (`EGM-GWM`, `g_wm=25 pA`, `6/6` PASS, `0/600` ab, `rho=1.000`, `y_ortho_acc=0.975`, `cos_y=0.9999`, `dt=0.05` `36/36`)** | [`SPEC_MID_R8_GDMS.md`](SPEC_MID_R8_GDMS.md) · [`SYNTHESIS_MID_R8_GDMS.md`](SYNTHESIS_MID_R8_GDMS.md) |

## 4. Sequential Rung Progression (`Large` Tier, 7 Areas, `N = 315`, `jaxfne==0.5.20`)

| Rung | Task | Core Requirement | Status | Spec / Receipt |
|---:|---|---|---|---|
| **R1** | `fixation task` | Zero-shot 7-area closed-loop 2D fixation (`LiteR1Params` frozen, `dt = 0.1 ms`), `alpha = 0` bitwise parity, `V0–V3` | **QUALIFIED (`6/6` PASS, `10/10`, `err=0.4938`, `max_rate=14.79 Hz`, `dt=0.05` OK, `36.2 s`, critic `ACCEPT` 94/100)** | [`SPEC_LARGE_R1_FIXATION.md`](SPEC_LARGE_R1_FIXATION.md) · [`SYNTHESIS_LARGE_R1_FIXATION.md`](SYNTHESIS_LARGE_R1_FIXATION.md) |
| **R2** | `fixation flash` | Fixation + ascending `60 ms` flash transient `V1→V2→V4→TEO→LIP→FEF→PFC` | **QUALIFIED (`6/6` PASS, `9/9` keys, `10/10`, `t20=[10.8..67.9] ms`, all 6 hops `p_bonf=0.0117`, `78.1 s`, critic `ACCEPT` 96/100)** | [`SPEC_LARGE_R2_FLASH.md`](SPEC_LARGE_R2_FLASH.md) · [`SYNTHESIS_LARGE_R2_FLASH.md`](SYNTHESIS_LARGE_R2_FLASH.md) |
| **R3** | `fixation longterm habituation` | Continuous `16 s` non-reset `sSTD` habituation & recovery across 7 areas | **QUALIFIED (`v6`, `n=20`, `mg=0.30, fl=250 pA`, `6/6` PASS / `9/9` keys, `0/120` aborts, `20/20` `h_drop` all 7 areas, `rec=4.77–5.80 Hz`, `dt=0.05` `6/6` `0` ab; `v1–v5` preserved)** | [`SPEC_LARGE_R3_LTHAB_V6.md`](SPEC_LARGE_R3_LTHAB_V6.md) · [`SYNTHESIS_LARGE_R3_LTHAB_V6.md`](SYNTHESIS_LARGE_R3_LTHAB_V6.md) · [`SYNTHESIS_LARGE_R3_LTHAB_V5.md`](SYNTHESIS_LARGE_R3_LTHAB_V5.md) · [`SYNTHESIS_LARGE_R3_LTHAB_V4.md`](SYNTHESIS_LARGE_R3_LTHAB_V4.md) · [`SYNTHESIS_LARGE_R3_LTHAB_V3.md`](SYNTHESIS_LARGE_R3_LTHAB_V3.md) · [`SYNTHESIS_LARGE_R3_LTHAB_V2.md`](SYNTHESIS_LARGE_R3_LTHAB_V2.md) · [`SYNTHESIS_LARGE_R3_LTHAB.md`](SYNTHESIS_LARGE_R3_LTHAB.md) |
| **R4** | `fixation glo` | Local–global oddball dissociation (`LO` vs `GO`) in 7-area `Large` | **QUALIFIED (`v2`, `n=10`, `mg=0.30, e_lag=60 ms`, `6/6` PASS / `10/10` keys, `0/218` aborts, `H×O=+1.701 Hz`, `PFC GO=+2.700 Hz`, `V1 LO=+1.701 Hz`, `e_B=+0.2060` [unshifted `+0.1607`]; `v1` preserved)** | [`SPEC_LARGE_R4_GLO_V2.md`](SPEC_LARGE_R4_GLO_V2.md) · [`SYNTHESIS_LARGE_R4_GLO_V2.md`](SYNTHESIS_LARGE_R4_GLO_V2.md) · [`SYNTHESIS_LARGE_R4_GLO.md`](SYNTHESIS_LARGE_R4_GLO.md) |
| **R5** | `fixation oglo` | Omitted-stimulus paradigm (`OGLO`) with zero oracle flags and strict firewall in 7-area `Large` | **QUALIFIED (`v1`, `n=20`, `mg=0.30, om_lag=1`, `6/6` PASS / `10/10` keys, `0/270` aborts, `pt_AO=0.3137`, `pt_BO=0.3984`, `AO−NS=+1.806 Hz`, `BO−NS=+1.797 Hz`, `id_flip=+17.344 Hz`, `dt=0.05` `30/30` `0` ab)** | [`SPEC_LARGE_R5_OGLO.md`](SPEC_LARGE_R5_OGLO.md) · [`SYNTHESIS_LARGE_R5_OGLO.md`](SYNTHESIS_LARGE_R5_OGLO.md) |
| **R6** | `fixation fourglo` | Four-stimulus `GLO` sequence structure (EGM) in 7-area `Large` | **QUALIFIED (`v5`, `n=40`, `mg=0.32, kd=70`, `6/6` PASS, `0/630` ab, `max_r50=0.8929`, `LO=+3.854`, `sSTD abl=+2.413 p=4.50e-4`, `T_sel=+0.527`, `Rep=+3.416`, `Nov=+6.931`; `v1–v4` preserved)** | [`SPEC_LARGE_R6_EGM_V5.md`](SPEC_LARGE_R6_EGM_V5.md) · [`SYNTHESIS_LARGE_R6_EGM_V5.md`](SYNTHESIS_LARGE_R6_EGM_V5.md) · [`SYNTHESIS_LARGE_R6_EGM_V4.md`](SYNTHESIS_LARGE_R6_EGM_V4.md) · [`SYNTHESIS_LARGE_R6_EGM_V3.md`](SYNTHESIS_LARGE_R6_EGM_V3.md) · [`SYNTHESIS_LARGE_R6_EGM_V2.md`](SYNTHESIS_LARGE_R6_EGM_V2.md) · [`SYNTHESIS_LARGE_R6_EGM.md`](SYNTHESIS_LARGE_R6_EGM.md) |
| **R7** | `fixation dms` | Delayed match-to-sample (`DMS`, EGM-WM dwell-Schmitt) in 7-area `Large` | **QUALIFIED (`v1` zero-shot carryover, `mg=0.32, kd=70, g_wm=25 pA`, `6/6` PASS, `0/690` ab, `max_r50=0.7675`, `y_ortho_acc=0.975`, `wm_d100=+0.8752`, `wm_dist=+0.8189`, `dt=0.05` `30/30`)** | [`SPEC_LARGE_R7_DMS.md`](SPEC_LARGE_R7_DMS.md) · [`SYNTHESIS_LARGE_R7_DMS.md`](SYNTHESIS_LARGE_R7_DMS.md) |
| **R8** | `fixation gdms` | Graded/generalized `DMS` (`GDMS`, EGM-GWM) in 7-area `Large` | **QUALIFIED (`v1` zero-shot carryover, `mg=0.32, kd=70, g_wm=25 pA`, `6/6` PASS, `0/636` ab, `max_r50=0.8214`, `rho_d=1.000`, `rho_dpx=1.000`, `y_ortho_acc=1.000`, `cos_y=1.0000`, `dt=0.05` `36/36`)** | [`SPEC_LARGE_R8_GDMS.md`](SPEC_LARGE_R8_GDMS.md) · [`SYNTHESIS_LARGE_R8_GDMS.md`](SYNTHESIS_LARGE_R8_GDMS.md) |

## 5. Sequential Rung Progression (`Extra` Tier, 10 Areas, `N = 450`, `jaxfne==0.5.20`)

| Rung | Task | Core Requirement | Status | Spec / Receipt |
|---:|---|---|---|---|
| **R1** | `fixation task` | 10-area closed-loop 2D fixation (`dt = 0.1 ms`), `alpha = 0` bitwise parity, `V0–V3` | **QUALIFIED (`v2`, single delta `kp=320`, `6/6` PASS, `10/10`, `err=0.3922`, `CI [0.3251, 0.4592]`, `max_rate=14.96 Hz`, `dt=0.05` `err=0.3317`; `v1` `PARTIAL_NEGATIVE` preserved)** | [`SPEC_EXTRA_R1_FIXATION_V2.md`](SPEC_EXTRA_R1_FIXATION_V2.md) · [`SYNTHESIS_EXTRA_R1_FIXATION_V2.md`](SYNTHESIS_EXTRA_R1_FIXATION_V2.md) · [`SYNTHESIS_EXTRA_R1_FIXATION.md`](SYNTHESIS_EXTRA_R1_FIXATION.md) |

## 6. Shared Invariants

- **Strict sequential gate:** No rung `k+1` begins until rung `k` has a passing pre-execution spec review, passing receipts on disjoint dev seeds, inspected `V0–V3` visualizations, and independent post-execution `VERDICT: ACCEPT`.
- **Ephaptic terminology:** `ephaptic_field` is a lateral distance-weighted voltage coupling rule carried by the HDP registry (`Phi_i = alpha * sum_j M_ij (v_j - v_rest)` in `mV/ms`, injected as `C_pF * drive_bias` in `pA` with 1-step lag); every rung compares `alpha = 0.02 1/ms` against exact `alpha = 0.0` ablation.
- **Visualization contract (`manifests/visualization_contract.json`):** `V0` schematic + kernel, `V1` initial 1 s spontaneous raster, `V2` closed-loop trial raster + trajectory + readout, `V3` multi-seed summary atlas.
