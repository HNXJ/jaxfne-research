# Fixation-OGLO & Unified 4-Task Suite (Automata R1-R6) — Specs & Provenance

Authoritative documentation and specs:

- `docs/programme/HANDOUT_FIXATION_AUTOMATA_SEAL_2026-12-25.md`
- `docs/programme/SYNTHESIS_FIXATION_AUTOMATA_V6.md`
- `docs/programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md`
- `works/fixation-oglo/info/reproduce_fixation_oglo_10seeds_0519.py` (10-seed CPU `jaxfne>=0.5.19` reproducibility runner, disjoint seeds `[1001..1010]`)
- `works/fixation-oglo/data/fixation_oglo_0519_10seed_reproducibility.json` (verified receipt, `max_rel_diff = 0.0`, `passed = true`)
- `docs/subprojects/omission-techtree/TECH_TREE.md` (4-tier × 8-rung `AdexEph TFNE` omission tech tree)
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R1_FIXATION.md` (Lite Rung 1 `fixation task` qualification: 6/6 gates PASS, `succ = 10/10`, `err = 0.4733`, `max_rel_diff = 0.0`)
- `works/fixation-oglo/info/run_techtree_lite_r1_fixation.py` & `works/fixation-oglo/data/techtree_lite_r1_fixation_v1.json`
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R2_FLASH.md` (Lite Rung 2 `fixation flash` qualification: 6/6 gates PASS, `succ = 10/10`, `err = 0.4379`, `dR = 19.10/17.92/17.50 Hz`, `t20 = 13.6/22.5/32.1 ms`, `max_rel_diff = 0.0`)
- `works/fixation-oglo/info/run_techtree_lite_r2_flash.py` & `works/fixation-oglo/data/techtree_lite_r2_flash_v1.json`
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R3_LTHAB.md` (Lite Rung 3 `fixation longterm habituation` `v4b`: 6/6 gates / 9/9 sub-gates PASS, `succ = 10/10`, `err = 0.2137`, `H_drop = 3.80/4.40/3.75 Hz`, `Rec = 3.54/4.42/3.38 Hz`, `max_rel_diff = 0.0`)
- `works/fixation-oglo/info/run_techtree_lite_r3_lthab.py` & `works/fixation-oglo/data/techtree_lite_r3_lthab_v1.json`
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R4_GLO.md` (Lite Rung 4 `fixation glo` `v2`: 6/6 gates / 10/10 gate keys PASS, `V1 LO_mean = +1.37 Hz`, `PFC GO_mean = +2.75 Hz`, `Interac = +1.63 Hz`, `max_rel_diff = 0.0`; `v1` negative receipt preserved)
- `works/fixation-oglo/info/run_techtree_lite_r4_glo.py`, `works/fixation-oglo/data/techtree_lite_r4_glo_v2.json` & `works/fixation-oglo/data/techtree_lite_r4_glo_v1.json`
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R5_OGLO.md` (Lite Rung 5 `fixation oglo` **QUALIFIED** `v9`, `n=20`: strict `10/10` noncompensatory PASS, `270/270` `0` aborts, `dt=0.05` `n=6` PASS, `id_flip = +16.82 Hz`, `NoStim p_temp = 0.0060`, `AAAA_std I_om_A = 12.58 pA`; `v1–v8` preserved verbatim)
- `works/fixation-oglo/info/run_techtree_lite_r5_oglo.py` & `works/fixation-oglo/data/techtree_lite_r5_oglo_v{1,2,3,4,5,6,7,8,9}.json`
- `docs/subprojects/omission-techtree/SYNTHESIS_LITE_R6_FOURGLO.md` (Lite Rung 6 `fixation fourglo` **PARTIAL_NEGATIVE**, `v1–v3` preserved verbatim, `60` disjoint seeds, `v3` `4/6` PASS & `300/300` `0` aborts, zero waivers; `R7` remains `LOCKED`)
- `works/fixation-oglo/info/run_techtree_lite_r6_fourglo.py` & `works/fixation-oglo/data/techtree_lite_r6_fourglo_v{1,2,3}.json`
