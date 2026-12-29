# Tier 1 Lite Rung 6 — `fixation fourglo` Fundaid (Hybrid-to-Zero) Diagnostic Specification

**Author:** HN  
**Status:** `SEALED_DIAGNOSTIC` (`HYBRID_DIAGNOSTIC` — never counts as `QUALIFIED` for `R6` or unlocks `R7`)  
**Base commit:** `HNXJ/jaxfne-research@dev@8d5218a2` (preserves `v1–v3` receipts verbatim at `f5a50056`)  
**Diagnostic seeds:** `FUNDAID_DIAG_SEEDS_8 = [14381..14388]` (strictly disjoint from `v1–v3` `[14321..14380]`, `R1–R5` `[14101..14320]`, pilots `[14135..14138]`, locked confirmatory `[14127..14134]`, and reserved future qualification seeds `[14401..14420]`).  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero stimulus/condition/slot/future-step oracles · `g_om_pA = 0.0` · `g_fb = 0.0`.

## Claim Card (`ocma-automata`)
1. **Already done?** No. `v1–v3` (`60` seeds, `990` trials) tested the bare `AdexEphNetwork("lite")` `PFC(M)` tracker and hit `PARTIAL_NEGATIVE` (`v3`: `4/6` PASS, `300/300` `0` aborts; `R6-G2` and `R6-G4` False). No hybrid-to-zero platform ladder exists on any branch.
2. **Replication.** Unit of replication: independent network seed (`n = 8` `[14381..14388]`, exploratory diagnostic — NOT confirmatory). Estimands: `aborts`, `ExpCh LO V1_ch(AAAB - AAAA)`, `ExpCh LO sSTD abl (Full - NoSTD)`, `Pure SSA V1_ch(DCBA - AAAA)`, `Rep GO PFC(AAAA - AAAB)`, `Nov GO PFC(AAAC - AAAB)`, `T[A,B] - mean_off`, `NoStim yh_max / e_sum`.
3. **Controls first.** Exact `FundaidConfig(0, 0, 0, 0)` bitwise parity test against frozen `run_adexeph_fourglo_trial` (`v3`); `NoStim` null control; `NoCtx` and `Static-STD` ablations at every ladder point.
4. **What would prove it wrong:**
   - If Phase 0 `λ = (1, 1, 1, 1)` fails to pass `R6-G1..R6-G4` directions (`0` aborts, `Rep GO > +1.5 Hz`, `Nov GO > +2.0 Hz`, `ExpCh LO > +2.0 Hz`), the defect lies in the **readout/paradigm/comparator**, not in the base circuit.
   - If Phase 1 leave-one-out (`λ_k = 0`) leaves all gates intact for platform `k`, then platform `k` is **not** a missing mechanism.
   - A platform whose removal collapses a gate identifies the exact minimal missing biophysical component to replace cleanly in a future un-aided `v4` (`λ = 0`).
5. **What this test cannot see.** `n = 8` exploratory power cannot establish final `n = 20` significance (`R6` stays `PARTIAL_NEGATIVE` until an un-aided `λ = (0,0,0,0)` replacement passes `6/6` on `[14401..14420]`).

## 1. The Four Zero-Oracle Fundaid Platforms (`λ_k ∈ [0, 1]`)

| Platform | Parameter | Operator (`λ_k = 0` = exact `v3`) | Biophysical Replacement Target |
|---|---|---|---|
| **`F1` Gaze-Clamp** | `l_gaze` | `g_hold = 1.0 - l_gaze * min(1, 2 * sum(e_prev)) * 0.85`; scales `act *= g_hold` | SC/BG fixation-hold inhibitory gating of `PFC(S)→PFC(D)` bleed |
| **`F2` Slow Hierarchical Buffer** | `l_mem` | `r_buf_f` = causal `tau=0.16 s` filter over `9` E/ch feedforward pool `V1(S)+V4(M)+PFC(M)`; `r_ctx_eff = (1 - l_mem) * r_pfc_f + l_mem * r_buf_f` | Larger `PFC(M)` pool / NMDA-Ca²⁺ plateau / astrocyte slow trace |
| **`F3` Phasic Surprise Precision** | `l_mod` | `m_gain = 1.0 + l_mod * 2.5 * p_pred`; `g_ctx_eff = g_ctx_pA * m_gain`; `e_neg` scaled by `(1.0 + l_mod * 1.0)` | Phasic LC-NE / ACh precision gain on mismatch |
| **`F4` Matched Global `sSTD` Tone** | `l_std` | `x_static_eff = (1 - l_std) * 0.65 + l_std * 0.77` (channel-agnostic empirical mean `x_syn_mean_active`) | Diagnostic tone matching (separates temporal depression vs tonic shift) |

## 2. Ladder Design
- **Phase 0 (Full Hybrid):** `λ = (1, 1, 1, 1)`
- **Phase 1 (Leave-One-Out Sensitivity):** `(0, 1, 1, 1)`, `(1, 0, 1, 1)`, `(1, 1, 0, 1)`, `(1, 1, 1, 0)`
- **Phase 2 (Annealing):** progressive reduction `1.0 → 0.7 → 0.4 → 0.2 → 0.0` of the critical platform(s) identified in Phase 1 (executed as a follow-up step once Phase 1 ranks `{F1..F4}`).
- **Baseline reference:** `(0, 0, 0, 0)` (exact `v3` on `[14381..14388]`).
