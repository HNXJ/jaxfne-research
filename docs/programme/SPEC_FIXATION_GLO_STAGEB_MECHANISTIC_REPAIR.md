# Pre-Registered Specification: Fixation-GLO Stage B Mechanistic Repair & Conditional-Sequence Discrimination

- **Protocol ID:** `FIXATION-GLO-STAGEB-V1`
- **Baseline:** `HNXJ/jaxfne-research@dev` (`8a905ca6` + Stage A receipt `results/fixation_boat/fixation_glo_stageA_discrimination_v1.json`)
- **Execution Authority:** `jaxfne==0.5.17`
- **Development Seeds (ONLY):** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` (`n = 8`, `df = 7`)
- **Hard Firewalls (Non-Negotiable):**
  - `seed_2026_executed = false` (`held_out_seed_2026_untouched = true`)
  - `zero_omissions_verified = true` (`oglo_omission_firewall_intact = true`)
  - `k_v_neural_arms = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`
  - Preserve all prior negative/bounded results verbatim (`Stage A`, `P4`, `phase6`, `phase7`).

---

## Mechanistic Rationale (From Stage A + P4 Evidence)

1. **Closed-loop autonomy:** Stage A Module 2 proved that eliminating the $A=0.25$ dead-zone via tonic bias (`C4_TGM`) raised `beta=0.50` (`0.836 -> 0.878`) and `p2` force-noise (`0.316 -> 0.794`), but its `41.1°` phase lag (vs `C2` `23.4°`) destabilized `beta=0.00` (`0.217`) and `m=2.0` (`0.097`). Increasing the derivative-to-proportional opponent weight ratio (`W[:, 4:12]` vs `W[:, 0:4]`) shifts the controller's lead zero $\omega_z = K_p / K_d$ downward, directly adding phase lead at `1–2 Hz` without any velocity oracle (`k_v = 0.0`).
2. **Computational contribution of neural sequence plasticity:** Stage A Modules 1 & 3 proved `M2`'s scalar `D3` rate carries zero carrier-free anticipatory context (`AUC = 0.500–0.506`, `d' = -0.196` vs static `M3c` `d' = +0.120`). Peer `P4` showed 3-area plastic `PFC` (`M5a = 0.659`) beats constant carrier (`M1 = 0.487`) and static `PFC` (`M4 = 0.000`), while a 1-DOF marginal leaky tracker (`M2_1DOF = 0.677`) still slightly edges out `M5a` on stationary single-polarity blocks because marginal $P(p_4 = B) \neq 0.5$ alone suffices. On a **balanced interleaved conditional-sequence task** (`50% AAAB / 50% BBBA` -> `50% AAAA / 50% BBBB`, marginal $P(p_4 = B) \equiv 0.50$), any 1-DOF marginal tracker or constant carrier has zero conditional information, isolating genuine `p1..p3 -> p4` conditional sequence learning.

---

## Part B1 — Autonomous Spiking Lead-Tonic Opponent Controller (`C4_LeadTonic`, `k_v = 0.0`)

- **Architectural Repair:** Symmetric opponent weights `W_sym` with proportional scale `0.70×` (`W[:, 0:4]`), derivative ON/OFF scale `2.40×` (`W[:, 4:12]`), and uniform supra-rheobase tonic bias `b_tonic = 0.65`.
- **Evaluations (`DEV_SEEDS_8`):**
  1. Open-loop describing function (`f ∈ {0.5, 1.0, 2.0, 4.0} Hz`, `A ∈ {0.25, 1.00}`) + exact phase margins across all 5 plant regimes.
  2. 5-regime closed-loop ladder (`8 seeds × 200 trials`, `tot_steps = 381`, `k_v = 0.0`): `beta=0.50`, `beta=0.05`, `beta=0.00`, `m=2.0`, `d=40ms` comparing `C2_Causal_Filtered_PD`, `C4_Original`, and `C4_LeadTonic`.
  3. Delay stability sweep (`d ∈ {0, 20, 40, 80, 120, 160, 200} ms` at `beta=0.15`, `8 seeds × 40 trials`).
  4. Distinct-factor `2×2` `p2` dissection (`pos_kick_orig` vs `force_noise` × `zero_grace_orig` vs `settle_st175`) comparing `T2_orig` vs `C4_LeadTonic`.
- **Frozen Acceptance Criteria (Part B1):** `C4_LeadTonic` achieves `phase_lag_2Hz <= 28°`, dead-zone eliminated (`gain(A=0.25) > 0`), and valid fixation rate `>= 0.90` on **all 5 regimes** (`beta=0.50, 0.05, 0.00, m=2.0, d=40ms`) with `k_v = 0.0` and `|Δr| = 0.0` visual-mechanical leakage.

---

## Part B2 — Balanced Interleaved Conditional Sequence Discrimination (`s_est`-Free, `zero_u_ab_oracle_in_pfc = true`)

- **Task (`240` trials/seed, `DEV_SEEDS_8`, zero omissions):**
  - `ep1` (`80` trials): `50% AAAB / 50% BBBA` (alternation rule; marginal $P(p_4 = B) = 0.50$).
  - `ep2` (`80` trials): `50% AAAA / 50% BBBB` (repetition rule; marginal $P(p_4 = B) = 0.50$).
  - `ep3` (`80` trials): `50/50` independent random control (`AAAA, AAAB, BBBA, BBBB`).
- **Arms (`p4 = 22.0`, `s_est`-free readout):**
  - `M0_Reactive_Only` (zero context),
  - `M1_Constant_Carrier` (fixed DC bias),
  - `M2_1DOF_LeakyTracker` (1-DOF marginal `p4_dir` exponential moving average, `α = 0.15`),
  - `M4_Static_3Area_PFC` (unplastic 3-area spiking `PFC`, `W_p` frozen),
  - `M5a_Plastic_3Area_PFC_0ms` (plastic 3-area spiking `PFC`, `W_p @ h_pre`, `tau_iti = 0.25 s`, `0 ms` jitter),
  - `M5a_Plastic_3Area_PFC_80ms` (same under `80 ms` timing jitter).
- **Frozen Acceptance Criteria (Part B2):**
  1. Marginal parity check: `|P(p4=B) - 0.50| <= 0.05` in both `ep1` and `ep2`, and `M2_1DOF_LeakyTracker` directional ROC-AUC sits near chance (`<= 0.58`).
  2. `M5a_Plastic_3Area_PFC_0ms` AND `M5a_Plastic_3Area_PFC_80ms` strictly outperform `M2_1DOF_LeakyTracker`, `M4_Static_3Area_PFC`, and `M1_Constant_Carrier` on BOTH valid fixation rate and directional ROC-AUC (`95%` $t$-CI strictly `> 0`, `exact_sign_flip_p_two_sided < 0.05`, `>= 7/8` seeds positive).

---

## Output & Registration
- Output receipt: `results/fixation_boat/fixation_glo_stageB_mechanistic_repair_v1.json` (registered in `manifests/lineage_registry.json`).
- Independent non-writer critic required before Stage C closure.
