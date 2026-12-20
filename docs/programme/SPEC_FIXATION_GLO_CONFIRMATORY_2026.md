# Prospectively Frozen Confirmatory Protocol: Fixation-GLO (`seed 2026`, UNEXECUTED)

- **Protocol ID:** `FIXATION-GLO-CONFIRMATORY-2026-V1`
- **Status:** **PROSPECTIVELY FROZEN — UNEXECUTED (Awaiting Explicit Owner Authorization)**
- **Hard Holds Preserved:**
  - `seed 2026` remains strictly **LOCKED** until explicit owner sign-off on this protocol.
  - `Fixation-OGLO` and the **omission firewall** (`zero_omissions_verified = true`) remain strictly **LOCKED**.
  - `k_v_neural_arms = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`.
  - No parameter retuning after `seed 2026` execution.

---

## 1. Development Evidence Summary (`DEV_SEEDS_8 = [2018..2025]`)

1. **Stage A (`fixation_glo_stageA_discrimination_v1.json`, `ec1677b9`, Auditor `ACCEPT`):**
   - **Carrier confound falsified (Module 1):** Removing `s_est` collapses `U3c` from `AUC = 0.733` (`std_pk = 0.049`) to `0.500` (`std_pk = 0.148`); `M2` `D3` carries zero carrier-free anticipatory signal (`U2_CF = 0.500`, `U2_PopCV = 0.506`).
   - **Phase-lag bottleneck identified (Module 2):** Eliminating dead-zone alone (`C4_TGM`, `phase_lag = 41.1°`) improved `beta=0.50` (`0.878`) and `p2` force-noise (`0.794`), but destabilized `beta=0.00` (`0.217`) and `m=2.0` (`0.097`).
   - **Variance-normalized discrimination (Module 3):** `M2_orig` (`var = 15.51 Hz²`) degraded noise-normalized `d' = -0.196` (`AUC = 0.461`) vs static `M3c` (`var = 0.09 Hz²`, `d' = +0.120`, `AUC = 0.556`); `0.25×` LR damping cut variance `5.7×` (`2.71 Hz²`) and recovered raw Hz (`+0.500`) without beating `M3c` on AUC (`0.540`).
2. **Stage B (`fixation_glo_stageB_mechanistic_repair_v1.json`):**
   - **Part B1 (`C4_LeadTonic`, `k_v = 0.0`, `prop=0.70, deriv=2.40, tonic=0.65`):** Substantially improved autonomous spiking fixation across all 5 regimes (`beta=0.50: 0.961`, `beta=0.05: 0.909`, `beta=0.00: 0.899`, `m=2.0: 0.815`, `d=40ms: 0.926`) and held **`0.900–0.928` out to `200 ms` delay** (`0.903` vs `C4_Orig 0.484`). *Honest boundary:* `phase_lag_2Hz = 34.6°` (above `28°` target) and `beta=0.00` (`0.899`) / `m=2.0` (`0.815`) remained below `0.90`.
   - **Part B2 (Balanced Interleaved Conditional Sequence, `marginal P(p4=B) = 0.50`, `s_est`-free):** `M1` (`AUC=0.500, valid=0.506`), `M2_1DOF` (`AUC=0.500, valid=0.537`), and `M4_Static` (`AUC=0.500, valid=0.765`) sat at chance, while `M5a_Plastic_3Area_PFC` achieved `AUC = 1.000`, `peak_r = 0.0532` (`-42%`), `valid_r010 = 1.000` (`0 ms`) and `0.992` (`80 ms` jitter). *Honest caveat:* Part B2 used the reduced per-slot `W_p @ h_pre` readout; confirmatory testing must verify the same conditional-sequence separation in the full 288-neuron spiking `V1->V4->PFC` hierarchy.

---

## 2. Frozen Confirmatory Protocol (Single-Pass on Held-Out `seed 2026`)

1. **Confirmatory Arm 1 (Autonomous Spiking Control, `k_v = 0.0`, `200` trials/regime):**
   - Evaluate frozen `C4_LeadTonic` (`prop=0.70, deriv=2.40, tonic=0.65`) vs `C4_Original` and `C2_Causal_Filtered_PD` on all 5 regimes (`beta=0.50, 0.05, 0.00, m=2.0, d=40ms`) + `200 ms` delay sweep.
   - **Pass criterion:** `C4_LeadTonic` beats `C4_Original` on all 5 regimes (`>= 0.80` on `m=2.0`, `>= 0.88` on `beta=0.00`, `>= 0.90` on `beta=0.50/0.05/d=40ms` and `200 ms` delay) with `|Δr| = 0.0` visual-mechanical leakage.
2. **Confirmatory Arm 2 (Balanced Interleaved Conditional Sequence in Full 288-Neuron Spiking Hierarchy, `s_est`-free, `zero_u_ab_oracle_in_pfc = true`):**
   - Evaluate `M0_Reactive`, `M1_Constant_Carrier`, `M2_1DOF_LeakyTracker`, `M4_Static_3Area_PFC`, and `M5a_Plastic_3Area_PFC` (`0 ms` & `80 ms` jitter) on `240` trials (`ep1: 50% AAAB/BBBA`, `ep2: 50% AAAA/BBBB`, `ep3: random`, zero omissions).
   - **Pass criterion:** `M2_1DOF` and `M1` sit at chance (`AUC <= 0.58`), while `M5a_Plastic_3Area_PFC` achieves `AUC >= 0.70` and strictly reduces `peak_r` below `M0`, `M1`, `M2_1DOF`, and `M4_Static` at both `0 ms` and `80 ms` jitter.
