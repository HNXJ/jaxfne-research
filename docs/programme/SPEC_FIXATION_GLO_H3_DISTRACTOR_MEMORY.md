# Pre-Execution Specification: Fixation-GLO Horizon III — Distractor-Resistant Contextual Memory (`Task D3`)

- **Protocol ID:** `FIXATION-GLO-HORIZON3-D3-V1`
- **Status:** **PROSPECTIVELY SEALED PRIOR TO EXECUTION**
- **Development Seeds ONLY:** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` (`seed 2026` is NEVER used in Horizon III).
- **Hard Holds Preserved:** `Fixation-OGLO` / zero omissions (`STIMULUS_OMITTED` never present), `zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`, **zero slot-index oracle** (no `pos == 0` / `pos == 2` hardcoding in any neural trace!).

---

## 1. Scientific Hypothesis
In Horizon II Block D (`fixation_glo_h2_contextual_computation_v1.json`), both `M5a_Additive_288` (`0.491`) and `M5b_Conjunctive_288` (`0.474`) failed `Task D3` (`nonadj_distractor_p1p3_xor_80_20`), where `p2` is an independent uninformative distractor (`H(p4|p2,p3) = 0.944`).

**Mechanistic hypothesis (zero slot-index oracle):**
The circuit already contains endogenous **Tsodyks–Markram synaptic depression (`x_std`)** in V1/V4 that:
- Recovers toward `x_std ≈ 1.0` during the 2 s ITI before `p1` (first stimulus of the sequence).
- Depresses substantially during `p1`, remaining low (`x_std < 0.70`) during distractor `p2` and probe `p3`.

Therefore, an **STD-gated onset-capture trace**:
$$\frac{dz_{\mathrm{onset}}}{dt} = -\frac{z_{\mathrm{onset}}}{\tau_{\mathrm{onset}}} + \alpha_{\mathrm{onset}} \cdot \bar{x}_{\mathrm{std}}^p \cdot r_{\mathrm{V4,norm}} \cdot (1 - z_{\mathrm{onset}})$$
naturally captures `p1` strongly while attenuating distractor `p2`, and paired with a **fast recency trace** `z_fast` ($\tau_{\mathrm{fast}} = 0.45\text{ s}$, strongly tracking `p3`), forms a **4-channel conjunctive dendritic coincidence basis** (`z_onset_A/B ⊗ z_fast_A/B`) that separates `(p1, p3)` across an intervening distractor `p2` with **zero slot-index oracle** and **zero `u_ab` bypass**.

---

## 2. Two-Stage Analytic-First Execution Plan

### Stage H3a — Analytic / Minimal-ODE Screen (`CPU < 5 s`, `DEV_SEEDS_8`)
- Tasks (`240` trials = `80 ep1 + 80 ep2 reversed + 80 ep3 neutral`, `i.i.d.` Bernoulli):
  - `D3_det` (`nonadj_distractor_p1p3_xor_det`, `p_rule = 1.0`)
  - `D3_80_20` (`nonadj_distractor_p1p3_xor_80_20`, `p_rule = 0.80`)
- Arms:
  1. `M2_Cond_1Step_Tracker` (2-entry EMA on `p3` — must stay `~0.50`)
  2. `M2_Cond_2Step_SufficientTable` (oracle-indexed 4-entry EMA on `(p1, p3)` — upper bound)
  3. `M2_TrainedMLP_RNN` (**strong matched-capacity nonlinear baseline:** 32-unit tanh hidden layer over concatenated `(p1, p2, p3)` sequence trained online by exact SGD/backprop after observing `p4` — addresses Horizon II's weak-RNN criticism!)
  4. `M5a_Ungated_Slow` (existing ungated `z_slow` RBF basis — negative control, `~0.50`)
  5. `M5c_STD_Onset_Conjunctive_ODE` (endogenous `x_std^p` onset gating × `z_fast`, **zero slot-index oracle!**)
- **Gate to enter Stage H3b:** `M5c_STD_Onset_Conjunctive_ODE` achieves `AUC_ep12 >= 0.75` on `D3_det` and `>= 0.62` on `D3_80_20` (both `p < 0.01` vs `null = 0.5`). If it fails, STOP and preserve the negative analytic result.

### Stage H3b — Full 288-Neuron Spiking `V1→V4→PFC` Validation (`DEV_SEEDS_8`, `dt = 2.0 ms`, `exact_exp`)
- Uses endogenous `x_std` (already evolving every `2 ms` inside `glo_full288.py`) and strictly delayed spiking `V4_S` readout (`zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`).
- Evaluates `M4_Static_288`, `M5_Frozen_Ep1_288`, `M5_OnlineReplay_288` (both unpermuted and replayed-stream AUCs), `M5a_Additive_288`, `M5c_STD_Onset_288_0ms`, and `M5c_STD_Onset_288_80ms` (per-seed independent jitter!).
- Reports physiological firing rates (`PFC_E < 30 Hz`), plasticity rate shift (`< 15%`), and paired contrasts vs `M2_Cond_1Step_Tracker`, `M5a_Additive_288`, `M5_OnlineReplay_288` (unpermuted), and `M2_TrainedMLP_RNN`.
