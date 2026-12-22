# Adversarial Peer Review — Claude Opus CLI Critique of 5-Area Stage 1 Proposal (2026-12-21)

**Reviewer:** Claude Opus (via `claude -p --model opus`, CLI v2.1.349)
**Baseline Reviewed:** `dev@f13f72bc` (numbers supplied from 3-area confirm v1 & 5-area Stage 0 receipts)
**Status:** **ACCEPTED & ADOPTED** — original Gemini Stage 1 proposal rejected and replaced before execution.

---

## Verbatim Core Objections from Claude Opus

1. **Misread ceiling miss (`p4` ramp vs static level):** `A5_M0_SensoryGated` also exceeds `20 Hz` (`20.47 Hz`), so the overshoot is a substrate/chain buildup (`active p1–4 mean = 16.80 Hz` vs `p4 = 21.00 Hz`). Targeting `15–18 Hz` to fix a `0.3–1.0 Hz` miss is a `15–28%` overcorrection that mechanically shrinks raw-Hz omission effects. Must report **position-resolved PFC E rates (`p1–p4`)** and **baseline-normalized effects (`Δ / arm baseline`)**.
2. **Holm discrete-floor cap for locked `OGLO5_CONF_SEEDS_8`:** At `n = 8` seeds, two-sided exact sign-flip floor is `2/256 = 0.0078125`. Any confirmation family with `m >= 7` primary contrasts cannot clear `p_Holm < 0.05` (`7/128 = 0.05469`). **Cap future confirmation families at `m <= 6`** (`6/128 = 0.046875 < 0.05`).
3. **Feedforward trim (`FEF→PFC: 2.8 → 2.5`) > PFC inhibition increase (`1.30 → 1.40`):** `FEF→PFC` is the parameter introduced by the 5-area extension; `PFC inh_scale` alters the local gain under `quad_gain`/`h_tilde`. Make `FF2p5` the principal delta (rate-only selection rule: smallest change bringing intact `p4 PFC E <= 19 Hz`) and `INH1p40` a sensitivity-only arm.
4. **Reject `FB_SCALES_5` propagation arm:** Scalar AMPA feedback carries rate, not prediction, and tuning feedback until `V4`/`V1` carry omission signals risks target-seeking behind the blind firewall. **Deferred.**
5. **Tempo-transfer falsifier on the phenomenological clock:** Run `A1` at an off-tempo SOA (`400 ms` stim / `400 ms` delay = `800 ms` SOA, `1.25 Hz` stimulus rate) with `f_osc` frozen at `1.00 Hz`. If `O_del` collapses like `M2`, the current "prediction" is a hard-coded clock, motivating an input-entrained / phase-resetting oscillator in a future stage.

---

## Disposition Table

| Opus Objection | Action Taken in Stage 1 (`SPEC_FIXATION_OGLO_5AREA_STAGE1_V1.md`) |
|---|---|
| `p4` ramp + normalized metrics | **Adopted:** Added `mean_rates_by_pos_intact_hz` (`p1..p4` for all 5 areas) and `normalized_by_p1p4_E` (`O_fx / E`, `O_del / E`, `O_id / E`) |
| `m <= 6` Holm cap | **Adopted:** Pre-registered Stage 1 primary contrast set capped at `m <= 6`; recorded as hard rule for future `OGLO5_CONF_SEEDS_8` spec |
| `FF 2.8 → 2.5` principal, `INH 1.40` sensitivity | **Adopted:** `A1` (`M1, FF=2.5`), `A2` (`M0, FF=2.5`), `A3` (`M1, INH=1.40` sensitivity only) |
| Defer `FB_SCALES_5` | **Adopted:** Removed completely from Stage 1 |
| Off-tempo SOA falsifier (`800 ms`, `f_osc=1.00 Hz`) | **Adopted:** `A4` (`M1, FF=2.5, 400/400 ms` SOA) |
| `A0` reproducibility re-run | **Dropped per Opus:** Stage 0 `fixation_oglo_5area_stage0_v1.json` already sealed at `f13f72bc`; defaults untouched |
