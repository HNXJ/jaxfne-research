"""Read-only Phase 7 summary demo for G-LANSA and G-FIXATION-GLO."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    lansa = json.loads(
        (ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase7_fable_p0_v1.json").read_text(encoding="utf-8")
    )
    fix = json.loads(
        (ROOT / "results" / "fixation_boat" / "fixation_glo_phase7_fable_p0_v1.json").read_text(encoding="utf-8")
    )
    assert fix["seed_2026_locked"] is True
    assert fix["omissions_excluded"] is True

    h3_g = lansa["part1_surrogates_8seed"]["arms"]["H3_Grating_C0p8"]["summary"]
    a10 = lansa["part1_surrogates_8seed"]["arms"]["A10_ConductanceOnly_tau2_w2p903"]["summary"]
    print(
        f"LANSA Phase 7: H3_Grating raw D/S={h3_g['raw_D_over_S_ab']['mean']:.3f}, "
        f"rate-norm D/S={h3_g['rate_norm_D_over_S_ab']['mean']:.3f}, "
        f"A10 excess_ab_D={a10['excess_ab_vs_poisson_D']['mean']:.3f}x"
    )
    p4_22 = fix["part1_causal_pulse4_dose_response"]["dose_response"]["p4_22"]["arms"]
    df = fix["part2_measured_describing_function"]
    print(
        f"Fixation-GLO Phase 7: U2={p4_22['U2_Plastic_RNN_PostDecoder']['valid_rate']['mean']:.3f} vs "
        f"U3c={p4_22['U3c_Constant_Carrier_SameReadout']['valid_rate']['mean']:.3f}, "
        f"C4_Symmetrized bias={df['C4_Symmetrized_Spiking_ON_OFF']['f_2.0Hz']['A_1.0']['dc_bias']:.4f}, "
        f"gain={df['C4_Symmetrized_Spiking_ON_OFF']['f_2.0Hz']['A_1.0']['gain_mag']:.3f}"
    )
    print("DEMO_PASS")


if __name__ == "__main__":
    main()
