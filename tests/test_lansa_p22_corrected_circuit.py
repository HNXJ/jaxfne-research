"""LANSA P22: the parts that P21 did not already test."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402


def test_holm_matches_a_worked_example() -> None:
    assert np.allclose(p22.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_context_managers_restore_the_shared_tables() -> None:
    depths, soma = dict(p22.sgf.LAYER_DEPTH_BOUNDS_MM), dict(p20.SOMA_UM)
    with p22.deep_layers(), p22.same_soma(True):
        assert set(p20.SOMA_UM.values()) == {17.0}
        assert p22.sgf.LAYER_DEPTH_BOUNDS_MM["D"][1] == depths["D"][1] * 1.75
    assert (p22.sgf.LAYER_DEPTH_BOUNDS_MM, p20.SOMA_UM) == (depths, soma)


def test_kinetics_keep_charge_or_peak() -> None:
    """At low frequency equal charge gives equal power; at fixed peak SST loses charge and superficial PV gains it."""
    pops = [f"{lay}_{ct}" for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")]
    rates = {p: (5.0 if p.endswith(("PV", "SST")) else 0.0) for p in pops}
    k_in = {(p, lay): 10.0 for p in pops for lay in "SMD"}
    real, p20.in_degrees = p20.in_degrees, lambda sp: k_in
    try:
        ref, charge, peak = (p22.input_spectra(None, rates, a) for a in ("base", "kinetics_charge", "kinetics_peak"))
    finally:
        p20.in_degrees = real
    f = int(np.argmin(p20.FREQS))
    assert np.allclose(charge[:, 2:, f], ref[:, 2:, f], rtol=0.12)
    assert np.all(peak[:, 3, f] < 0.3 * ref[:, 3, f]) and peak[0, 2, f] > 1.8 * ref[0, 2, f] and peak[2, 2, f] < ref[2, 2, f]


def test_seeds_are_new_and_draw_their_own_dendrites() -> None:
    assert not set(p22.SEEDS) & set(p21.SEEDS)
    counts = {f"{lay}_{ct}": 3 for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")}
    a, b = (p22.geometry({"counts": counts}, s) for s in p22.SEEDS[:2])
    assert not np.allclose(a["D"]["L"], b["D"]["L"])
