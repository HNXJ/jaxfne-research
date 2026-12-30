"""LANSA P28: the image solution satisfies the boundary conditions, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p28 = pytest.importorskip("run_lansa_p28_surface_and_effects")
p20 = p28.p20
PIA = p20.PIA * p28.p22.DEPTH


def potential(name, z, operator, src=-0.3, rho=0.4):
    with p28.medium(name):
        return p20.transfer(np.asarray(z), np.full((1, 1), src), np.array([1e-3]), np.array([rho]), operator)[0, :, 0]


@pytest.mark.parametrize("operator", p20.OPERATORS)
def test_potential_and_normal_current_are_continuous_at_the_pia(operator):
    h = 1e-5
    below, at, above = potential("csf", [PIA + h, PIA, PIA - h], operator)
    assert below == pytest.approx(at, rel=1e-3) and above == pytest.approx(at, rel=1e-3)
    lo = potential("csf", [PIA + h, PIA + 2 * h], operator)
    hi = potential("csf", [PIA - h, PIA - 2 * h], operator)
    assert p20.SIGMA * (lo[1] - lo[0]) == pytest.approx(-p28.SIGMA_CSF * (hi[1] - hi[0]), rel=1e-2)


def test_uniform_medium_is_the_earlier_field_and_the_patch_is_undone():
    real = p20.transfer
    z = np.linspace(PIA, 0.7, 9)
    want = real(z, np.full((1, 1), -0.3), np.array([1e-3]), np.array([0.4]), "lsa")[0, :, 0]
    assert np.array_equal(potential("uniform", z, "lsa"), want)
    assert p20.transfer is real and p28.IMAGE["csf"] == pytest.approx(-0.713, abs=1e-3)
    assert np.all(potential("csf", z, "lsa") < want)


def fake(ab_csf=0.5, effect=-0.4, noise=0.01):
    rng = np.random.default_rng(3)

    def arm(name):
        def one(med, m):
            ab = ab_csf if (med, m) == ("csf", "none") else 0.0 if m == "none" else 0.8
            return {"r_ab": ab + 0.01 * rng.normal(), "r_gm40": 0.5 + (effect if name in p28.EFFECTS else 0) + noise * rng.normal()}
        return {"scores": {f"{med}/{s}/{o}/{m}": one(med, m) for med in p28.IMAGE for s in p28.p27.SOURCES for o in p20.OPERATORS for m in p28.p27.MONTAGES}, "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}}
    return [{"arms": {a: arm(a) for a in p28.ARMS}} for _ in p28.SEEDS]


def test_rules_can_go_either_way():
    v = p28.analyse(fake())["verdict"]
    assert v["S1"]["none"]["r_ab"] == "present" and v["S2"] == "raised" and set(v["S3"]["csf"].values()) == {"holds"}
    v = p28.analyse(fake(ab_csf=-0.1, effect=0.1))["verdict"]
    assert v["S1"]["none"]["r_ab"] == "not shown" and v["S2"] == "not shown" and set(v["S3"]["uniform"].values()) == {"not shown"}
