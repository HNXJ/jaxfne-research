"""LANSA P29: the fluid layer obeys its boundary conditions and limits at every thickness, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p29 = pytest.importorskip("run_lansa_p29_fluid_thickness_and_counts")
p20, p28 = p29.p20, p29.p28
PIA = p20.PIA * p29.p22.DEPTH


def potential(z, src=(-0.3, 0.2), sign=(1.0, -1.0), rho=0.4):
    return p20.transfer(np.asarray(z), np.asarray(src)[None], np.array([1e-3]), np.array([rho]), "lsa")[0] @ np.asarray(sign)


@pytest.mark.parametrize("mm", p29.THICKNESS_MM)
def test_boundary_conditions_at_every_thickness(mm):
    h = 1e-5
    with p29.fluid(mm):
        lo, hi = potential([PIA, PIA + h]), potential([PIA - h, PIA - 2 * h])
        top = potential([PIA - mm + h, PIA - mm])
        with pytest.raises(ValueError):
            potential([PIA - mm - 0.01])
    assert hi[0] == pytest.approx(lo[0], rel=2e-2)
    assert p20.SIGMA * (lo[1] - lo[0]) == pytest.approx(-p28.SIGMA_CSF * (hi[1] - hi[0]), rel=5e-2)
    assert abs(top[0] - top[1]) < 1e-2 * abs(lo[1] - lo[0])
    assert p28.LAYER_MM == 1.0


def test_thickness_moves_the_potential_from_insulator_to_open_fluid():
    z = np.linspace(PIA, PIA + 1.0, 8)
    out = {}
    for name in ("insulator", "csf"):
        with p28.medium(name):
            out[name] = potential(z)
    for mm in (1e-4, *p29.THICKNESS_MM, 50.0):
        with p29.fluid(mm):
            out[mm] = potential(z)
    far = [np.abs(out[mm] - out["csf"]).max() for mm in (1e-4, *p29.THICKNESS_MM, 50.0)]
    assert far == sorted(far, reverse=True) and far[-1] < 1e-3 * far[0]
    assert np.allclose(out[1e-4], out["insulator"], rtol=3e-2, atol=1e-3 * np.abs(out["insulator"]).max())


@pytest.mark.parametrize("mm", (*p29.THICKNESS_MM, 1.0))
def test_the_shank_ends_at_the_top_of_the_fluid(mm):
    refs, montages = p29.thin(mm)
    z = np.concatenate([p20.CHANNELS, refs]) * p29.p22.DEPTH
    weight = np.eye(p28.N, z.size)[0] - montages["shank"][0]
    assert z.min() == pytest.approx(PIA - mm) and np.diff(np.sort(z)).max() <= 0.0875 + 1e-9
    assert weight.sum() == pytest.approx(1) and weight @ z == pytest.approx((PIA - mm + z[:p28.N].max()) / 2)
    assert all(not montages[k][:, p28.N:].any() for k in ("none", "bipolar", "csd"))
    if mm == 1.0:
        assert np.allclose(refs, p28.ABOVE) and np.allclose(montages["shank"][:, p28.N:], p28.MONTAGES["shank"][:, -len(refs):])


def fake(ab, gamma=0.6, effect=-0.3):
    rng = np.random.default_rng(5)

    def one(arm, med):
        return {"r_ab": ab.get(med, 0.6) + 0.01 * rng.normal(), "r_gm40": gamma + (effect if arm == "equal_counts" else 0) + 0.01 * rng.normal()}
    return [{"arms": {a: {"scores": {f"{m}/network/{o}/{r}": one(a, m) for m in (*p29.FULL, *map(p29.view, p29.THICKNESS_MM)) for o in p20.OPERATORS
                                     for r in p29.MONTAGES},
                          "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}} for a in p29.ARMS}} for _ in p29.SEEDS]


def test_rules_can_go_either_way():
    v = p29.analyse(fake({"fluid0.1": -0.5, "fluid0.2": 0.0}))["verdict"]
    assert v["U1"]["none"]["r_ab"]["enough_mm"] == 0.5 and v["U1"]["shank"]["r_ab"]["by_mm"]["0.1"] == "reversed" and v["U1"]["none"]["r_gm40"]["enough_mm"] == 0.1
    assert set(v["U2"].values()) == {"lowered"} and v["U3"]["csf/none"] == {"r_ab": "present", "r_gm40": "present"}
    v = p29.analyse(fake({"layer": -0.5}, effect=0.0))["verdict"]
    assert v["U1"]["none"]["r_ab"]["enough_mm"] == 2.0 and set(v["U2"].values()) == {"not shown"}
    v = p29.analyse(fake({"fluid2": 0.0}, gamma=-0.2))["verdict"]
    assert v["U1"]["none"]["r_ab"]["enough_mm"] == "none" and set(v["U2"].values()) == {"no gradient to lower"} and v["U3"]["layer/shank"]["r_gm40"] == "reversed"
