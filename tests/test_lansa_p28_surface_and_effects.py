"""LANSA P28: the images satisfy the boundary conditions, the media reach the field code, and the rules can fail."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
p28 = pytest.importorskip("run_lansa_p28_surface_and_effects")
p20, p27 = p28.p20, p28.p27
PIA = p20.PIA * p28.p22.DEPTH


def potential(name, z, operator="lsa", src=(-0.3,), sign=(1.0,), rho=0.4):
    src = np.asarray(src)[None]
    with p28.medium(name):
        return p20.transfer(np.asarray(z), src, np.array([1e-3]), np.array([rho]), operator)[0] @ np.asarray(sign)


@pytest.mark.parametrize("operator", p20.OPERATORS)
@pytest.mark.parametrize("name", ["csf", "layer"])
def test_potential_and_normal_current_are_continuous_at_the_pia(name, operator):
    h, dipole = 1e-5, {"src": (-0.3, 0.2), "sign": (1.0, -1.0)}
    lo = potential(name, [PIA, PIA + h], operator, **dipole)
    hi = potential(name, [PIA - h, PIA - 2 * h], operator, **dipole)
    assert hi[0] == pytest.approx(lo[0], rel=2e-3)
    assert p20.SIGMA * (lo[1] - lo[0]) == pytest.approx(-p28.SIGMA_CSF * (hi[1] - hi[0]), rel=2e-2)


def test_no_current_enters_an_insulator():
    h, dipole = 1e-5, {"src": (-0.3, 0.2), "sign": (1.0, -1.0)}
    at_top = potential("layer", [PIA - 1.0 + h, PIA - 1.0], **dipole)
    middle = potential("layer", [PIA - 0.5 + h, PIA - 0.5], **dipole)
    assert abs(at_top[0] - at_top[1]) < 1e-2 * abs(middle[0] - middle[1])
    at_pia, deeper = potential("insulator", [PIA + h, PIA], **dipole), potential("insulator", [PIA + 0.2 + h, PIA + 0.2], **dipole)
    assert abs(at_pia[0] - at_pia[1]) < 1e-2 * abs(deeper[0] - deeper[1])
    with pytest.raises(ValueError):
        potential("insulator", [PIA - 0.1])
    with pytest.raises(ValueError):
        potential("layer", [PIA - 1.1])


def test_montages():
    v = np.random.default_rng(0).normal(size=p28.N + len(p28.REFS))
    assert np.allclose(p28.MONTAGES["pia"] @ v, v[:21] - v[21]) and np.allclose(p28.MONTAGES["bipolar"] @ v, np.diff(v[:21]))
    assert np.allclose(p28.MONTAGES["shank"] @ np.ones_like(v), 0) and p28.MONTAGES["shank"][0, 21:24].tolist() == [0, 0, 0]
    assert p28.REFS[-1] * p28.p22.DEPTH == pytest.approx(PIA - 1.0) and p20.CHANNELS[0] == pytest.approx(p20.PIA)
    z = np.concatenate([p20.CHANNELS, p28.REFS])
    weight = np.eye(p28.N, z.size)[0] - p28.MONTAGES["shank"][0]
    middle = ((p20.PIA - 1.0 / p28.p22.DEPTH) + p20.CHANNELS[-1]) / 2
    assert weight.sum() == pytest.approx(1) and weight @ z == pytest.approx(middle)
    assert weight[:p28.N].sum() - weight[0] / 2 == pytest.approx(1.75 / 2.75, abs=2e-3)


def test_media_reach_the_field_code_and_are_undone():
    sp = p27.build("base", 3)
    geo = {k: {a: b[:20] for a, b in g.items()} for k, g in p28.p22.geometry(sp, 3).items()}
    rng = np.random.default_rng(4)
    q = (rng.normal(size=(1, 60, 4, p20.FREQS.size)) + 1j * rng.normal(size=(1, 60, 4, p20.FREQS.size))).astype(np.complex64)
    real, old = p20.transfer, p27.field_power(geo, q)
    power = {}
    for name in p28.MEDIA[:3]:
        with p28.medium(name):
            power[name] = p27.field_power(geo, q, p28.MONTAGES, p28.REFS, own_of=("pia",))
    assert p20.transfer is real
    for k in old:
        if k in power["uniform"]:
            assert np.allclose(power["uniform"][k], old[k], rtol=1e-6)
    refs = tuple(z if z >= p20.PIA else 0.0 for z in p28.REFS)
    with p28.medium("insulator"):
        closed = p27.field_power(geo, q, p28.IN_TISSUE, refs, own_of=("none",))
        moved = p27.field_power(geo, q, p28.IN_TISSUE, tuple(z if z == p27.REF_DEPTHS["deep"] else 0.1 for z in refs), own_of=("none",))
    assert all(np.isfinite(v).all() and np.allclose(v, moved[k]) for k, v in closed.items())
    k = ("network", "lsa", "none")
    assert not np.allclose(closed[k], power["layer"][k], rtol=0.05)
    assert not np.allclose(power["csf"][k], old[k], rtol=0.05) and not np.allclose(power["layer"][k], power["csf"][k], rtol=0.01)
    assert np.isclose(p27.scores(power["csf"][("network", "lsa", "bipolar")])["peak_ab"], (p20.CHANNELS[1:] + p20.CHANNELS[:-1]) / 2).any()


def fake(ab=0.5, effect=-0.4, gamma=0.5, split=-0.3, point=0.0, surface=0.0):
    rng = np.random.default_rng(3)

    def arm(name):
        def one(med, op, m):
            shift = (point if op == "point" else 0.0) + (surface if med != "uniform" else 0.0)
            return {"r_ab": (split if m in ("bipolar", "csd") else ab) + shift + 0.01 * rng.normal(), "r_gm40": gamma + (effect if name in p28.EFFECTS else 0) + 0.01 * rng.normal()}
        return {"scores": {f"{med}/network/{o}/{m}": one(med, o, m) for med in p28.MEDIA for o in p20.OPERATORS for m in (p28.IN_TISSUE if med == "insulator" else p28.MONTAGES)},
                "rates_hz": {"M_E": 4.0}, "drive_hz": {"M_E": 1.0}}
    return [{"arms": {a: arm(a) for a in p28.ARMS}} for _ in p28.SEEDS]


def test_rules_can_go_either_way():
    v = p28.analyse(fake())["verdict"]
    assert v["S1"]["csf/none"]["r_ab"] == "present" and v["S2"]["csf"] == "not shown" and set(v["S3"]["layer/shank"].values()) == {"holds"} and set(v["S4"].values()) == {"shown"}
    assert p28.analyse(fake(surface=0.3))["verdict"]["S2"] == {"csf": "raised", "layer": "raised"}
    v = p28.analyse(fake(ab=0.2, point=-0.4, effect=0.1, split=0.6))["verdict"]
    assert v["S1"]["csf/none"]["r_ab"] == "with one electrode model" and set(v["S3"]["uniform/none"].values()) == {"not shown"} and v["S4"]["uniform"] == "no gradient to lose"
    assert set(p28.analyse(fake(split=0.4))["verdict"]["S4"].values()) == {"not shown"}
    v = p28.analyse(fake(ab=-0.3, gamma=-0.2))["verdict"]
    assert v["S1"]["uniform/shank"]["r_ab"] == "reversed" and set(v["S3"]["csf/none"].values()) == {"no gradient to lower"} and set(v["S4"].values()) == {"no gradient to lose"}
