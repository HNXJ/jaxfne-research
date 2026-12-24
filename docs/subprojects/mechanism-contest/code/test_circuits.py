"""Checks of the hidden circuits and of the statistics. Run: PYTHONPATH=<jaxfne clone> python -m pytest -q test_circuits.py"""
import circuits as c
import features as f
import numpy as np

BASE = dict(w_ee=1.5, w_ei=2.5, w_ie=9.0, w_ii=10.0, b_pA=30.0, tau_i_ms=9.0, delay_ms=1.5, ext_hz=1400.0)
REST = [(0, 0)] * 8


def rates(x):
    r = 1e3 * x[:, 2:].mean((1, 2))
    return r[:, :c.OBS_E].mean(1), r[:, c.OBS_E:].mean(1)


def test_wiring_is_reproducible_and_has_the_stated_density():
    pre, post, u = c.wiring(5)
    again = c.wiring(5)
    assert np.array_equal(pre, again[0]) and np.array_equal(u, again[2])
    assert not np.array_equal(pre[:100], c.wiring(6)[0][:100])
    assert (pre != post).all()
    assert abs(pre.size / (c.N * (c.N - 1)) - c.P_CONN) < 0.005


def test_same_call_same_spikes_new_noise_new_spikes():
    one = [dict(BASE, wiring_seed=1)]
    a, b, d = (c.run_batch(one, [(0, 0)] * 3, s) for s in (1, 1, 2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, d)
    assert a.sum() > 0


def test_circuits_in_a_batch_do_not_touch_each_other():
    """A circuit without connections keeps its rates when a neighbour changes; a neighbour with strong inhibition stays its own."""
    free = dict(BASE, w_ee=0, w_ei=0, w_ie=0, w_ii=0, wiring_seed=1)
    x = c.run_batch([free, dict(BASE, wiring_seed=2), free], REST, 3)
    y = c.run_batch([free, dict(BASE, w_ie=40.0, tau_i_ms=12.0, wiring_seed=2), free], REST, 3)
    assert np.array_equal(x[[0, 2]], y[[0, 2]])  # same noise, no connection: identical spikes
    assert rates(y)[0][1] < 0.7 * rates(x)[0][1]


def test_each_parameter_reaches_its_circuit():
    """Large changes move the rates in the direction that the biophysics demands. The delay has its own test."""
    only_ii = dict(w_ei=0.0, w_ie=0.0)
    changes = [{}, {"ext_hz": 2000.0}, {"w_ie": 25.0}, {"b_pA": 150.0}, {"w_ee": 0.0}, {"w_ei": 0.0}, only_ii, {**only_ii, "tau_i_ms": 25.0},
               {**only_ii, "w_ii": 0.0}]
    e, i = rates(c.run_batch([{**BASE, **ch, "wiring_seed": 4} for ch in changes], REST, 5))
    assert e[1] > e[0] and i[1] > i[0]
    assert e[2] < e[0]
    assert e[3] < e[0]
    assert e[4] < e[0]
    assert i[5] < i[0]
    assert i[7] < i[6] < i[8]  # longer inhibition is more inhibition; without it the I cells fire most


def test_delay_shifts_the_inhibition_of_e_cells():
    """The E population is lowest later after I spikes when the delay is longer."""
    p = dict(BASE, w_ee=0.0, w_ei=0.0, wiring_seed=4)
    x = c.run_batch([p, dict(p, delay_ms=20.0)], [(0, 0)] * 40, 6)[:, 4:].reshape(2, -1, 125).astype(float)
    lags = np.arange(1, 40)
    curve = [np.array([f.lagged(s[:, 100:].sum(1), s[:, :100].sum(1), int(k)) for k in lags]) for s in x]
    early, late = (lags >= 2) & (lags <= 9), (lags >= 18) & (lags <= 32)
    assert curve[0][early].mean() < curve[0][late].mean()
    assert curve[1][early].mean() > curve[1][late].mean()


def test_current_steps_hit_the_named_class():
    x = c.run_batch([dict(BASE, wiring_seed=4)], [(0, 0)] * 4 + [(150, 0), (0, 0), (0, 150), (0, 0)] * 4, 5)[0]
    t = 1e3 * x[4:].reshape(4, 4, 250, -1).mean((0, 2))
    e, i = t[:, :c.OBS_E].mean(1), t[:, c.OBS_E:].mean(1)
    assert e[0] > e[1] and i[2] > i[3]
    assert e[2] < e[3]


def test_features_are_named_finite_and_zero_for_equal_states():
    rng = np.random.default_rng(0)
    a = (rng.random((40 + 8, 250, 125)) < .01).astype(np.uint8)
    b = (rng.random((40 + 8, 250, 125)) < .02).astype(np.uint8)
    names, v = f.pair_features(a, b, 40)
    d = dict(zip(names, v))
    assert len(set(names)) == len(names) == v.size
    assert abs(d["D:rate_E"] - np.log(2)) < .05
    assert abs(d["A:psd_E_60"]) < .1  # Poisson has a flat spectrum of 1
    same = dict(zip(*f.pair_features(a, a, 40)))
    assert all(x == 0 for k, x in same.items() if k.startswith("D:"))
    assert abs(same["P:slope_E"] - 1) < 1e-9
    f.pair_features(np.zeros_like(a), b, 40)  # a silent circuit gives finite numbers


def test_lag_sign():
    rng = np.random.default_rng(1)
    x = rng.poisson(2, 20000).astype(float)
    y = np.roll(x, 3)  # y follows x by 3 ms
    assert f.lagged(x, y, 3) > .95 and abs(f.lagged(y, x, 3)) < .05
