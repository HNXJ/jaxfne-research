"""Exploratory scan (development seeds 1, 2, 3 only): the small model with D levels of learned input and K inputs per level, each 1/K as strong.

usage: scan.py ARM SEED D K OUT.json [--times 1,8]"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import surrogate as su  # noqa: E402
from surrogate import fj, ptr  # noqa: E402,F401

p = argparse.ArgumentParser()
p.add_argument("arm"); p.add_argument("seed", type=int); p.add_argument("D", type=int); p.add_argument("K", type=int); p.add_argument("out", type=Path)
p.add_argument("--times", default="1,8")
p.add_argument("--epv", type=float, default=0.3); p.add_argument("--pv", type=float, default=173.0); p.add_argument("--c", type=float, default=5.0)
p.add_argument("--je", type=float, default=0.0); p.add_argument("--jp", type=float, default=0.0)
p.add_argument("--pre", type=float, default=0.0); p.add_argument("--slow", type=float, default=0.1)
a = p.parse_args()
TREE, D, K = su.TREE, a.D, a.K
MOST = 64  # inputs of one placeholder connection


def genome(seed, e_pv, pv_pA):
    raw = json.loads((STUDY / "genomes/H.json").read_text())
    raw["module"][1]["i_ext_pA"], raw["conns"][2]["weight_nS"] = pv_pA, e_pv
    raw["module"][0]["i_jitter"], raw["module"][1]["i_jitter"] = a.je, a.jp
    raw["conns"][0].update(k0=K, w_max_nS=raw["conns"][0]["w_max_nS"] / K, weight_nS=raw["conns"][0]["weight_nS"] / K)
    left = (D - TREE) * K
    while left:
        raw["conns"].append(dict(raw["conns"][0], k0=min(left, MOST), rho=0))
        left -= min(left, MOST)
    return fj.FractalGenome.from_dict({**raw, "d": TREE, "seed": seed})


# The body of surrogate.Net, with the extra connections numbered 3 and up and K inputs per level.
source = Path(su.__file__).read_text()
body = source[source.index("class Net:"):source.index("def probe(")]
for old, new in (("extra = np.flatnonzero(conn == 3)", "extra = np.flatnonzero(conn >= 3)"),
                 ("for c in range(DEPTH - TREE):", "for c in range((DEPTH - TREE) * K):"),
                 ("o = by_post[c :: DEPTH - TREE]", "o = by_post[c :: (DEPTH - TREE) * K]"),
                 ("level[o] = TREE - 1 + c\n", "level[o] = TREE - 1 + c // K\n"),
                 ("np.where(np.isin(conn, (0, 3)), 5 + 5 * level", "np.where((conn == 0) | (conn >= 3), 5 + 5 * level"),
                 ("plastic = np.isin(conn, (0, 3))", "plastic = (conn == 0) | (conn >= 3)")):
    assert body.count(old) == 1, old
    body = body.replace(old, new)
su.DEPTH, su.K, su.genome = D, K, genome
exec(compile(body, "Net", "exec"), su.__dict__)
su.TIMES = tuple(int(t) for t in a.times.split(","))
with tempfile.TemporaryDirectory() as folder:
    code = (STUDY / "surrogate.c").read_text()
    old = "if(h>0) d-=h*W[f];"
    assert code.count(old) == 1
    (Path(folder) / "surrogate.c").write_text(code.replace(old, f"if(h>0){{ d-=h*W[f]; if(x[ipre[e]]<{a.pre}f) d*={a.slow}f/h; }}"))
    su.HERE = Path(folder)
    lib = su.library(folder)
    su.HERE = STUDY
    su.GATED = dict(su.GATED, ap=0.1 * a.c / 255)
    su.ARMS = {k: ((su.GATED if v[0]["h"] else v[0]), v[1], v[2], (a.epv, a.pv)) for k, v in su.ARMS.items()}
    net = su.Net(lib, a.seed, su.GATED, a.epv, a.pv)
    count = np.bincount(net.level)
    assert len(count) == D + 1 and len(set(count.tolist())) == 1, count
    print("plastic synapses per E cell", count.sum() / (net.grp >= 0).sum(), flush=True)
    out = su.simulate(lib, a.arm, a.seed)
a.out.write_text(json.dumps(dict(out, D=D, K=K, options=vars(a) | {'out': str(a.out)})))
