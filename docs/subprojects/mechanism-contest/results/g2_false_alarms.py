"""Exploratory, after the G2 verdict: where false alarms come from. Models are compared by cross-validation on training circuits only.

    PYTHONPATH=<jaxfne clone> python g2_false_alarms.py DATA_DIR
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import g2_solve as s  # noqa: E402

D = sys.argv[1]
M = list(s.MECHANISMS)
names, X, y, lf, base = s.load(D, "train")
MODELS = {f"mlp a{a}": (lambda a=a: MLPClassifier((64,), alpha=a, max_iter=400, random_state=0)) for a in (.1, .3, 1., 3.)}
MODELS.update({f"logistic C{c}": (lambda c=c: LogisticRegression(C=c, max_iter=3000)) for c in (.003, .01, .03, .1, .3)})


def cv(X, y, lf, base, make, direction):
    """Out-of-circuit probabilities per mechanism; with direction, up and down are separate classes whose probabilities are added."""
    t = np.where(y == 0, 0, 2 * y - (lf > 0)) if direction else y
    p = np.zeros((len(y), len(M)))
    for a, b in GroupKFold(5).split(X, y, base):
        m = make_pipeline(StandardScaler(), make()).fit(X[a], t[a])
        for c, q in zip(m[-1].classes_, m.predict_proba(X[b]).T):
            p[b, (c + 1) // 2 if direction else c] += q
    return p


for label, keep in (("all eight classes", y >= 0), ("without delay", y != M.index("delay_ms"))):
    Xk, yk, lk, bk = X[keep], y[keep], lf[keep], base[keep]
    big = (yk > 0) & (np.abs(lk) > np.log(1.3))
    print(f"\n{label}: n={keep.sum()}")
    for direction in (False, True):
        for k, make in MODELS.items():
            p = cv(Xk, yk, lk, bk, make, direction)
            hat = p.argmax(1)
            ll = -np.log(np.maximum(p[np.arange(len(yk)), yk], 1e-9)).mean()
            fa = np.bincount(hat[yk == 0], minlength=8)
            print(f"  {'direction' if direction else 'plain    '} {k:14s} logloss {ll:.3f} acc(>1.3) {(hat == yk)[big].mean():.3f} false alarm {(hat[yk == 0] != 0).mean():.3f}"
                  f" as {dict((M[i], int(fa[i])) for i in range(1, 8) if fa[i])}", flush=True)
