#!/usr/bin/env python3
"""Build LANSA v6.1 from the frozen v6: listed text corrections and four redrawn figures.

No simulation and no new number. Figures S2, S12, S14 and 12 are redrawn by their original scripts from
the stored receipts; each unmodified redraw must equal the frozen v6 image pixel for pixel before the
correction is applied. paper/jomission_lansa_v6/ is only read.

Both folders now live in git history only: run this at commit fc99b63e. Its result is works/lansa/paper/.

    python scripts/build_lansa_v6_1.py
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
V6 = ROOT / "paper" / "jomission_lansa_v6"
OUT = ROOT / "paper" / "jomission_lansa_v6_1"
RECEIPTS = ROOT / "results" / "lansa_divergence"
CODE_COMMIT = "284b28e4"  # origin/dev, holds every v6 receipt, script and proof

MAIN_EDITS = [
    # P18 explains the shift in part; the last 30.2% is a remainder.
    (r"which \texttt{P18} reconciles $100\%$ via per-seed wiring and $n=3\to 5$ seed composition rather than "
     r"engine drift, Methods~\S13)",
     r"a shift that \texttt{P18} explains only in part: per-seed wiring accounts for $68.4\%$, and $30.2\%$ is what "
     r"remains after two seeds are added, with no engine drift, Methods~\S13)"),
    (r"and additively reconciles $100\%$ of the $+0.1874$ $r_{\gamma 40}$ shift",
     r"and explains part of the $+0.1874$ $r_{\gamma 40}$ shift"),
    (r"bit-exact match to \texttt{P16} seeds \texttt{[1001..1003]}), and seed composition ($n=3\to 5$, adding seeds "
     r"\texttt{1004--1005}) for the remaining $+0.0566$ ($30.2\%$, residual $0.0000$).",
     r"bit-exact match to \texttt{P16} seeds \texttt{[1001..1003]}). The last $+0.0566$ ($30.2\%$) is what remains "
     r"once seeds \texttt{1004--1005} are added ($n=3\to 5$); it was not tested as a separate cause."),
    (r"accounts for the remaining $+0.0566$ ($30.2\%$) on $r_{\gamma 40}$ and $+0.0224$ on $\mathrm{SSIM}_{100}$ "
     r"($100.0\%$ additive closure, residual $0.0000$).",
     r"leaves the remaining $+0.0566$ ($30.2\%$) on $r_{\gamma 40}$ and $+0.0224$ on $\mathrm{SSIM}_{100}$. The steps "
     r"sum to the full shift by construction, so this part is a remainder and not a separately tested cause."),
    # P11 joins the limitations.
    (r"Five principal limitations remain explicit:", r"Six principal limitations remain explicit:"),
    (r"modulates stability, responsiveness, or coding efficiency to a separate prospective study.",
     r"modulates stability, responsiveness, or coding efficiency to a separate prospective study. "
     r"(6) \emph{Superficial $\theta$:} the isolated column does not reproduce superficial $\theta$ dominance over "
     r"$\alpha/\beta$, and neither slow interareal feedback kinetics nor somatic $I_h$ resonance restored it."),
]
S12_LAYER1 = (
    "LAYER 1 — Deductive Mathematical Verification (Lean 4.28.0 + Mathlib, 28 Theorems, Standard Axioms Only)\n"
    "• Quadratic & Modal: T1 (Positivity), T2 (Layer Split), T3 (Modal Projection + Nullspace), T4 (Diagonal Additivity)\n"
    "• Scaling & Coherence: T5 (Uniform Density Invariance), T5b (Uniform Correlation Scaling)\n"
    "• Spectral Crossover & Rank: T6 (Unique ω*), T7 (Open Robust Ω_SL), T8 (1 ≤ PR ≤ support ≤ rank(Q Q†) ≤ min(N, R))\n"
    "• Dipole Interference: T9–T11 (Opposite Dipole, Anti-phase), T12 (Band Contrast), T13 (Hermitian Expansion), "
    "T14 (Cauchy–Schwarz Bound)"
)


def code_commit() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", CODE_COMMIT], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def edit(src: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"expected exactly one {old[:70]!r}, found {src.count(old)}")
        src = src.replace(old, new)
    return src


def ref_edits() -> list[tuple[str, str]]:
    return [(r"\url{https://github.com/HNXJ/jaxfne-research}, branch dev}",
             rf"\url{{https://github.com/HNXJ/jaxfne-research}}, commit \texttt{{{code_commit()[:12]}}}}}"),
            # HN, 2026-12-25: initials in both entries. The co-authors follow, so that no name stands out.
            ("author       = {Nejat, Ha" "med},", "author       = {Nejat, H.},"),
            ("Mulvey, Aidan G. and Lichtenfeld, Maxwell J. and Nejat, Ha" "med and Xiong, Yihan (Sophy) and",
             "Mulvey, A. G. and Lichtenfeld, M. J. and Nejat, H. and Xiong, Y. and"),
            ("Carlson, Brock M. and Mitchell, Blake A. and Mendoza-Halliday, Diego and Westerberg, Jacob A. and",
             "Carlson, B. M. and Mitchell, B. A. and Mendoza-Halliday, D. and Westerberg, J. A. and"),
            (r"Maier, Alexander and Duque, Alvaro and Bastos, Andr{\'e} M.}", "Maier, A. and Duque, A. and Bastos, A. M.}")]


@contextmanager
def held() -> Iterator[None]:
    """Keep figures open and unsaved, so they can be checked and corrected first."""
    save, close = Figure.savefig, plt.close
    Figure.savefig = lambda *a, **k: None  # type: ignore[method-assign]
    plt.close = lambda *a, **k: None  # type: ignore[assignment]
    try:
        yield
    finally:
        Figure.savefig, plt.close = save, close  # type: ignore[method-assign]


def redraw(draw: Callable[[], Any], fix: Callable[[Figure], None], rel: str, **save: Any) -> None:
    plt.close("all")
    with held():
        draw()
    fig = plt.gcf()
    with tempfile.TemporaryDirectory() as tmp:
        same = Path(tmp) / "same.png"
        fig.savefig(same, **save)
        a, b = plt.imread(same), plt.imread(V6 / rel)
    if a.shape != b.shape or not np.array_equal(a, b):
        raise RuntimeError(f"{rel}: the unmodified redraw differs from frozen v6")
    fix(fig)
    fig.savefig(OUT / rel, **save)
    plt.close("all")


def same_data(a: Any, b: Any) -> bool:
    """Equal up to floating-point rounding (relative 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_data(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_data, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return bool(a == b)


def fix_s02(fig: Figure) -> None:
    a, _, c = fig.axes
    a.set_ylim(0.45, -0.65)  # superficial at the top, as in the other depth plots; panel B shares this axis
    c.set_ylim(0.0, 0.54)
    c.legend(loc="upper left", frameon=False, fontsize=7.0)


def fix_s12(fig: Figure) -> None:
    ax = fig.axes[0]
    ax.texts[0].set_text(S12_LAYER1)
    ax.set_title(ax.get_title().replace("T1–T8", "T1–T14"), fontsize=10.5)


def fix_s14(fig: Figure) -> None:
    fig.axes[3].set_xticks([-0.20, -0.15, -0.10, -0.05, 0.0])


def fix_12(fig: Figure) -> None:
    fig.axes[0].set_ylim(0.0, 52.0)


def figures() -> None:
    import build_lansa_v5_supplement as v5
    import run_lansa_p19_mouse_allen_comparison as p19
    import run_lansa_v5_arborization_panel as arb

    # rcParams differ by script: Fig. 12 and S14 were drawn with matplotlib's defaults.
    v5_style = dict(plt.rcParams)
    supp = "supplement_figures/"

    def s14() -> None:
        stored = json.loads(arb.OUT_JSON.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            arb.OUT_JSON = Path(tmp) / "arb.json"
            arb.main()
            new = json.loads(arb.OUT_JSON.read_text(encoding="utf-8"))
        new["runtime_s"] = stored["runtime_s"]
        if not same_data(new, stored):
            raise RuntimeError("Fig. S14 data differ from the stored receipt")

    with plt.rc_context():
        matplotlib.rcdefaults()
        redraw(lambda: p19._plot_p19(json.loads(p19.OUT_JSON.read_text(encoding="utf-8"))), fix_12,
               "figures/fig12_v6_p19_mouse_vs_macaque.png", dpi=200, bbox_inches="tight")
        redraw(s14, fix_s14, supp + "figS14_dendritic_arborization_and_expression.png", dpi=180)
    plt.rcParams.update(v5_style)
    redraw(lambda: v5.make_figS02_empirical_profiles_and_cross_area(
        v5._load_json(v5.LFP_Y_JSON), v5._load_json(v5.CAMPBELL_JSON)), fix_s02,
        supp + "figS02_empirical_profiles_and_cross_area_matrix.png", dpi=180)
    redraw(v5.make_figS12_lean4_architecture, fix_s12,
           supp + "figS12_lean4_proof_architecture_and_3layer_map.png", dpi=180)


def latex(name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "v6_1"
        shutil.copytree(OUT, work, ignore=shutil.ignore_patterns("*.pdf"))
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                           cwd=work, capture_output=True, text=True)
        log = (work / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        if r.returncode or re.search(r"undefined (references|citations)|(Reference|Citation) .* undefined", log):
            raise RuntimeError(f"{name}: LaTeX failed or has undefined references\n{log[-2000:]}")
        shutil.copyfile(work / f"{name}.pdf", OUT / f"{name}.pdf")


def main() -> int:
    from verify_lansa_v6_publication_package import verify_lansa_v6

    shutil.copytree(V6, OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pdf", "PUBLICATION_MANIFEST.json"))
    for name, edits in (("main.tex", MAIN_EDITS), ("refs.bib", ref_edits())):
        (OUT / name).write_text(edit((V6 / name).read_text(encoding="utf-8"), edits), encoding="utf-8")
    figures()
    for name in ("main", "supplement"):
        latex(name)
    res = verify_lansa_v6(write_manifest=True, paper_dir=OUT)
    print(f"LANSA v6.1: {res['status']}, {len(res['files'])} files", *res["errors"], sep="\n")
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
