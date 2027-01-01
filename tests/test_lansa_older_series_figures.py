"""The redrawn older LANSA figures: all 13 written, plain titles, readable type."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import matplotlib.text
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_lansa_older_series_figures.py"
PRINT_WIDTH_IN, MIN_PRINT_PT = 7.0, 6.5
FORBIDDEN = re.compile(
    r"causal|proof|prove[sdn]?\b|emergen|invarian|\blaws?\b|K-Scaled|PROTO|Baseline_Campbell|K_flat"
    r"|\bP\d{1,2}[a-z]?\b|[_^]\{",  # run codes; mathtext sub/superscripts print at 0.7 of the set size
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """Run the script once at low resolution and keep the text of every figure."""
    spec = importlib.util.spec_from_file_location("lansa_older_series", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("figures")
    texts: dict[str, list[tuple[str, float]]] = {}
    save = mod.save

    def keep(fig, where, name):
        fig.canvas.draw()
        to_print = PRINT_WIDTH_IN / fig.get_figwidth()
        texts[name] = [(t.get_text(), t.get_fontsize() * to_print) for t in fig.findobj(matplotlib.text.Text)
                       if t.get_visible() and t.get_text().strip()]
        save(fig, where, name)

    mod.save, mod.DPI = keep, 50
    assert mod.main([str(out)]) == 0
    return out, texts


def test_writes_thirteen_files(drawn):
    out, _ = drawn
    wanted = [f"figA{i:02d}_" for i in range(1, 13)] + ["figS01_empirical_11area_sl_maps.png"]
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == len(wanted) == 13
    assert all(name.startswith(start) for name, start in zip(names, wanted))
    assert all(p.stat().st_size > 0 for p in out.iterdir())


def test_no_forbidden_word_in_figure_text(drawn):
    _, texts = drawn
    assert len(texts) == 13
    assert [(n, s) for n, items in texts.items() for s, _ in items if FORBIDDEN.search(s)] == []
    assert [(n, s) for n, items in texts.items() for s, _ in items if "Template" in s and "V1" in s] == []


def test_smallest_type_when_printed_seven_inches_wide(drawn):
    _, texts = drawn
    assert [(n, s, round(pt, 2)) for n, items in texts.items() for s, pt in items if pt < MIN_PRINT_PT] == []
