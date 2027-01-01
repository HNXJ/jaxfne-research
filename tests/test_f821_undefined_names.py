"""Regression tests for F821 undefined-name bugs in jomission."""

from __future__ import annotations

import typing

import numpy as np

from jomission.paradigm.spec import condition_to_stimulus_schedule
from jomission.recording.observables import build_edge_group_ids
from jomission.simulation.factorial_v0p2 import make_schedule
from jomission.visualize import run as viz_run


def test_condition_to_stimulus_schedule_type_hints() -> None:
    hints = typing.get_type_hints(condition_to_stimulus_schedule)
    assert "return" in hints
    assert hints["return"].__name__ == "StimulusSchedule"


def test_build_edge_group_ids_type_hints() -> None:
    hints = typing.get_type_hints(build_edge_group_ids)
    assert "return" in hints
    ret_args = typing.get_args(hints["return"])
    assert ret_args[0] is np.ndarray


def test_make_schedule_type_hints() -> None:
    hints = typing.get_type_hints(make_schedule)
    assert hints["return"] is typing.Any


def test_render_html_no_undefined_n_total() -> None:
    assert "n_total" not in viz_run._render_html.__code__.co_names
    assert "n_total" not in viz_run._render_html.__code__.co_freevars
