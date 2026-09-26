"""Tests for the frequency-domain SPA mode sum (`few.summation.lmkn.LMKNInterpolatedFDModeSum`)
and the pieces it shares with the time-domain mode sum."""

import numpy as np
import pytest


def test_td_mode_sum_uses_the_shared_lmkn_base():
    from few.summation.base import InterpolatedTDSummationBase
    from few.summation.lmkn import LMKNInterpolatedModeSumBase, LMKNInterpolatedTDModeSum

    assert issubclass(LMKNInterpolatedTDModeSum, LMKNInterpolatedModeSumBase)
    assert issubclass(LMKNInterpolatedTDModeSum, InterpolatedTDSummationBase)
    assert "perform_custom_mode_grouping" in LMKNInterpolatedModeSumBase.__dict__
    assert "perform_custom_mode_grouping" not in LMKNInterpolatedTDModeSum.__dict__
