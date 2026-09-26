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


import logging

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
DT = 4.0


@pytest.fixture(scope="module")
def generator():
    """A short eccentric inspiral that plunges at ~1.2e5 s. Its (2,2,0,0) mode chirps across many
    frequency bins, and its (2,0,0,±1) modes pass through frequency turnovers."""
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform(force_backend="cpu")(
        dict(PARAMS), output_domain="td", output_frame="source",
        trajectory_kwargs=dict(duration=2e5),
    )


def _grid_only(generator):
    from few.summation.base import InterpolatedFDSummationBase

    class _GridOnly(InterpolatedFDSummationBase):
        @classmethod
        def supported_backends(cls):
            return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()

        def sum(self, *args, dt=None, f_out=None, **kwargs):
            self.grid = self._setup_frequency_grid(dt=dt, f_out=f_out)

    return _GridOnly(generator.trajectory_result, generator.mode_result, "source", force_backend="cpu")


@pytest.mark.parametrize("parity", [0, 1])
def test_default_grid_matches_fftshifted_fftfreq(generator, parity):
    module = _grid_only(generator)
    for dt in np.linspace(3.9, 4.1, 41):  # find a cadence giving the requested length parity
        module(dt=dt, pad_output=False)
        n = module.num_pts + module.num_pts_pad
        if n % 2 == parity:
            break
    else:
        pytest.fail("no cadence in range gives the requested length parity")
    grid = module.grid
    assert np.allclose(grid.f, np.fft.fftshift(np.fft.fftfreq(n, dt)), rtol=0, atol=1e-15)
    assert grid.symmetric
    assert grid.inverse_sort_order is None
    zero = n // 2
    for i in (1, zero - 3, zero, n - 1):
        assert grid.mirror_inds[i] == 2 * zero - i
    if n % 2 == 0:
        assert grid.mirror_inds[0] == -1  # the unpaired Nyquist bin


def test_unsorted_f_out_is_sorted_and_warns(generator, caplog):
    module = _grid_only(generator)
    f = np.array([3e-3, -1e-3, 2e-3, 0.0])
    with caplog.at_level(logging.WARNING, logger="few"):
        module(f_out=f)
    assert "unsorted" in caplog.text
    assert np.array_equal(module.grid.f, np.sort(f))
    assert np.array_equal(module.grid.f[module.grid.inverse_sort_order], f)


def test_non_symmetric_f_out_is_flagged(generator):
    module = _grid_only(generator)
    module(f_out=np.array([-2e-3, -1e-3, 0.0, 1.5e-3, 2e-3]))
    assert not module.grid.symmetric  # -1.5e-3 is inside the grid but absent
    assert module.grid.mirror_inds.tolist() == [4, -1, 2, -1, 0]


def test_one_sided_f_out_counts_as_symmetric(generator):
    module = _grid_only(generator)
    module(f_out=np.array([1e-3, 2e-3, 3e-3]))
    assert module.grid.symmetric  # every negation lies off-grid; nothing is missing
    assert module.grid.mirror_inds.tolist() == [-1, -1, -1]


def test_grid_requires_dt_or_f_out(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="dt or f_out"):
        module()


def test_empty_f_out_raises(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="at least one frequency"):
        module(f_out=np.array([]))
