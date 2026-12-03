"""
The mode transforms used to recover modes a grid does not store. (The eccentric equatorial spin
flip itself is checked for each model by the mirror-symmetry tests in tests/models.)
"""

import numpy as np
import pytest

from few.amplitude.base import PositiveInclinationModeTransform
from few.amplitude.library import ModeBuilder, ModeLibrary


def test_spin_flip_transform_refuses_a_family_with_polar_modes():
    """The eccentric equatorial spin-flip symmetry does not hold for families with k != 0
    modes (for spherical orbits it moves k -> -k - 2m, even for k = 0), so the transform must
    refuse retrograde input for such a mode library rather than apply the wrong relation."""
    library = ModeLibrary(
        mode_numbers=ModeBuilder()(lmax=3, kmax=2),
        mode_labels=["l", "m", "k", "n"],
        force_backend="cpu",  # the transform is applied with numpy below
    )
    transform = PositiveInclinationModeTransform()
    p = np.linspace(6.0, 9.0, 4)
    e = np.zeros(4)
    k_zero_modes = np.array([[2, 2, 0, 0], [3, 1, 0, 0]])
    with pytest.raises(NotImplementedError, match="polar"):
        transform.apply(np, library, 0.5, p, e, -np.ones(4), k_zero_modes)
    # prograde input needs no spin flip, so it is unaffected
    transform.apply(np, library, 0.5, p, e, np.ones(4), k_zero_modes)
