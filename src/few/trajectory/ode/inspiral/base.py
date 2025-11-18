import numpy as np

from few.utils.geodesic import get_separatrix
from few.utils.mappings.pn import Y_to_xI

from ..base import MultiscaleBinaryODEBase


class InspiralBase(MultiscaleBinaryODEBase):
    def __init__(
        self, *args, enforce_schwarz_sep=False, separatrix_buffer_dist=0.05, **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.enforce_schwarz_sep = enforce_schwarz_sep
        """
        bool: Enforce the separatrix of Schwarzschild
            spacetime. This can mitigate issues at higher spin and/or higher
            eccentricity where (e.g.) PN approximations become increasingly inaccurate.
            Default is False.
        """

        self.separatrix_buffer_dist = separatrix_buffer_dist
        """
        A float describing the value of a parameter (usually "p") at which the trajectory should
        terminate, relative to the separatrix.
        A value of 0 would mean that the trajectory terminates at the separatrix.
        Defaults to 0.05.
        """

    @property
    def azimuthal_phase_label(self) -> str:
        """
        A string defining the azimuthal phase label for this model. Used internally
        to handle retrograde conventions.

        The user can overwrite this property to redefine the azimuthal phase parameter label.
        """
        return "Phi_phi"

    @property
    def phase_labels(self) -> list[str]:
        """
        A string defining the phase parameter labels for this model. Used internally
        to handle retrograde conventions.

        The user can overwrite this property to redefine the phase parameter labels.
        """
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        p, e, x = self.get_pex(state_vector)

        # get the separatrix value at this new step
        if not self.enforce_schwarz_sep:
            p_sep = get_separatrix(self.parameters.get("a", 0.0), e, x)
        else:
            p_sep = 6 + 2 * e

        return p - (p_sep + self.separatrix_buffer_dist)  # we want this to go to zero

    def distance_to_reverse_boundary(self, state_vector: np.ndarray) -> float:
        return 1e100

    def cache_values_and_check_bounds(self, y: np.ndarray) -> bool:
        """
        This function checks the input points to ensure they are within the physical bounds of the inspiral parameter space.
        These checks include ensuring that the separatrix has not been crossed, and that the eccentricity is within bounds.

        Returns a boolean indicating whether the input was in bounds.
        """

        p, e, x_or_Y = self.get_pex(y)

        # first: check the eccentricity
        in_bounds = e >= 0
        if in_bounds:
            # second: check the separatrix
            if self.convert_Y:
                x = Y_to_xI(self.args["a"], p, e, x_or_Y)
                self.xI_cache = x
            else:
                x = x_or_Y

            self.p_sep_cache = get_separatrix(self.args["a"], e, x)
            in_bounds = p > self.p_sep_cache

        return in_bounds

    def _evaluate_rhs_wrap(self, state_vector, rhs, **kwargs):
        # in_bounds = self.cache_values_and_check_bounds(y)

        # if in_bounds:
        #     out[:] = self.evaluate_rhs(y, **kwargs)
        # else:
        #     out *= np.nan
        rhs[:] = self.evaluate_rhs(state_vector, **kwargs)

        self.modify_rhs(rhs, state_vector, **kwargs)

        return rhs
