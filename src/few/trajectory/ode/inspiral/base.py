from ..base import TwoTimescaleBinaryODEBase
import numpy as np
from few.utils.geodesic import ELQ_to_pex, get_separatrix
from few.utils.mappings.pn import Y_to_xI
from few.utils.mappings.jacobian import ELdot_to_PEdot_Jacobian
from typing import Optional, Union

class InspiralBase(TwoTimescaleBinaryODEBase):
    _flux_output_convention = "pex"

    def __init__(self, *args, integrate_constants_of_motion=False, enforce_schwarz_sep=False, **kwargs):
        super().__init__(*args, **kwargs)

        if integrate_constants_of_motion:
            assert self.supports_ELQ, "This ODE does not support evaluation with constants of motion."
        self.integrate_constants_of_motion = integrate_constants_of_motion
        """
        bool: If True, the ODE will take as input (and output derivatives of) the integrals of motion (E, L, Q). Defaults to False.
        """

        self.enforce_schwarz_sep = enforce_schwarz_sep
        """
        bool: Enforce the separatrix of Schwarzschild
            spacetime. This can mitigate issues at higher spin and/or higher
            eccentricity where (e.g.) PN approximations become increasingly inaccurate.
            Default is False.
        """

        self.flux_output_convention = self.flux_output_convention  # triggers setting of some flags

    @property
    def flux_output_convention(self):
        """
        A string describing the coordinate convention of the fluxes for this model, as output by `evaluate_rhs`.
        These are either "pex" or "ELQ". If "ELQ", a Jacobian transformation is performed if
        the output derivatives of the model are expected to be in the "pex" convention.
        Defaults to "pex".

        For models that do not perform interpolation to generate fluxes (e.g., PN5), this property is not accessed.
        """
        return self._flux_output_convention

    @flux_output_convention.setter
    def flux_output_convention(self, value):
        if value not in ["pex", "ELQ"]:
            raise ValueError(
                f"Invalid flux output convention: {value}. Must be 'pex' or 'ELQ'."
            )
        self._flux_output_convention = value
        self._set_Jacobian_flags()

    @property
    def convert_Y(self):
        """
        If True, the inclination coordinate is assumed to be Y and is converted accordingly.
        Defaults to False.
        """
        return False

    @property
    def separatrix_buffer_dist(self):
        """
        A float describing the value of "p" at which the trajectory should terminate at,
        with respect to the separatrix.
        A value of 0 would mean that the trajectory terminates at the separatrix.
        Defaults to 0.05
        """
        return 0.05

    def _set_Jacobian_flags(self):
        """
        This function sets the flags for whether the Jacobian transform is applied.
        It is called automatically when the flux_output_convention is set.
        """
        self.apply_Jacobian_bool = (
            self.flux_output_convention == "ELQ" and not self.integrate_constants_of_motion
        )

    def modify_rhs_before_Jacobian(
        self, ydot: np.ndarray, y: np.ndarray, **kwargs
    ) -> np.ndarray:
        """
        This function allows the user to modify the right-hand side of the ODE before the Jacobian transform is applied.
        This is particularly useful if the user wishes to apply modifications to fluxes of the integrals of motion "ELQ",
        but integrate a trajectory in terms of "pex".

        By default, this function returns the input right-hand side unchanged.
        """
        return ydot

    def modify_rhs(self, ydot: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        """
        This function allows the user to modify the right-hand side of the ODE after any required Jacobian transforms
        have been applied.

        By default, this function returns the input right-hand side unchanged.
        """
        return ydot

    def get_pex(self, y: np.ndarray) -> tuple[float]:
        """
        This function converts the integrals of motion (E, L, Q) to the orbital elements (p, e, x), if required.
        """
        if self.integrate_constants_of_motion:
            E, L, Q = y[:3]
            p, e, x = ELQ_to_pex(self.args['a'], E, L, Q)
        else:
            p, e, x = y[:3]
        return p, e, x

    def min_p(
        self,
        e: Union[float, np.ndarray],
        x: Union[float, np.ndarray] = 1,
        a: Optional[Union[float, np.ndarray]] = 0,
    ) -> Union[float, np.ndarray]:
        """
        Computes the minimum value of the radial coordinate p for a given eccentricity and inclination for this model.
        Trajectory models implementing their own interpolants should override this function to return the minimum value
        corresponding to the precomputed grid boundaries.

        By default, this function assumes things are rectilinear and returns `p_sep + self.separatrix_buffer_dist`.
        """
        return get_separatrix(a, e, x) + self.separatrix_buffer_dist

    def max_p(
        self,
        e: Union[float, np.ndarray],
        x: Union[float, np.ndarray] = 1.0,
        a: Optional[Union[float, np.ndarray]] = 0.0,
    ) -> Union[float, np.ndarray]:
        """
        Computes the maximum value of the semilatus rectum p for a given eccentricity and inclination for this model.
        Trajectory models implementing their own interpolants should override this function to return the maximum value
        corresponding to the precomputed grid boundaries.

        By default, this function returns `np.inf` (assumes no bound on p).
        """
        if isinstance(e, float):
            return np.inf
        else:
            return np.full_like(e, np.inf)

    def min_e(
        self,
        p: Union[float, np.ndarray],
        x: Union[float, np.ndarray] = 1.0,
        a: Optional[Union[float, np.ndarray]] = 0.0,
    ) -> Union[float, np.ndarray]:
        """
        Computes the minimum value of the eccentricity e for a given semilatus rectum and inclination for this model.
        Trajectory models implementing their own interpolants should override this function to return the minimum value
        corresponding to the precomputed grid boundaries.

        By default, this function assumes minimal eccentricity corresponds to circular orbits and returns 0.
        """
        if isinstance(p, float):
            return 0
        else:
            return np.zeros_like(p)

    def max_e(
        self,
        p: Union[float, np.ndarray],
        x: Union[float, np.ndarray] = 1,
        a: Optional[Union[float, np.ndarray]] = 0,
    ) -> Union[float, np.ndarray]:
        """
        Computes the maximum value of the eccentricity e for a given semilatus rectum and inclination for this model.
        Trajectory models implementing their own interpolants should override this function to return the minimum value
        corresponding to the precomputed grid boundaries.

        By default, this function assumes no orbital bounds on eccentricity and returns np.inf.
        """
        if isinstance(p, float):
            return np.inf
        else:
            return np.full_like(p, np.inf)

    def isvalid_x(self, x: float):
        pass

    def isvalid_e(self, e: float, e_buffer=[0, 0]):
        pass

    def isvalid_a(self, a: float, a_buffer=[0, 0]):
        pass

    def bounds_p(self, e=0, x=1, a=0, p_buffer=[0, 0]):
        self.isvalid_x(x)
        self.isvalid_e(e)
        self.isvalid_a(a)
        return [self.min_p(e, x, a) + p_buffer[0], self.max_p(e, x, a) - p_buffer[1]]

    def isvalid_pex(
        self, p=20, e=0, x=1, a=0, p_buffer=[0, 0], e_buffer=[0, 0], a_buffer=[0, 0]
    ):
        self.isvalid_x(x)
        self.isvalid_e(e, e_buffer=e_buffer)
        self.isvalid_a(a, a_buffer=a_buffer)
        pmin, pmax = self.bounds_p(e, x, a, p_buffer=p_buffer)
        assert p >= pmin and p <= pmax, (
            f"Interpolation: p {p} out of bounds. Must be between {pmin} and {pmax}."
        )

    def distance_to_forward_boundary(self, y: np.ndarray) -> float:
        p, e, x = self.get_pex(y)

        # get the separatrix value at this new step
        if not self.enforce_schwarz_sep:
            p_sep = get_separatrix(self.args['a'], e, x)
        else:
            p_sep = 6 + 2 * e

        return p - (p_sep + self.separatrix_buffer_dist)  # we want this to go to zero

    def distance_to_reverse_boundary(self, y: np.ndarray) -> float:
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
                x = Y_to_xI(self.args['a'], p, e, x_or_Y)
                self.xI_cache = x
            else:
                x = x_or_Y

            self.p_sep_cache = get_separatrix(self.args['a'], e, x)
            in_bounds = p > self.p_sep_cache

        return in_bounds

    def _evaluate_rhs_wrap(self, y, out, **kwargs):
        in_bounds = self.cache_values_and_check_bounds(y)

        if in_bounds:
            out[:] = self.evaluate_rhs(y, **kwargs)
        else:
            out *= np.nan

        self.modify_rhs_before_Jacobian(out, y, **kwargs)

        if self.apply_Jacobian_bool:  # implicitly this means that y contains (p, e, x)
            out[:2] = ELdot_to_PEdot_Jacobian(self.args['a'], *y[:3], *out[:2])

        self.modify_rhs(out, y, **kwargs)

        return out