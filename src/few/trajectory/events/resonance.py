from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ..dopr853 import evaluate_single_dense_output_given_coefficients
from .base import EventGroupBase

if TYPE_CHECKING:
    from few.trajectory.integrate import Integrate

# class ResonanceEventBase(EventGroupBase):
#     def __init__(
#             self,
#             kappa_r: int,
#             kappa_theta: int,
#             kappa_phi: int,
#             jump_func: callable,
#             kappa_f: Optional[int] = 0,
#             f_res: Optional[callable] = None):

#         if f_res is None or kappa_f == 0:
#             f_res = lambda *args, **kwargs: 0.
#         elif f_res is None and kappa_f != 0:
#             raise ValueError("If kappa_f is non-zero, f_res must be provided as a callable function.")

#         self.kappa_r = kappa_r
#         self.kappa_theta = kappa_theta
#         self.kappa_phi = kappa_phi
#         self.jump_func = jump_func

#         self.kappa_f = kappa_f
#         self.f_res = f_res

#         if self.kappa_f is not None and (
#             self.kappa_r > 0 &
#             self.kappa_theta > 0 &
#             self.kappa_phi > 0
#         ):
#             raise ValueError("One of the resonance indices should be negative for the resonance condition to be satisfiable.")

#         @property
#         def jump_coordinates(self):
#             """
#             The coordinates in which the resonance condition is defined.
#             """
#             return 'pex'

#     def resonance_condition(
#             self,
#             Omega_r,
#             Omega_theta,
#             Omega_phi,
#             y,
#             const_args
#         ) -> float:
#         return (
#             self.kappa_r * Omega_r +
#             self.kappa_theta * Omega_theta +
#             self.kappa_phi * Omega_phi +
#             self.kappa_f * self.f_res(y, const_args)
#         )

TIDAL_PERTURBER_CALL_SIGNATURE = Callable[
    [np.ndarray[tuple[int], np.dtype[np.float64]], "Integrate"], float
]


class ResonanceBase(EventGroupBase):
    def __init__(
        self,
        /,
        resonance_indices: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        tidal_perturber_frequency: int
        | float
        | TIDAL_PERTURBER_CALL_SIGNATURE
        | None = None,
        **kwargs,
    ):
        """
        Initialise the resonance handler with a set of resonance indices to track.

        Arguments:
            resonance_indices: A 2D array of shape `(num_resonances, num_indices)` containing the integer resonances indices to track.
                The columns should be ordered as `(kappa_m, kappa_k, kappa_n, [kappa_tidal])`; the first three are the orbital frequencies,
                and the (optional) latter is the tidal perturber frequency if `tidal_perturber_frequency` is provided.
            tidal_perturber_frequency: If provided, the resonance condition will include a contribution from a tidal perturber frequency.
                This can be specified as a constant value (int or float), or as a callable function that takes the current system state
                and integrator as input and returns the tidal perturber frequency.
        """
        if tidal_perturber_frequency is not None:
            if resonance_indices.shape[1] != 4:
                raise ValueError(
                    """
                    If tidal_perturber_frequency is provided, resonance_indices should have shape (n_resonances, 4)
                    with columns (kappa_m, kappa_k, kappa_n, kappa_tidal).
                    """
                )
        else:
            if resonance_indices.shape[1] != 3:
                raise ValueError(
                    """
                    If tidal_perturber_frequency is not provided, resonance_indices should have shape (n_resonances, 3)
                    with columns (kappa_m, kappa_k, kappa_n).
                    """
                )

        # Construct callable for tidal perturber frequency if a constant value is provided
        if isinstance(tidal_perturber_frequency, (int, float)):

            def tidal_perturber_frequency_func(y, integrator):
                return tidal_perturber_frequency

            self.tidal_perturber_frequency = tidal_perturber_frequency_func
        else:
            self.tidal_perturber_frequency = tidal_perturber_frequency

        self.resonance_indices = resonance_indices

    @property
    def num_events(self) -> int:
        return self.num_resonances

    @property
    def num_resonances(self) -> int:
        return self.resonance_indices.shape[0]

    @property
    def kappa_m(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 0]

    @property
    def kappa_k(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 1]

    @property
    def kappa_n(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 2]

    @property
    def kappa_tidal(self) -> np.ndarray[Any, np.dtype[np.int64]] | None:
        if self.tidal_perturber_frequency is not None:
            return self.resonance_indices[:, 3]
        else:
            return None

    def event_distance_functions(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
    ) -> np.ndarray:
        f_phi = f_theta = f_r = f_tidal = 0.0

        if spline_info is None:
            model = integrator.model(y)
            if "Phi_phi" in integrator.model.state_vector_labels:
                f_phi = model[integrator.model.state_vector_labels.index("Phi_phi")] / (
                    2 * np.pi
                )
            if "Phi_theta" in integrator.model.state_vector_labels:
                f_theta = model[
                    integrator.model.state_vector_labels.index("Phi_theta")
                ] / (2 * np.pi)
            if "Phi_r" in integrator.model.state_vector_labels:
                f_r = model[integrator.model.state_vector_labels.index("Phi_r")] / (
                    2 * np.pi
                )
        else:
            (s, dT, y_prev, coeffs) = spline_info

            state_derivative_at_s = evaluate_single_dense_output_given_coefficients(
                s, y_prev, coeffs, order=1, dt=dT
            )

            # Probably a better way to structure this
            if "Phi_phi" in integrator.model.state_vector_labels:
                f_phi = state_derivative_at_s[
                    integrator.model.state_vector_labels.index("Phi_phi")
                ] / (2 * np.pi)
            if "Phi_theta" in integrator.model.state_vector_labels:
                f_theta = state_derivative_at_s[
                    integrator.model.state_vector_labels.index("Phi_theta")
                ] / (2 * np.pi)
            if "Phi_r" in integrator.model.state_vector_labels:
                f_r = state_derivative_at_s[
                    integrator.model.state_vector_labels.index("Phi_r")
                ] / (2 * np.pi)

        if self.tidal_perturber_frequency is not None:
            f_tidal = self.tidal_perturber_frequency(y, integrator)
            f_arr = np.array([f_phi, f_theta, f_r, f_tidal])
        else:
            f_arr = np.array([f_phi, f_theta, f_r])

        return self.resonance_indices @ f_arr

    # def action(
    #     self,
    #     t: float,
    #     y: np.ndarray,
    #     spline_info: tuple | None,
    #     integrator: object,
    #     idx: int = 0,
    # ) -> Tuple[float, np.ndarray]:
