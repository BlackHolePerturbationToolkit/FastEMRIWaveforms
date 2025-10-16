# Pn5-based Generic Kerr trajectory module for Fast EMRI Waveforms

from typing import Type, Union, Optional

import numpy as np

from ..utils.citations import REFERENCE
from ..utils.constants import MTSUN_SI, PI
from ..utils.geodesic import (
    ELQ_to_pex,
    get_fundamental_frequencies,
    get_kerr_geo_constants_of_motion,
)
from ..utils.globals import get_logger
from ..utils.mappings.pn import Y_to_xI

# Python imports
from .base import TrajectoryBase
from .integrate import Integrate
from .ode.base import ODEBase
from .result import TrajectoryResult


class EvolveTrajectory(TrajectoryBase):
    """Trajectory module.

    This module implements generic trajectories by integrating with a
    DOP853 Runge-Kutta integrator (see :mod:`few.trajectory.integrate`).
    Both adaptive (default) and fixed timesteps are supported. For an adaptive
    integration, a continuous solution is generated that can be evaluated
    at any point in time.

    The trajectory operates on generic ODE functions that are defined in
    :mod:`few.trajectory.ode`. Flux-based trajectories (which interpolate data grids)
    can be found in :mod:`few.trajectory.ode.flux`. A generic Post-Newtonian trajectory
    is also provided in :mod:`few.trajectory.ode.pn5`. Users can subclass
    :class:`few.trajectory.ode.base.ODEBase` to define their own ODE functions.
    See the documentation for examples on how to do this.

    args:
        func: Function name for the ode to use in the integration.
            This must be given as a keyword argument, even though it is required. To get inbuilt
            stock options for this argument, check :const:`few.trajectory.ode._STOCK_TRAJECTORY_OPTIONS`.
        integrate_constants_of_motion: If True, the trajectory will integrate the constants of motion (E, L, Q).
            Default is False.
        convert_to_pex: Convert the output from ELQ to pex coordinates (only used if integrating constants of motion).
            Default is True.
        *args: Any arguments for parent
            class :class:`few.trajectory.base.TrajectoryBase`
        **kwargs: Any keyword arguments for the integrator and ODE classes in
            :class:`few.trajectory.integrate` and
            :class:`few.trajectory.ode`.

    Raises:
        ValueError: :code:`func` kwarg not given or not available.
        ValueError: File necessary for ODE not found.
    """

    def __init__(
        self,
        *args,
        func: Union[str, Type[ODEBase]],
        integrate_constants_of_motion: bool = False,
        convert_to_pex: bool = True,
        **kwargs,
    ):
        TrajectoryBase.__init__(self, *args, **kwargs)

        self.integrator = Integrate(
            func,
            **kwargs,
        )
        """class: Integrator class for the trajectory."""

        self.func = self.integrator.func

        self.specific_kwarg_keys = [
            "t0",
            "T",
            "dt",
            "err",
            "DENSE_STEPPING",
            "buffer_length",
            "integrate_backwards",
            "in_coordinate_time",
            "max_step_size"
        ]
        """dict: Specific keywords that need to transferred to the trajectory function that can be adjusted with each call."""

        self.integrate_constants_of_motion = integrate_constants_of_motion

        self.convert_to_pex = convert_to_pex

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SEPARATRIX] + super().module_references()

    @property
    def dense_stepping(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.integrator.dense_stepping

    @property
    def integrate_backwards(self) -> bool:
        """If ``True``, integrate backwards."""
        return self.integrator.integrate_backwards

    @property
    def t(self):
        return self.integrator.t * self.t_conversion_factor

    @property
    def trajectory(self):
        temp = self.integrator.y.copy()
        temp[3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            temp[3:6,:] -= (temp[3:6,-1] + temp[3:6,0])[:,None]
        return temp

    @property
    def spline_coeffs(self):
        temp = self.integrator.spline_coeffs.copy()
        temp[:,3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            y = self.trajectory
            temp[:,3:6,0] += (y[3:6,-1] + y[3:6,0])[None,:]
        return temp

    @property
    def spline_phase_coeffs(self):
        temp = (
            self.integrator.spline_coeffs[:, 3:6].copy()
            * self.phase_conversion_factor
        )
        if self.integrate_backwards:
            y = self.trajectory
            temp[:,:,0] += (y[3:6,-1] + y[3:6,-1])[None,:]
        return temp

    def get_trajectory(
        self,
        parameters: dict[float],
        **kwargs,
    ) -> TrajectoryResult:
        r"""Generate the inspiral.

        This is the function for calling the creation of the trajectory.

        args:
            parameters: Dictionary of parameters for the trajectory.
                See the documentation of the specific ODE model being used for details.
            **kwargs: Any keyword arguments for the integrator class in
                :class:`few.trajectory.integrate.Integrate`.
        Returns:
            Tuple of (t, y) output by integrator.

        """
        # transfer kwargs from parent class
        temp_kwargs = {key: kwargs[key] for key in self.specific_kwarg_keys}

        # unpack static parameters
        const_args = dict(
            zip(
                self.func.static_parameter_names, 
                map(
                    parameters.get, 
                    self.func.static_parameter_names
                    )
            )
        )

        # TODO: ensure all mass parameters are present with a utility function. The below does this for now

        m1 = const_args['m1']
        m2 = const_args['m2']
        
        mu = m1 * m2 / (m1 + m2)
        M = m1 + m2

        const_args['nu'] = mu / M
        const_args['mu'] = mu
        const_args['M'] = M

        if temp_kwargs["in_coordinate_time"]:
            self.t_conversion_factor = const_args['M'] * MTSUN_SI / const_args['nu']
        else:
            self.t_conversion_factor = 1 / const_args['nu']

        self.phase_conversion_factor = 1 / const_args['nu']

        # convert inputs according to whether they are in coordinate time
        temp_kwargs['T'] = temp_kwargs['T'] / self.t_conversion_factor
        temp_kwargs['dt'] = temp_kwargs['dt'] / self.t_conversion_factor
        temp_kwargs['max_step_size'] = temp_kwargs['max_step_size'] / self.t_conversion_factor

        t0 = temp_kwargs.pop('t0')
        t0 /= self.t_conversion_factor

        # unpack initial conditions into evolution variables
        y0 = self.func.evolving_parameters_to_array(parameters, initial=True)

        # TODO: best way to handle this?
        # if x0 < 0:
        #     Phi_phi0 = -1 * Phi_phi0  # flip initial azimuthal phase for retrograde

        # flip initial phases if integrating backwards
        for key in self.func.phase_parameter_names:
            ind = self.func.evolving_parameter_index(key)
            y0[ind] /= self.phase_conversion_factor
            if temp_kwargs["integrate_backwards"]:
               y0[ind] *= -1

        t_out, y_out = self.integrator(
            t0, y0, const_args, **temp_kwargs
        )

        # TODO: best way to handle this?
        # if self.integrate_constants_of_motion and self.convert_to_pex:
        #     out_ELQ = y_out.copy()
        #     pex = ELQ_to_pex(const_args['a'], *y_out[:3])
        #     y_out[0] = pex[0]
        #     y_out[1] = pex[1]
        #     if self.convert_Y:
        #         y_out[2] = out_ELQ[:, 2] / np.sqrt(out_ELQ[:, 2] ** 2 + out_ELQ[:, 3])
        #     else:
        #         y_out[2] = pex[2]

        t_out = t_out * self.t_conversion_factor

        for key in self.func.phase_parameter_names:
            ind = self.func.evolving_parameter_index(key)
            y_out[ind] *= self.phase_conversion_factor
            if temp_kwargs["integrate_backwards"]:
               y_out[ind] -= (y_out[ind,-1] + y_out[ind,0])

        result = TrajectoryResult(self.func, t_out, y_out, spline_coeffs=self.spline_coeffs)

        return result

def get_0PA_frequencies(
    m1: float,
    m2: float,
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
    use_gpu: bool = False,
) -> tuple[Union[float, np.ndarray]]:
    r"""Get frequencies for 0PA phase evolution in Hertz

    arguments:
        m1: Mass of the massive black hole in solar masses.
        m2: Mass of the secondary body in solar masses.
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.

    returns:
        Tuple of (OmegaPhi, OmegaTheta, OmegaR). These are 1D arrays or scalar values depending on inputs.

    """
    # we have m1 \Omega_geo = M \Omega_0PA
    OmegaPhi, OmegaTheta, OmegaR = get_fundamental_frequencies(
        a, p, e, x, use_gpu=use_gpu
    )
    M = m1 + m2
    OmegaPhi = OmegaPhi / (M * MTSUN_SI)
    OmegaTheta = OmegaTheta / (M * MTSUN_SI)
    OmegaR = OmegaR / (M * MTSUN_SI)

    return (OmegaPhi, OmegaTheta, OmegaR)
