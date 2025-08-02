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
        enforce_schwarz_sep: Enforce the separatrix of Schwarzschild
            spacetime. This can mitigate issues at higher spin and/or higher
            eccentricity where (e.g.) PN approximations become increasingly inaccurate.
            Default is False.
        convert_to_pex: Convert the output from ELQ to pex coordinates (only used if integrating constants of motion).
            Default is True.
        rootfind_separatrix: Finish trajectory by performing a numerical root-finding operation to place the final point
            of the trajectory. If False, performs Euler integration to the final point. Default is True.
        *args: Any arguments for parent
            class :class:`few.trajectory.base.TrajectoryBase`
        **kwargs: Any keyword arguments for the integrator and ODE classes
            :class:`few.trajectory.integrate.Integrate` and
            :class:`few.trajectory.ode.ODEBase`.

    Raises:
        ValueError: :code:`func` kwarg not given or not available.
        ValueError: File necessary for ODE not found.
    """

    def __init__(
        self,
        *args,
        func: Union[str, Type[ODEBase]],
        integrate_constants_of_motion: bool = False,
        enforce_schwarz_sep: bool = False,
        convert_to_pex: bool = True,
        **kwargs,
    ):
        TrajectoryBase.__init__(self, *args, **kwargs)

        self.enforce_schwarz_sep = enforce_schwarz_sep
        self.inspiral_generator = Integrate(
            func,
            integrate_constants_of_motion=integrate_constants_of_motion,
            enforce_schwarz_sep=enforce_schwarz_sep,
            **kwargs,
        )
        """class: Integrator class for the trajectory."""

        self.func = self.inspiral_generator.func

        self.specific_kwarg_keys = [
            "t0",
            "T",
            "dt",
            "err",
            "DENSE_STEPPING",
            "buffer_length",
            "integrate_backwards",
            "in_coordinate_time",
        ]
        """dict: Specific keywords that need to transferred to the inspiral function that can be adjusted with each call."""

        self.integrate_constants_of_motion = (
            self.inspiral_generator.integrate_constants_of_motion
        )

        self.convert_to_pex = convert_to_pex

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SEPARATRIX] + super().module_references()

    @property
    def npoints(self):
        """Number of points in the trajectory."""
        return self.inspiral_generator.npoints

    @property
    def dense_stepping(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.inspiral_generator.dense_stepping

    @property
    def integrate_backwards(self) -> bool:
        """If ``True``, integrate backwards."""
        return self.inspiral_generator.integrate_backwards

    @property
    def t(self):
        return self.inspiral_generator.t * self.t_conversion_factor

    @property
    def trajectory(self):
        temp = self.inspiral_generator.y.copy()
        temp[3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            temp[3:6,:] -= (temp[3:6,-1] + temp[3:6,0])[:,None]
        return temp

    @property
    def spline_coeffs(self):
        temp = self.inspiral_generator.spline_coeffs.copy()
        temp[:,3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            y = self.trajectory
            temp[:,3:6,0] += (y[3:6,-1] + y[3:6,0])[None,:]
        return temp

    @property
    def spline_phase_coeffs(self):
        temp = (
            self.inspiral_generator.spline_coeffs[:, 3:6].copy()
            * self.phase_conversion_factor
        )
        if self.integrate_backwards:
            y = self.trajectory
            temp[:,:,0] += (y[3:6,-1] + y[3:6,-1])[None,:]
        return temp
    
    def eval_integrator_spline(
        self,
        t_new: np.ndarray,
        order: int = 0,
    ) -> np.ndarray:
        """Evaluate the integrator spline at new time points.

        args:
            t_new: New time points to evaluate the spline at.
            order: Derivative order of the spline to evaluate. Defaults to 0.

        returns:
            Evaluated spline at new time points.
        """
        result = self.inspiral_generator.eval_integrator_spline(t_new / self.t_conversion_factor, order=order)
        result[:,3:6] *= self.phase_conversion_factor

        if self.integrate_backwards:
            # modify the phases
            y = self.trajectory
            result[:,3:6] += (y[3:6,-1] + y[3:6,0])
        return result

    def get_trajectory(
        self,
        y0: np.ndarray,
        const_args: dict[float],
        **kwargs,
    ) -> tuple[np.ndarray]:
        r"""Generate the inspiral.

        This is the function for calling the creation of the trajectory.

        args:
            y0: Initial conditions for the trajectory.
                This should be an array of the form [y1, y2, y3, Phi_phi, Phi_theta, Phi_r, ...].
            const_args: Dictionary of constant arguments for the trajectory.
                This should contain the following keys:
                - 'm1': Mass of the massive black hole in solar masses.
                - 'm2': Mass of the secondary body in solar masses.
                - 'a': Dimensionless spin of the massive black hole.
        Returns:
            Tuple of (t, y) output by integrator.

        """
        # transfer kwargs from parent class
        temp_kwargs = {key: kwargs[key] for key in self.specific_kwarg_keys}

        m1 = const_args['m1']
        m2 = const_args['m2']
        
        mu = m1 * m2 / (m1 + m2)
        M = m1 + m2

        const_args['nu'] = mu / M
        const_args['mu'] = mu
        const_args['M'] = M

        if temp_kwargs["in_coordinate_time"]:
            self.t_conversion_factor = M * MTSUN_SI / const_args['nu']
        else:
            self.t_conversion_factor = 1 / const_args['nu']

        self.phase_conversion_factor = 1 / const_args['nu']

        # convert inputs according to whether they are in coordinate time
        temp_kwargs['T'] = temp_kwargs['T'] / self.t_conversion_factor
        temp_kwargs['dt'] = temp_kwargs['dt'] / self.t_conversion_factor

        t0 = temp_kwargs.pop('t0')
        t0 /= self.t_conversion_factor

        # fix for specific requirements of different odes
        background = self.func.background
        equatorial = self.func.equatorial
        circular = self.func.circular

        p0, e0, x0, Phi_phi0, Phi_theta0, Phi_r0 = y0[:6]

        fill_value = 1e-6
        try:
            if background == "Schwarzschild":
                const_args['a'] = 0.0
            elif const_args['a'] < fill_value:
                if background == "Kerr" and not equatorial:
                    get_logger().warning(
                        "Our model with spin breaks near a = 0. Adjusting to a = 1e-6."
                    )
                    const_args['a'] = fill_value
        except KeyError:
            raise ValueError("The 'a' parameter is required for the inspiral if background is not Schwarzschild.")
        
        if equatorial:
            if abs(x0) != 1:
                raise RuntimeError(
                    "Magnitude of orbital inclination cosine x0 needs to be one for equatorial inspiral."
                )

        if x0 == -1:
            Phi_phi0 = -1 * Phi_phi0  # flip initial azimuthal phase for retrograde

        if circular:
            e0 = 0.0

        a = const_args['a']

        if temp_kwargs["integrate_backwards"]:
            self.func.isvalid_pex(p=p0, e=e0, x=x0, a=a, p_buffer=[-1e-6, 0])
        else:
            self.func.isvalid_pex(p=p0, e=e0, x=x0, a=a)

        # if integrating constants of motion, convert from pex to ELQ now
        if self.integrate_constants_of_motion:
            if self.inspiral_generator.convert_Y:
                x0 = Y_to_xI(a, p0, e0, x0)
            y1, y2, y3 = get_kerr_geo_constants_of_motion(a, p0, e0, x0)
        else:
            y1, y2, y3 = p0, e0, x0

        # flip initial phases if integrating backwards
        if temp_kwargs["integrate_backwards"]:
            Phi_phi0 = -1 * Phi_phi0
            Phi_theta0 = -1 * Phi_theta0
            Phi_r0 = -1 * Phi_r0


        y0 = np.array(
            [
                y1, 
                y2, 
                y3, 
                Phi_phi0 / self.phase_conversion_factor, 
                Phi_theta0 / self.phase_conversion_factor, 
                Phi_r0 / self.phase_conversion_factor
            ]
        )

        t_out, y_out = self.inspiral_generator(
            t0, y0, const_args, **temp_kwargs
        )

        if self.integrate_constants_of_motion and self.convert_to_pex:
            out_ELQ = y_out.copy()
            pex = ELQ_to_pex(const_args['a'], *y_out[:3])
            y_out[0] = pex[0]
            y_out[1] = pex[1]
            if self.func.convert_Y:
                y_out[2] = out_ELQ[:, 2] / np.sqrt(out_ELQ[:, 2] ** 2 + out_ELQ[:, 3])
            else:
                y_out[2] = pex[2]

        t_out = t_out * self.t_conversion_factor
        y_out[3:6] *= self.phase_conversion_factor

        if self.integrate_backwards:
            # modify the phases
            y_out[3:6] -= (y_out[3:6,-1] + y_out[3:6,0])[:,None]

        return (t_out, y_out)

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
    OmegaPhi = OmegaPhi / (M * MTSUN_SI) / (2 * PI)
    OmegaTheta = OmegaTheta / (M * MTSUN_SI) / (2 * PI)
    OmegaR = OmegaR / (M * MTSUN_SI) / (2 * PI)

    return (OmegaPhi, OmegaTheta, OmegaR)
