# AAK summation module for Fast EMRI Waveforms

from typing import Any, Mapping

import numpy as np

# Python imports
from ..core.modules import BackendLike
from ..parameters.angles import OBSERVER_ANGLES, SOURCE_ANGLES
from .base import InterpolatedTDSummationBase, SummationBase


class AAKSummation(InterpolatedTDSummationBase):
    """Calculate an AAK waveform from an input trajectory.

    Please see the documentations for
    :class:`few.waveform.Pn5AAKWaveform`
    for overall aspects of this model.

    Given an input trajectory and other parameters, this module maps that
    trajectory to the Analytic Kludge basis as performed for the Augmented
    Analytic Kludge model. Please see
    `the AAK paper <https://arxiv.org/abs/1510.06245>`_ for more information.

    args:
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.summation.base.SummationBase`.

    """

    def __init__(
        self,
        trajectory_result,
        mode_result=None,
        output_frame: str = "detector",
        /,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        if output_frame != "detector":
            raise NotImplementedError("AAK only produces detector-frame waveforms.")

        SummationBase.__init__(
            self,
            trajectory_result,
            mode_result,
            output_frame,
            **kwargs,
            force_backend=force_backend,
        )
        self._check_observer_angles(trajectory_result.initial_conditions)

        self.t_knots = self.xp.asarray(self.trajectory_result.t, dtype=np.float64)

    @staticmethod
    def _check_observer_angles(initial_conditions: Mapping[str, Any]) -> None:
        """Raise if the observer-frame angles the AAK kernel needs are not all given.
        Needed as the AAK doesn't trigger the normal angular parameter checks, as it
        doesn't have a dedicated amplitude module.
        """
        observer = tuple(p.name for p in OBSERVER_ANGLES)
        missing = [name for name in observer if name not in initial_conditions]
        given_source = [p.name for p in SOURCE_ANGLES if p.name in initial_conditions]
        if not missing and not given_source:
            return
        message = (
            f"The AAK waveform needs the observer-frame angles ({', '.join(observer)})"
        )
        if missing:
            message += f"; missing: {', '.join(missing)}"
        message += "."
        if given_source:
            message += (
                f" Source-frame angles ({', '.join(given_source)}) were given, but AAK does not "
                "support source-frame viewing angles."
            )
        raise ValueError(message)

    @property
    def waveform_generator(self):
        """obj: Compiled CPU/GPU that performs the AAK waveform generation."""
        return self.backend.pyWaveform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def sum(
        self,
        *args,
        t0=None,
        nmodes=None,
        mich=False,
        dt=None,
        t_out=None,
        time_derivative: bool = False,
        **kwargs,
    ):
        """
        Sum the waveform from the trajectory and mode data.

        Note that the optional argument time_derivative is not supported by this summation module.
        """
        self._check_unused_sum_kwargs(kwargs)

        if time_derivative:
            raise NotImplementedError(
                "time_derivative is not supported by AAKSummation; use LMKNInterpolatedTDModeSum."
            )

        # pull trajectory data off self.trajectory_result rather than taking it positionally
        res = self.trajectory_result
        t = np.ascontiguousarray(res.t, dtype=np.float64)
        initial_params = res.initial_conditions
        interp_coeffs = np.asarray(res.spline_coeffs[: len(t) - 1]).copy()

        if nmodes is None:
            # maximum eccentricity at any node
            emax = max(res.get("e"))
            nmodes = max(4, int(30 * emax))

        # the kernel takes the sky location as a polar angle rather than a declination
        # TODO: verify this is consistent with the GSF model choices?
        qS = np.pi / 2 - initial_params["delta"]
        phiS = initial_params["alpha"]
        qK = initial_params["thetazS"]
        phiK = initial_params["phizS"]

        fill_val = 1e-6
        qK = min(max(qK, fill_val), np.pi - fill_val)
        qS = min(max(qS, fill_val), np.pi - fill_val)

        (
            t0,
            delta_t,
            knot_boundary_inds,
            t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            _,
        ) = self._setup_kernel_args(t0=t0, dt=dt, t_out=t_out)
        # get_waveform reads the segment boundaries on the host to size its launch
        knot_boundary_inds = np.asarray(
            knot_boundary_inds.get()
            if hasattr(knot_boundary_inds, "get")
            else knot_boundary_inds,
            dtype=np.int32,
        )

        # if equatorial, set theta phase coefficients equal to phi counterparts
        # we check this by inspecting the first coefficient of Y
        # as equatorial goes to equatorial, this is a necessary and sufficient condition
        if abs(interp_coeffs[0, 2, 0]) == 1.0:
            interp_coeffs[:, 4] = interp_coeffs[:, 3]

        # convert to gpu if desired
        interp_coeffs_in = self.xp.transpose(
            self.xp.asarray(interp_coeffs), [2, 0, 1]
        ).flatten()

        # the knot times and segment boundaries stay on the host for every backend: get_waveform
        # reads them on the CPU to size its launch, and copies them to the device itself
        self.waveform_generator(
            self.out,
            interp_coeffs_in,
            initial_params["M"],
            initial_params["chi1"],
            initial_params["mu"],
            qS,
            phiS,
            qK,
            phiK,
            initial_params["distance"],
            nmodes,
            mich,
            len(t),
            t,
            knot_boundary_inds,
            t0,
            delta_t,
            t_grid,
            use_custom_t_grid,
        )

        if unsorted:
            self.out[:] = self.out[inverse_sort_order]
