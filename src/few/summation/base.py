from abc import abstractmethod
from typing import TYPE_CHECKING

from ..utils.baseclasses import BackendLike, ParallelModuleBase, xp_ndarray

if TYPE_CHECKING:
    from ..amplitude.modegenerator import ModeResult
    from ..trajectory.result import TrajectoryResult


class SummationBase(ParallelModuleBase):
    """
    This class defines a standard interface for summation modules, which follow the structure:
    - The `__init__` method takes in the trajectory and mode results, and performs any method-specific set-up
        (such as computing mode amplitude spline coefficients).
    - The `__call__` method takes output parameters (such as cadence and duration), allocates output memory (if required)
        and calls the `sum` method.
    - After summation is complete, `__call__` returns the output array.
    """

    def __init__(
        self,
        trajectory_result: "TrajectoryResult",
        mode_result: "ModeResult",
        /,
        force_backend: BackendLike = None,
    ):
        """
        Initialise the summation module.

        Arguments:
            trajectory_result: A `TrajectoryResult` object containing the trajectory data.
            mode_result: A `ModeResult` object containing the mode amplitudes along the trajectory.
            force_backend: Optional argument to specify the backend for parallelisation. Default is None, which uses the default backend.

        """
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.trajectory_result = trajectory_result
        self.mode_result = mode_result

        self.num_pts: int | None = None
        """Number of points in the output waveform."""

        self.num_pts_pad: int | None = None
        """Number of points to pad the output waveform with, if padding is enabled."""

    @property
    @abstractmethod
    def output_domain(self) -> str:
        """Output domain of the waveform; currently, either 'td' or 'fd'."""
        raise NotImplementedError

    @abstractmethod
    def sum(self, *args, **kwargs):
        raise NotImplementedError

    def set_number_of_input_points(
        self,
        t_nodes: xp_ndarray,
        T: float | None = None,
        dt: float | None = None,
        pad_output: bool = True,
        t_or_f_out: xp_ndarray | None = None,
    ):
        """
        Determine number of points for waveform evaluation and / or
        padding, given input time nodes and a combination of cadence
        or custom output array parameters.

        Sets `self.num_pts` and `self.num_pts_pad` attributes according to inputs.

        Arguments:
            t_nodes: Time nodes of the input trajectory. When `pad_output=False`, the number of output points
            is determined by the input trajectory time nodes and the sample cadence `dt`.
            T: Maximum observing time in seconds. When `pad_output=True`, the number
            of output points is determined by ::math::`floor(T / dt) * dt + 1` if the last
            time node of the input trajectory is less than T, and by the input trajectory time nodes otherwise.
            If not provided, the maximum duration requested for the trajectory evaluation will be used.
            dt: Time cadence of observations in seconds.
            pad_output: If True, pads the output waveform with zeroes according to the specified
            total observation time. Default is True.
            t_or_f_out: Custom output time or frequency nodes. If provided, the number of output points is determined by the length
            of this array if the output domain is time-domain or frequency-domain respectively.
        """
        if t_or_f_out is not None:
            self.num_pts = len(t_or_f_out)
            self.num_pts_pad = 0
            return
        elif dt is None:
            from few import get_logger

            get_logger().warning(
                "No output information provided: attempting to default to trajectory time nodes without padding."
            )
            self.num_pts = len(t_nodes)
            self.num_pts_pad = 0
            return

        t0 = t_nodes[0]
        self.num_pts = int((t_nodes[-1] - t0) / dt) + 1
        self.num_pts_pad = 0

        if T is None:
            T = self.trajectory_result.t_max

        floored_duration = int((T - t0) / dt) * dt
        if floored_duration < t_nodes[-1].item():
            self.num_pts = int(floored_duration / dt) + 1
        elif pad_output:
            self.num_pts_pad = floored_duration + 1 - self.num_pts

    def __call__(
        self,
        *args,
        T: float | None = None,
        dt: float | None = None,
        pad_output: bool = True,
        out: xp_ndarray | None = None,
        t_out: xp_ndarray | None = None,
        f_out: xp_ndarray | None = None,
        **kwargs,
    ) -> xp_ndarray:
        """Construct waveform polarisations / multipoles / modes from mode amplitudes along the input trajectory.

        Arguments:
            *args: Positional arguments to pass to the `sum` method.
            T: Maximum observing time in seconds.
            dt: Time spacing between observations in seconds (inverse of sampling
                rate). Default is 10.0.
            pad_output: If True, pads the output waveform with zeroes according to the specified
                total observation time. Default is True.
            out: Optional output array to store the waveform. If None, a new array will be
                allocated. If provided, the shape of the array should be compatible with the
                number of output points determined by other input keyword arguments.
            t_out: Custom output time nodes, for time-domain output. If provided, the number of output points
                is determined by the length of this array. **Note**: if `t_out` is unsorted, the output waveform
                will require additional sorting operations after summation, which may increase memory costs and runtime.
            f_out: Custom output frequency nodes, for frequency-domain output. If provided, the number of output points
                is determined by the length of this array.
            **kwargs: Additional keyword arguments to pass to the `sum` method.
        """
        self.set_number_of_input_points(
            t_nodes=self.trajectory_result.t,
            T=T,
            dt=dt,
            pad_output=pad_output,
            t_or_f_out=t_out if self.output_domain == "td" else f_out,
        )

        if out is not None:
            if out.ndim == 1:
                if out.size < self.num_pts + self.num_pts_pad:
                    raise ValueError(
                        f"Provided output array has insufficient length {out.size} for the number of points {self.num_pts} and padding {self.num_pts_pad}."
                    )
            elif out.ndim == 2:
                if out.shape[1] < self.num_pts + self.num_pts_pad:
                    raise ValueError(
                        f"Provided output array has insufficient length {out.shape[0]} for the number of points {self.num_pts} and padding {self.num_pts_pad}."
                    )
            else:
                raise ValueError(
                    f"Provided output array has invalid shape {out.shape}. Expected 1D or 2D array."
                )
            self.out = out
        else:
            self.out = self.xp.zeros(
                (self.num_pts + self.num_pts_pad,), dtype=self.xp.complex128
            )

        # get the waveform summed in place
        self.sum(*args, dt=dt, t_out=t_out, f_out=f_out, **kwargs)
        return self.out
