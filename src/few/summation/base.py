from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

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

        self.num_pts: int = 0
        """Number of points in the output waveform."""

        self.num_pts_pad: int = 0
        """Number of points to pad the output waveform with, if padding is enabled."""

        self.num_mode_groups: int | None = None
        """Number of mode groups to sum over, if mode grouping is enabled."""

        self.mode_groups: xp_ndarray | None = None
        """Array of group indices for each mode, if mode grouping is enabled."""

    @property
    def output_frame(self) -> str:
        """Output frame; either 'detector' (for kludge waveform models) or 'source' (for self-force waveform models)."""
        return "source"

    @property
    @abstractmethod
    def output_domain(self) -> str:
        """Output domain of the waveform; currently, either 'td' or 'fd'."""
        raise NotImplementedError

    @abstractmethod
    def sum(self, *args, **kwargs):
        raise NotImplementedError

    def _set_number_of_input_points(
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

    def _check_allocated_output_memory(self):
        """
        Check if the output array has been allocated with the compatible dimensions, and ensure it is contiguous in memory.
        """
        if self.out.ndim == 1:
            if self.out.size < self.num_pts + self.num_pts_pad:
                raise ValueError(
                    f"Provided output array has insufficient length {self.out.size} for the number of points {self.num_pts} and padding {self.num_pts_pad}."
                )
        elif self.out.ndim == 2:
            if self.out.shape[1] < self.num_pts + self.num_pts_pad:
                raise ValueError(
                    f"Provided output array has insufficient length {self.out.shape[1]} for the number of points {self.num_pts} and padding {self.num_pts_pad}."
                )
            if (
                self.mode_groups is not None
                and self.out.shape[0] < self.num_mode_groups
            ):
                raise ValueError(
                    f"Provided output array has insufficient number of rows {self.out.shape[0]} for the number of mode groups {self.num_mode_groups}."
                )

        else:
            raise ValueError(
                f"Provided output array has invalid shape {self.out.shape}. Expected 1D or 2D array."
            )

        try:
            self.out = self.xp.array(
                self.out, dtype=np.complex128, order="C", copy=False
            )
        except ValueError:
            raise ValueError(
                "Provided output array is not a C-contiguous array of dtype complex128."
            )

    def _get_polarisations(
        self, *args, dt: float | None = None, t_out: xp_ndarray | None = None, **kwargs
    ):
        raise NotImplementedError(
            "This summation module does not implement polarisation output."
        )

    def _get_modes(
        self, *args, dt: float | None = None, t_out: xp_ndarray | None = None, **kwargs
    ):
        raise NotImplementedError(
            "This summation module does not implement mode output."
        )

    def _get_multipoles(
        self,
        *args,
        dt: float | None = None,
        t_out: xp_ndarray | None = None,
        multipoles_to_include: xp_ndarray | None = None,
        **kwargs,
    ):
        raise NotImplementedError(
            "This summation module does not implement multipole output."
        )

    @property
    def mode_grouping_options(self) -> list[str]:
        """
        List of in-built custom mode grouping options for this summation module.
        """
        return []

    def perform_custom_mode_grouping(self, group_modes_by: str):
        """
        Resolve the mode grouping for the summation when a custom grouping option is specified.
        This method should set the `self.mode_groups` and `self.num_mode_groups` attributes according to the specified grouping,
        and should be overridden by summation modules which support custom grouping options.
        The `group_modes_by` argument will be a string corresponding to one of the options in the `mode_grouping_options` attribute.
        """
        pass

    def __call__(
        self,
        *args,
        output_type: str = "polarisations",
        T: float | None = None,
        dt: float | None = None,
        pad_output: bool = True,
        out: xp_ndarray | None = None,
        t_out: xp_ndarray | None = None,
        f_out: xp_ndarray | None = None,
        modes_to_include: xp_ndarray | None = None,
        group_modes_by: xp_ndarray | str | None = None,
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
            modes_to_include: Optional array of mode indices to include in the summation. If None, all modes will be included.
                Mode grouping is performed _after_ this selection has been performed. TODO: implement.
            group_modes_by: Optional grouping of modes in summation. The following options are available:
                - None (default): no grouping, all modes are summed together into a one-dimensional output array.
                - custom string: a custom mode grouping option supported by the specific summation module.
                    See the `mode_grouping_options` attribute of the specific summation module for supported custom grouping options.
                - custom grouping array: a custom grouping can be specified by providing an array of shape (num_modes,) containing integer
                    group labels for each mode. Conjugate modes will be given separately. **Warning**: memory issues may arise if the number of groups is large!
                The output array will have shape (num_output_points, num_groups), where num_groups is the number of unique group labels in the input array.
                All modes must be constructed with the same output configuration (domain and cadence / grid).
            **kwargs: Additional keyword arguments to pass to the `sum` method.
        """
        self._set_number_of_input_points(
            t_nodes=self.trajectory_result.t,
            T=T,
            dt=dt,
            pad_output=pad_output,
            t_or_f_out=t_out if self.output_domain == "td" else f_out,
        )

        if group_modes_by is None:
            self.num_mode_groups = None
            self.mode_groups = None

        elif isinstance(group_modes_by, str):
            if group_modes_by not in self.mode_grouping_options:
                if len(self.mode_grouping_options) == 0:
                    raise ValueError(
                        "Custom mode grouping is not supported for this summation module."
                    )
                else:
                    raise ValueError(
                        f"Invalid custom mode grouping option '{group_modes_by}' for this summation module. Supported options are {self.mode_grouping_options}."
                    )

            if group_modes_by not in ["l", "m", "multipole"]:
                raise ValueError(
                    f"Invalid mode grouping option '{group_modes_by}'. Supported options are None, 'l', 'm', 'multipole', or a custom grouping array."
                )
            elif group_modes_by == "l":
                unique_modes, self.mode_groups = self.xp.unique(
                    self.mode_result.modes_arr[:, 0], return_inverse=True
                )
            elif group_modes_by == "m":
                unique_modes, self.mode_groups = self.xp.unique(
                    self.mode_result.modes_arr[:, 1], return_inverse=True
                )
            elif group_modes_by == "multipole":
                unique_modes, self.mode_groups = self.xp.unique(
                    self.mode_result.modes_arr[:, :2], axis=0, return_inverse=True
                )
            self.num_mode_groups = 2 * len(unique_modes)  # include conjugate modes
            self.mode_groups = self.mode_groups.astype(np.int32)
        else:
            self.num_mode_groups = 2 * len(
                self.xp.unique(group_modes_by)
            )  # include conjugate modes
            self.mode_groups = group_modes_by

        if out is not None:
            self.out = out
        else:
            if self.mode_groups is not None:
                self.out = self.xp.zeros(
                    (self.num_mode_groups, self.num_pts + self.num_pts_pad),
                    dtype=self.xp.complex128,
                )
            else:
                self.out = self.xp.zeros(
                    (self.num_pts + self.num_pts_pad,), dtype=self.xp.complex128
                )

        self._check_allocated_output_memory()

        if output_type == "polarisations":
            self._get_polarisations(*args, dt=dt, t_out=t_out, f_out=f_out, **kwargs)

        # get the waveform summed in place
        # self.sum(*args, dt=dt, t_out=t_out, f_out=f_out, **kwargs)
        return self.out
