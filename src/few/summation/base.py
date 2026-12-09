import dataclasses
import inspect
from abc import abstractmethod
from typing import TYPE_CHECKING, Tuple

import numpy as np

from ..core.globals import get_logger
from ..core.kwargs import check_unused_kwargs
from ..core.modules import BackendLike, ParallelModuleBase, xp_ndarray

if TYPE_CHECKING:
    from ..amplitude.generator import ModeResult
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
        mode_result: "ModeResult | None" = None,
        output_frame: str = "detector",
        /,
        force_backend: BackendLike = None,
    ):
        """
        Initialise the summation module.

        Arguments:
            trajectory_result: A `TrajectoryResult` object containing the trajectory data.
            mode_result: A `ModeResult` object containing the mode amplitudes along the trajectory. Can be set to None if the summation module
            does not require mode amplitudes (e.g. for kludge waveform models), but is required for self-force waveform models.
            output_frame: The frame in which the waveform is to be output. Must be "source" or "detector". Defaults to "detector".
            force_backend: Optional argument to specify the backend for parallelisation. Default is None, which uses the default backend.
        """
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.trajectory_result = trajectory_result
        self.mode_result = mode_result
        self.output_frame = output_frame

        # define transformation flags based on output frame and mode result frame
        self.apply_polarization_angle = (
            self.mode_result is not None and self.output_frame != self.mode_result.frame
        )
        self.apply_mass_distance_amplitude_scaling = (
            False if self.output_frame == "source" else True
        )

        self.num_pts: int = 0
        """Number of points in the output waveform."""

        self.num_pts_pad: int = 0
        """Number of points to pad the output waveform with, if padding is enabled."""

        self.num_mode_groups: int | None = None
        """Number of mode groups to sum over, if mode grouping is enabled."""

        self.mode_groups: xp_ndarray | None = None
        """Array of group indices for each mode, if mode grouping is enabled."""

        self.mode_group_labels: xp_ndarray | None = None
        """Mode indices labelling each output row, shape (num_mode_groups, num mode index labels):
        the plus-m block followed by the conjugate block. None when no grouping is active, or when a
        custom grouping array was supplied, as such an array carries no mode indices."""

        self.apply_harmonics: bool = True
        """Whether mode amplitudes are weighted by the spin-weighted spherical harmonics
        at the source-frame viewing angles. Set per call by `__call__`."""

    @property
    @abstractmethod
    def output_domain(self) -> str:
        """Output domain of the waveform; currently, either 'td' or 'fd'."""
        raise NotImplementedError

    @abstractmethod
    def sum(self, *args, **kwargs) -> None:
        raise NotImplementedError

    SUM_COMMON_KWARGS = ("t0", "dt", "t_out", "f_out", "duration")
    """Keyword arguments that :meth:`__call__` passes to every :meth:`sum`, used or not."""

    def _check_unused_sum_kwargs(self, kwargs: dict) -> None:
        """Report the keyword arguments of :meth:`sum` that it does not use (see
        :func:`~few.core.kwargs.check_unused_kwargs`), except the ones passed to every
        implementation."""
        check_unused_kwargs(
            kwargs, f"{type(self).__name__}.sum", ignore=self.SUM_COMMON_KWARGS
        )

    def _set_number_of_input_points(
        self,
        t_nodes: xp_ndarray,
        t0: float | None = None,
        duration: float | None = None,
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
            duration: Maximum observing duration in seconds, measured along the trajectory from its first time node.
            When `pad_output=True`, the number of output points is determined by ::math::`floor(duration / dt) * dt + 1`
            if the trajectory is shorter than duration, and by the input trajectory time nodes otherwise.
            If not provided, the maximum duration requested for the trajectory evaluation will be used.
            t0: Reference observing time. If not provided, the initial time of the input trajectory will be used.
            For a backwards trajectory (decreasing time nodes) the output grid runs backwards in time from t0.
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

        t_first, t_last = float(t_nodes[0]), float(t_nodes[-1])
        t0 = t_first if t0 is None else t0
        # time nodes decrease along a backwards trajectory, whose output runs backwards from t0:
        # count samples in u = direction * t, which increases along the trajectory either way
        direction = 1.0 if t_last >= t_first else -1.0
        u0, u_first, u_last = direction * t0, direction * t_first, direction * t_last
        if not (u_first <= u0 <= u_last):
            raise ValueError(
                f"Reference time t0={t0} is out of bounds of the input trajectory time nodes [{t_first}, {t_last}]."
            )

        self.num_pts = int((u_last - u0) / dt) + 1
        self.num_pts_pad = 0

        # the duration is a span measured along the trajectory from its first node, like t_max
        if duration is None:
            duration = self.trajectory_result.t_max
        floored_duration = int((u_first + duration - u0) / dt) * dt
        if floored_duration < u_last - u0:
            self.num_pts = int(floored_duration / dt) + 1
        elif pad_output:
            self.num_pts_pad = int(floored_duration / dt) + 1 - self.num_pts

    def _allocate_output_memory(self, out: xp_ndarray | None = None):
        """
        Allocate memory for the output waveform based on sample cadence and mode grouping configuration.
        If a custom output array is provided, ensures it has compatible dimensions and is contiguous in memory.

        Arguments:
            out: Optional output array to store the waveform. If None, a new array will be allocated.
        """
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

        if (
            self.out.dtype != np.complex128
            or not self.out.flags.c_contiguous
            or not getattr(self.out.flags, "writeable", True)
        ):
            raise ValueError(
                "Provided output array is not a writeable C-contiguous array of dtype complex128."
            )

    @property
    def coefficients(self) -> Tuple["xp_ndarray", ...]:
        """
        Return all interpolation coefficients used for summation. The specific coefficients returned will depend on the summation module and its configuration.
        This will generally return the spline coefficients for the mode amplitudes and phases along the trajectory.
        """
        return ()

    @property
    def summation_weights(self) -> xp_ndarray:
        """Per-mode complex weights for the summation kernels, laid out as
        `[plus-m block | minus-m block]` with length `2 * num_modes`.

        Returns the spherical harmonics when `apply_harmonics` is True, and the mode
        selection weights alone when False. The conjugate-mode symmetry factor is
        applied by the kernel.
        """
        if self.mode_result is None:
            raise ValueError(
                "No mode result available; cannot resolve summation weights."
            )

        if self.apply_harmonics:
            return self.mode_result.get_angular_harmonics(
                apply_polarization_angle=self.apply_polarization_angle
            )

        weights = self.mode_result.selection_weights
        if weights is None:
            weights = self.xp.ones(
                2 * self.mode_result.amplitudes.shape[-1], dtype=self.xp.complex128
            )
        return weights

    @property
    def mode_grouping_options(self) -> list[str]:
        """
        List of in-built custom mode grouping options for this summation module.
        """
        return []

    def perform_custom_mode_grouping(self, group_modes_by: str):
        """
        Resolve the mode grouping for the summation when a custom grouping option is specified.
        This method should set the `self.mode_groups` and `self.mode_group_labels` attributes according to the specified grouping,
        and should be overridden by summation modules which support custom grouping options.
        The `group_modes_by` argument will be a string corresponding to one of the options in the `mode_grouping_options` attribute.

        `self.mode_group_labels` must carry one row of mode indices per output row, the plus-m group
        labels followed by their conjugate counterparts. Rows sharing a label are summed by
        `get_mode_group_dict`.
        """
        pass

    def get_mode_group_dict(self, out: xp_ndarray) -> dict:
        """Key the rows of a grouped output array by their mode indices.

        Arguments:
            out: Grouped output array, as returned by `__call__`.
        Returns:
            Mapping of mode indices to waveform, in output row order. Every value is a view of a row
            of `out`; rows sharing a label are accumulated into the first such row, so `out` is
            consolidated in place and its later duplicate rows are left stale. Modes excluded by
            `include_minus_modes=False` are present with zero values, as selection zeroes weights.
        """
        if self.mode_group_labels is None:
            raise ValueError(
                "Dictionary output requires `group_modes_by` to name one of "
                f"{self.mode_grouping_options}."
            )

        if len(self.mode_group_labels) != self.num_mode_groups:
            raise ValueError(
                f"Have {len(self.mode_group_labels)} mode group labels for "
                f"{self.num_mode_groups} output rows."
            )

        to_host = self.xp.asnumpy if hasattr(self.xp, "asnumpy") else np.asarray

        output = {}
        for row, label in enumerate(to_host(self.mode_group_labels)):
            key = (
                int(label[0])
                if len(label) == 1
                else tuple(int(index) for index in label)
            )
            if key in output:
                output[key] += out[row]
            else:
                output[key] = out[row]
        return output

    def _check_sum_keywords(self, kwargs: dict) -> None:
        """Report the keyword arguments which `sum` does not name (see
        :func:`~few.core.kwargs.check_unused_kwargs`).

        `sum` methods take ``**kwargs`` so that they can leave aside the output settings they
        have no use for (e.g. ``f_out`` in the time domain), which would otherwise also swallow
        a misspelt or unsupported option. Reading the signature covers every implementation,
        including those which do not call :meth:`_check_unused_sum_kwargs` themselves.
        """
        parameters = inspect.signature(self.sum).parameters
        named = {
            name
            for name, parameter in parameters.items()
            if parameter.kind
            in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        }
        check_unused_kwargs(
            kwargs, f"{type(self).__name__}.sum", ignore=named, known=named
        )

    def __call__(
        self,
        *args,
        t0: float | None = None,
        duration: float | None = None,
        dt: float | None = None,
        pad_output: bool = True,
        out: xp_ndarray | None = None,
        t_out: xp_ndarray | None = None,
        f_out: xp_ndarray | None = None,
        modes_to_include: xp_ndarray | None = None,
        group_modes_by: xp_ndarray | str | None = None,
        apply_harmonics: bool = True,
        **kwargs,
    ) -> xp_ndarray:
        """Construct waveform polarisations / multipoles / modes from mode amplitudes along the input trajectory.

        Arguments:
            *args: Positional arguments to pass to the `sum` method.
            t0: Reference observing time. If not provided, the initial time of the input trajectory will be used.
                Will be ignored if `t_out` is provided.
            duration: Observing duration in seconds. Will be ignored if `t_out` is provided.
            dt: Cadence of observations in seconds (inverse of sampling rate). Will be ignored if `t_out` is provided.
            pad_output: If True, pads the output waveform with zeroes according to the specified
                total observation time. Default is True.
            out: Optional output array to store the waveform. If None, a new array will be
                allocated. If provided, the shape of the array must be compatible with the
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

                The output array will have shape (2 * num_groups, num_output_points), where num_groups is the number of unique group labels.
                Rows [0, num_groups) hold the m >= 0 contribution of each group and rows [num_groups, 2 * num_groups) their conjugate counterparts.
                All modes must be constructed with the same output configuration (domain and cadence / grid).
            apply_harmonics: If True, weight mode amplitudes by the spin-weighted spherical
                harmonics at the source-frame viewing angles, giving waveform polarisations.
                If False, apply mode selection only, giving bare mode amplitudes that carry no
                dependence on the viewing angles. Default is True.
            **kwargs: Additional keyword arguments to pass to the `sum` method.
        """
        self._check_sum_keywords(kwargs)

        self.apply_harmonics = apply_harmonics

        self._set_number_of_input_points(
            t0=t0,
            t_nodes=self.trajectory_result.t,
            duration=duration,
            dt=dt,
            pad_output=pad_output,
            t_or_f_out=t_out if self.output_domain == "td" else f_out,
        )

        self.mode_group_labels = None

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
            else:
                self.perform_custom_mode_grouping(group_modes_by)

        else:
            self.mode_groups = group_modes_by

        if self.mode_groups is not None:
            self.mode_groups = self.xp.asarray(self.mode_groups, dtype=np.int32)
            self.num_mode_groups = 2 * (
                int(self.xp.max(self.mode_groups)) + 1
            )  # include conjugate modes
        else:
            self.num_mode_groups = None

        self._allocate_output_memory(out=out)
        self.sum(
            *args, t0=t0, dt=dt, t_out=t_out, f_out=f_out, duration=duration, **kwargs
        )
        return self.out


class InterpolatedTDSummationBase(SummationBase):
    """
    Base class for summation modules which perform interpolation of input quantities, defining a helper method
    for setting up interpolation configuration based on output-related keyword arguments.
    """

    @property
    def output_domain(self) -> str:
        return "td"

    def _setup_kernel_args(
        self,
        t0: float | None = None,
        dt: float | None = None,
        t_out: xp_ndarray | None = None,
    ) -> tuple[
        float, float, xp_ndarray, xp_ndarray, bool, bool, xp_ndarray | None, int
    ]:
        # handle both forward and backward integration
        direction = 1.0 if self.t_knots[-1] >= self.t_knots[0] else -1.0
        u_knots = direction * self.t_knots

        # default to that of the trajectory if epoch not specified
        t0 = float(self.t_knots[0]) if t0 is None else t0
        dt = 0.0 if t_out is not None else dt
        if dt is None:
            raise ValueError("Must provide dt or t_out for interpolated summation.")

        unsorted = False
        inverse_sort_order = None

        # Set up custom grid and knot boundary indices for interpolation in the kernel.
        # dense_knot_boundary_inds[i] is the first output sample of knot segment i; samples
        # before the first knot or after the last are skipped by the kernel and left as zero
        if t_out is None:
            custom_t_grid = self.xp.zeros(
                1, dtype=np.float64
            )  # the kernel expects an array
            use_custom_t_grid = False

            u0 = direction * t0
            dense_knot_boundary_inds = self.xp.ceil((u_knots - u0) / dt)
            # include a sample that falls exactly on the final knot
            dense_knot_boundary_inds[-1] = self.xp.floor((u_knots[-1] - u0) / dt) + 1
            dense_knot_boundary_inds = self.xp.clip(
                dense_knot_boundary_inds, 0, self.num_pts
            ).astype(np.int32)
            dt = direction * dt

        else:
            use_custom_t_grid = True

            # the kernel expects samples ordered along the trajectory: if t_out is not, sort it
            # and unsort after interpolation
            # TODO: determine if we want to support this, as even just checking may increase runtime
            custom_t_grid = self.xp.asarray(t_out, dtype=np.float64)
            t_out_order = self.xp.argsort(direction * custom_t_grid)
            in_order = self.xp.arange(self.num_pts)

            if not self.xp.all(t_out_order == in_order):
                # a grid running against the trajectory (e.g. ascending times for a backwards
                # trajectory) is an expected request and only needs reversing
                if not self.xp.all(t_out_order == in_order[::-1]):
                    get_logger().warning(
                        "t_out is unsorted. The output waveform will require additional sorting operations after summation, which may increase memory costs and runtime."
                    )
                unsorted = True
                inverse_sort_order = self.xp.argsort(t_out_order)
                custom_t_grid = custom_t_grid[t_out_order]

            # the kernel reads the grid through a raw pointer, so a strided view (e.g. t[::-1])
            # must be copied into contiguous memory
            custom_t_grid = self.xp.ascontiguousarray(custom_t_grid)

            u_grid = direction * custom_t_grid
            dense_knot_boundary_inds = self.xp.searchsorted(
                u_grid, u_knots, side="right"
            )
            # samples exactly on the first knot belong to the first segment
            dense_knot_boundary_inds[0] = self.xp.searchsorted(
                u_grid, u_knots[:1], side="left"
            )[0]
            dense_knot_boundary_inds = self.xp.clip(
                dense_knot_boundary_inds, 0, self.num_pts
            ).astype(np.int32)

        device = self.xp.cuda.Device().id if self.backend.uses_cuda else -1

        return (
            t0,
            dt,
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        )


@dataclasses.dataclass
class FrequencyGrid:
    """Sorted output frequencies for frequency-domain summation, with the index of each
    frequency's negation."""

    f: xp_ndarray
    """Output frequencies in Hz, sorted ascending."""

    mirror_inds: xp_ndarray
    """Index of `-f[i]` in `f`, or -1 when `-f[i]` is not a grid value."""

    unpaired_inds: xp_ndarray
    """Indices `i` with `mirror_inds[i] < 0`: bins whose negation is not itself a grid value, so
    the plus-m term cannot be written there by mirroring the conjugate-term computation at its
    partner bin and instead needs a direct evaluation at those bins. Empty when every bin is
    paired."""

    inverse_sort_order: xp_ndarray | None
    """Permutation restoring the caller's order of a custom `f_out`, or None if already sorted."""


class InterpolatedFDSummationBase(SummationBase):
    """
    Base class for summation modules which build frequency-domain output from interpolated
    input quantities, defining a helper method for setting up the output frequency grid.
    """

    @property
    def output_domain(self) -> str:
        return "fd"

    def _setup_frequency_grid(
        self,
        dt: float | None = None,
        f_out: xp_ndarray | None = None,
    ) -> FrequencyGrid:
        """Build the output frequency grid.

        Arguments:
            dt: Time cadence in seconds. With no `f_out`, the grid is the `fftshift`-ordered
                FFT grid of `num_pts + num_pts_pad` samples at this cadence.
            f_out: Custom output frequencies in Hz, any spacing. Sorted internally if unsorted.
        """
        inverse_sort_order = None
        if f_out is None:
            if dt is None:
                raise ValueError(
                    "Must provide dt or f_out for interpolated frequency-domain summation."
                )
            n = self.num_pts + self.num_pts_pad
            # built by hand rather than with fftfreq, as numpy and cupy differ slightly
            f = self.xp.concatenate(
                (self.xp.arange(-(n // 2), 0), self.xp.arange(0, (n - 1) // 2 + 1))
            ).astype(np.float64) / (n * dt)
        else:
            f = self.xp.asarray(f_out, dtype=np.float64)
            if f.size == 0:
                raise ValueError("f_out must contain at least one frequency.")
            # judge sortedness directly: an unstable argsort permutes repeated values, so
            # comparing argsort(f) with arange would flag a sorted f_out with repeats
            if not bool(self.xp.all(f[1:] >= f[:-1])):
                get_logger().warning(
                    "f_out is unsorted. The output waveform will require additional sorting operations after summation, which may increase memory costs and runtime."
                )
                order = self.xp.argsort(f, kind="stable")
                inverse_sort_order = self.xp.argsort(order)
                f = f[order]
        f = self.xp.ascontiguousarray(f)

        candidates = self.xp.clip(self.xp.searchsorted(f, -f), 0, f.size - 1)
        tolerance = 1e-12 * float(self.xp.max(self.xp.abs(f)))
        matched = self.xp.abs(f[candidates] + f) <= tolerance
        mirror_inds = self.xp.where(matched, candidates, -1).astype(np.int32)

        # Matching by nearest-candidate search is not one-to-one: with duplicate f_out values,
        # several bins can each find the same negation candidate (e.g. f_out = [f_j, f_i, f_i]
        # with f_j = -f_i both match f_i to f_j, and both f_i copies match f_j to the *same*
        # index). Keep a mirror only when it points back: mirror_inds[mirror_inds[i]] == i.
        # A bin whose reciprocal fails is left unpaired, so it gets its plus-m term from the
        # direct pass-B evaluation instead of a duplicated / missing mirror write.
        safe_mirror = self.xp.clip(mirror_inds, 0, f.size - 1)
        reciprocal = mirror_inds[safe_mirror] == self.xp.arange(f.size)
        mirror_inds = self.xp.where(
            (mirror_inds >= 0) & reciprocal, mirror_inds, -1
        ).astype(np.int32)

        unpaired_inds = self.xp.ascontiguousarray(
            self.xp.where(mirror_inds < 0)[0].astype(np.int32)
        )

        return FrequencyGrid(
            f=f,
            mirror_inds=self.xp.ascontiguousarray(mirror_inds),
            unpaired_inds=unpaired_inds,
            inverse_sort_order=inverse_sort_order,
        )
