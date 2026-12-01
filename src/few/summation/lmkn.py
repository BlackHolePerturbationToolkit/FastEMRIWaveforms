from typing import TYPE_CHECKING, Callable

import numpy as np

from ..core.citations import REFERENCE
from ..core.globals import get_logger
from ..interpolate.piecewise import StackedCubicSplineInterpolant
from ..numerics.arrays import unique_rows
from .base import (
    InterpolatedFDSummationBase,
    InterpolatedTDSummationBase,
    SummationBase,
)

if TYPE_CHECKING:
    from ..core.modules import xp_ndarray


class LMKNInterpolatedModeSumBase(SummationBase):
    """Shared set-up for summing interpolated mode amplitudes specified according to the
    `(l, m, k, n)` convention, in either the time or the frequency domain.

    On initialisation, this class builds cubic spline interpolants of the mode amplitudes and
    collects the 8-coefficient phase splines of the trajectory. Subclasses supply the output
    domain and the `sum` method.

    The amplitude splines (`spline`) may store the modes in a different order from
    `mode_result` due to internal sorting for improved mode-sum efficiency.
    See `mode_order` for the new ordering relative to `mode_result.modes_arr`, and
    `spline_modes_arr` for the new (l, m, k, n) labels these correspond to.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: write a custom method for constructing this array that pads missing phases in an input list of labels with zeroes
        # ------
        phase_interp_coeffs = self.trajectory_result.get_spline_coefficients_for_labels(
            ["Phi_phi", "Phi_theta", "Phi_r"]
        )

        self.phase_interp_array = self.xp.transpose(
            self.xp.asarray(phase_interp_coeffs), [2, 0, 1]
        ).flatten()
        # ------

        self._mode_order = self._summation_mode_order()

        amp_modes = self.mode_result.get_amplitudes(
            apply_mass_distance_amplitude_scaling=self.apply_mass_distance_amplitude_scaling
        )
        amp_modes = self._apply_mode_order(amp_modes.T)
        y_all = self.xp.concatenate((amp_modes.real, amp_modes.imag), axis=0)

        self.t_knots = self.xp.asarray(self.trajectory_result.t, dtype=np.float64)
        self.spline = self.build_with_same_backend(
            StackedCubicSplineInterpolant, args=[self.t_knots, y_all]
        )

    def _summation_mode_order(self) -> "xp_ndarray | None":
        """Order in which the kernels receive the modes, as indices into `mode_result.modes_arr`,
        or None to keep the stored order. Only affects summation efficiency."""
        return None

    def _apply_mode_order(self, arr: "xp_ndarray") -> "xp_ndarray":
        """Reorder the leading (per-mode) axis of `arr` into summation order."""
        return arr if self._mode_order is None else arr[self._mode_order]

    @property
    def mode_order(self) -> "xp_ndarray":
        """Indices into `mode_result.modes_arr` giving the order of the modes in `spline` (and in
        the summation kernels), which may differ from the order `mode_result` stores them in.

        Row `i` of `spline` interpolates the real part of the amplitude of mode
        `mode_result.modes_arr[mode_order[i]]`, and row `i + num_modes` its imaginary part.
        """
        if self._mode_order is None:
            return self.xp.arange(self.mode_result.modes_arr.shape[0])
        return self._mode_order

    @property
    def spline_modes_arr(self) -> "xp_ndarray":
        """`(l, m, k, n)` indices of the modes in the order of the rows of `spline`, i.e.
        `mode_result.modes_arr[mode_order]`, with shape `(num_modes, 4)`."""
        return self._apply_mode_order(self.xp.asarray(self.mode_result.modes_arr))

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def mode_grouping_options(self) -> list[str]:
        """One group per `(l, m, k, n)`, per `l`, per `m`, or per `(l, m)`.
        "mode" produces `2 * num_modes` output rows."""
        return ["mode", "l", "m", "multipole"]

    def perform_custom_mode_grouping(self, group_modes_by: str):
        """Group the stored `m >= 0` modes and label every output row with its mode indices.

        Conjugate labels apply `(l, m, k, n) -> (l, -m, -k, -n)`. `l` is invariant, so its two
        blocks share a label and are summed on lookup. `m = 0` modes are left self-conjugate, as
        the kernel writes no conjugate row for them and `(l, 0, -k, -n)` is a mode in its own right.
        """
        modes_arr = self.mode_result.modes_arr

        if group_modes_by == "mode":
            self.mode_groups = self.xp.arange(modes_arr.shape[0])
            labels = modes_arr.copy()
            conjugate_labels = modes_arr.copy()
            conjugate_labels[modes_arr[:, 1] != 0, 1:] *= -1
        elif group_modes_by == "l":
            labels, self.mode_groups = self.xp.unique(
                modes_arr[:, 0], return_inverse=True
            )
            labels = labels[:, None]
            conjugate_labels = labels
        elif group_modes_by == "m":
            labels, self.mode_groups = self.xp.unique(
                modes_arr[:, 1], return_inverse=True
            )
            labels = labels[:, None]
            conjugate_labels = -labels
        elif group_modes_by == "multipole":
            labels, self.mode_groups = unique_rows(self.xp, modes_arr[:, :2])
            conjugate_labels = labels * self.xp.asarray([1, -1])

        self.mode_group_labels = self.xp.concatenate([labels, conjugate_labels])

    def _kernel_grouping_args(self) -> "tuple[bool, int, xp_ndarray]":
        """Mode-grouping arguments for the summation kernels: `(group_modes, num_groups,
        group_inds)`. `num_groups` counts the plus-m groups (half the output rows); the kernels
        ignore it and the dummy `group_inds` when `group_modes` is False."""
        if self.mode_groups is not None and self.num_mode_groups is not None:
            group_inds = self._apply_mode_order(
                self.xp.asarray(self.mode_groups).flatten().astype(np.int32)
            )
            return True, self.num_mode_groups // 2, group_inds
        return False, 0, self.xp.zeros(1, dtype=np.int32)

    @property
    def _mode_inds(self) -> "xp_ndarray":
        """Mode indices flattened as `[l..., m..., k..., n...]`, as the kernels expect."""
        return self.xp.ascontiguousarray(
            self._apply_mode_order(self.xp.asarray(self.mode_result.modes_arr))
            .T.flatten()
            .astype(np.int32)
        )

    @property
    def _ordered_summation_weights(self) -> "xp_ndarray":
        """`summation_weights` with both the plus-m and minus-m blocks in summation order."""
        weights = self.xp.asarray(self.summation_weights)
        if self._mode_order is None:
            return weights
        num_modes = weights.shape[0] // 2
        return self.xp.concatenate(
            (
                weights[:num_modes][self._mode_order],
                weights[num_modes:][self._mode_order],
            )
        )


class LMKNInterpolatedTDModeSum(
    LMKNInterpolatedModeSumBase, InterpolatedTDSummationBase
):
    """Create waveform by interpolating mode amplitudes and phases and summing them together.
    Assumes input mode amplitudes are Fourier modes specified according to the `(l, m, k, n)` convention.

    On initialisation, this class creates cubic spline interpolants for the mode amplitudes.
    Then, when called, these interpolants are evaluated at the requested time nodes and summed
    together with the appropriate ylm values to create the final waveform.

    The modes are summed sorted by `(m, k, n, l)`, whatever order `mode_result` stores them in
    (the order changes the output only by rounding). The kernels evaluate each mode's phasor
    exp(-i (m Phi_phi + k Phi_theta + n Phi_r)) from the previous mode's where possible: modes
    sharing `(m, k, n)` reuse it, and steps of 1 or 2 in `n` within an `(m, k)` run multiply it by
    exp(-i Phi_r) or its square, so sincos is evaluated only at the start of each `(m, k)` run.
    The sort is done once, on initialisation.
    """

    def _summation_mode_order(self) -> "xp_ndarray | None":
        l, m, k, n = self.xp.asarray(self.mode_result.modes_arr).T
        # sort by (m, k, n, l): lexsort sorts by its last key first
        order = self.xp.lexsort(self.xp.stack((l, n, k, m)))
        if bool(self.xp.all(order == self.xp.arange(order.size))):
            return None  # already in summation order: skip the gathers
        return order

    @property
    def get_waveform(self) -> Callable:
        """GPU or CPU waveform generation."""
        return self.backend.get_waveform_wrap

    def sum(
        self,
        /,
        t0: float | None = None,
        dt: float | None = None,
        t_out: "xp_ndarray | None" = None,
        precision: str = "single",
        time_derivative: bool = False,
        **kwargs,
    ):
        r"""Construct waveform with desired output cadence from interpolation data constructed
        on initialisation.

        The modes are summed in `(m, k, n, l)` order whatever order they are stored in (see the class
        docstring), so that the mode phasor within the kernel can be updated by recurrence from a
        cached value, which improves performance by 2-3x.

        Arguments:
            dt: Time spacing between observations in seconds. Ignored if t_out is provided.
            t_out: Custom output time nodes, for time-domain output. Time nodes out of the interpolation
            domain will be filled with zeroes.
            precision: Floating-point precision of the mode summation, "single" (default), "double"
                or "half". The trajectory phases are always evaluated in double precision, but "single"
                performs the rest of the summation (e.g. mode amplitudes, complex exponentials) in single
                precision, which achieves relative errors of ~1e-6 (mismatches of ~1e-13) against "double".
                Use "double" for high-accuracy comparisons or numerical derivatives.
                "half" (gpu-only) merges the modes over l and evaluates the sum as a matrix product on fp16 tensor
                cores (fp32 accumulation), with relative errors of ~5e-4 (mismatches of ~3e-8) against
                "double". Its cost scales with the range of n times the number of distinct (m, k), so it
                is fastest relative to "single" for eccentric waveforms with many modes.
                Does not support mode grouping.
            time_derivative: If True, return the time derivative of the waveform instead of the
                waveform itself. Default is False.
            **kwargs: For flexibility, not used in this module.
        """
        if precision not in ("single", "double", "half"):
            raise ValueError(
                f"precision must be 'single', 'double' or 'half', got {precision!r}."
            )
        if precision == "half":
            if not self.backend.uses_gpu:
                raise ValueError("precision='half' is only available on GPU backends.")
            if self.mode_groups is not None:
                raise ValueError("precision='half' does not support mode grouping.")

        if len(self.t_knots) < 2:
            # Just leave the output array empty as there are no spline segments
            return

        (
            t0,
            dt,
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        ) = self._setup_kernel_args(t0=t0, dt=dt, t_out=t_out)

        if precision == "half":
            self._sum_half(
                t0,
                dt,
                dense_knot_boundary_inds,
                custom_t_grid,
                use_custom_t_grid,
                device,
                time_derivative=bool(time_derivative),
            )
            if unsorted:
                self.out[:] = self.out[inverse_sort_order]
            return

        group_modes, num_groups, group_inds = self._kernel_grouping_args()

        self.get_waveform(
            self.out.reshape(
                -1
            ),  # self.out is already C-contiguous (see _allocate_output_memory)
            self.t_knots,
            self.spline.interp_array,
            self.xp.asarray(self.phase_interp_array),
            self._ordered_summation_weights,
            self._mode_inds,
            dense_knot_boundary_inds,
            len(self.trajectory_result),
            self.spline.ninterps
            // 2,  # number of modes is half the number of interpolants since we stacked real and imag parts
            self.out.shape[-1],
            use_custom_t_grid,
            custom_t_grid,
            t0,
            dt,
            group_modes,
            num_groups,
            group_inds,
            precision == "single",
            device,
            time_derivative=bool(time_derivative),
        )

        if unsorted:
            if self.mode_groups is not None:
                self.out[:] = self.out[:, inverse_sort_order]
            else:
                self.out[:] = self.out[inverse_sort_order]


    # maximum n-tiles (of 4 complex columns each) per kernel block; must match TD_HALF_MAX_NT in interpolate.cu
    _HALF_MAX_NT = 8

    def _half_plan(self) -> dict:
        """Host-side plan for the half-precision sum, from the mode indices alone.

        The kernel evaluates sum_q F2[t, q] (F1 C)[t, q], with one column q of C per distinct
        `(m', k')` (the stored `(m, k)` and, for m != 0, their conjugates `(-m, -k)`) and one pair of
        rows per `n'` in `[n_min, n_max]`, symmetric so that the conjugate `-n` is included. Each mode
        is scattered into cell `(n, (m, k))` with its `Y+` term and, for m != 0, into `(-n, (-m, -k))`
        with its conjugate `Y-` term. The cells are listed in CSR form (sorted by cell, then mode) and
        packed into one int32 array with the column `(m', k')` values, as `get_waveform_half` expects.
        """
        # TODO: this plan depends only on the mode indices, but is rebuilt on the host for every call
        # (copying the modes from the device, numpy work and one upload: ~0.3-0.6 ms, comparable to the
        # whole half-precision sum for small mode sets). Build it in C++ next to the kernel launch, or
        # cache it while the mode set is unchanged.
        xp = self.xp
        # spline rows (and so the kernel's mode indices) are in summation order
        modes = self.spline_modes_arr
        modes = modes.get() if hasattr(modes, "get") else np.asarray(modes)
        l, m, k, n = modes.T.astype(np.int64)
        num_modes = l.size

        span = 2 * (np.abs(k).max() + 1) + 1  # (m, k) -> m * span + k keeps (m, k) lexicographic order
        conj = np.nonzero(m != 0)[0]
        key_plus = m * span + k
        key_conj = -m[conj] * span - k[conj]
        cols = np.unique(np.concatenate([key_plus, key_conj]))
        n_cols_used = cols.size
        nt_total = -(-2 * n_cols_used // 8)
        n_col_blocks = -(-nt_total // self._HALF_MAX_NT)
        nt_block = -(-nt_total // n_col_blocks)
        n_cols = nt_block * n_col_blocks * 4

        n_min = int(min(n.min(), -n.max()))
        n_range = int(max(n.max(), -n.min())) - n_min + 1
        n_ksteps = -(-n_range // 2)  # each k-step covers two values of n'
        n_cells = 2 * n_ksteps * n_cols

        cell = np.concatenate(
            [
                (n - n_min) * n_cols + np.searchsorted(cols, key_plus),
                (-n[conj] - n_min) * n_cols + np.searchsorted(cols, key_conj),
            ]
        )
        entry_mode = np.concatenate([np.arange(num_modes), conj])
        # 0: Y+ term; +-1: conjugate Y- term with the mode symmetry factor (-1)^(l + k)
        entry_kind = np.concatenate(
            [np.zeros(num_modes, np.int64), np.where((l[conj] + k[conj]) & 1, -1, 1)]
        )
        order = np.argsort(cell * num_modes + entry_mode, kind="stable")
        offsets = np.zeros(n_cells + 1, np.int64)
        offsets[1:] = np.cumsum(np.bincount(cell, minlength=n_cells))
        col_m = np.zeros(n_cols, np.int64)
        col_k = np.zeros(n_cols, np.int64)
        col_m[:n_cols_used] = np.floor_divide(cols + span // 2, span)
        col_k[:n_cols_used] = cols - col_m[:n_cols_used] * span

        plan = np.concatenate([offsets, entry_mode[order], entry_kind[order], col_m, col_k])
        return dict(
            plan=xp.asarray(plan.astype(np.int32)),
            n_entries=int(cell.size),
            n_min=n_min,
            n_ksteps=n_ksteps,
            nt_block=nt_block,
            n_col_blocks=n_col_blocks,
            n_cols=n_cols,
            n_cols_used=n_cols_used,
        )

    def _half_derivative_interp_array(self) -> "xp_ndarray":
        """Amplitude spline array for the time derivative of the waveform in the half-precision sum.
        The chain-ruled amplitudes are replaced by cubic Hermite interpolants on each interval. 
        """
        xp = self.xp
        n_knots = len(self.t_knots)
        num_modes = self.spline.ninterps // 2

        # amplitude coefficients in powers of tau = t - t_knot, shape (4, n_segs, num_modes)
        a = self.spline.interp_array.reshape(4, n_knots, 2 * num_modes)[:, :-1]
        a = a[..., :num_modes] + 1j * a[..., num_modes:]
        h = xp.diff(self.t_knots)[:, None]  # (n_segs, 1)

        # A, dA/dt and d2A/dt2 at tau = 0 and tau = h
        A0, dA0, ddA0 = a[0], a[1], 2.0 * a[2]
        A1 = a[0] + h * (a[1] + h * (a[2] + h * a[3]))
        dA1 = a[1] + h * (2.0 * a[2] + 3.0 * h * a[3])
        ddA1 = 2.0 * a[2] + 6.0 * h * a[3]

        # phase coefficients in the nested form of td_sum_eval_phase (in s = tau / h), shape
        # (8, n_segs, 3) for (Phi_phi, Phi_theta, Phi_r); their first and second s-derivatives at
        # s = 0 and s = 1, converted to t-derivatives
        c = xp.asarray(self.phase_interp_array).reshape(8, n_knots, 3)[:, :-1]
        w0 = (c[1] + c[2]) / h
        w1 = (c[1] - c[2] - c[3]) / h
        dw0 = 2.0 * (c[4] + c[3] - c[2]) / h**2
        dw1 = 2.0 * (c[4] + c[5] - c[2] - 2.0 * c[3]) / h**2

        # per-mode frequencies: (n_segs, 3) @ (3, num_modes), with (m, k, n) matching the phases
        mkn = xp.asarray(self.spline_modes_arr)[:, 1:].T.astype(np.float64)
        om0, om1, dom0, dom1 = (w @ mkn for w in (w0, w1, dw0, dw1))

        # B and dB/dt at both knots
        B0 = dA0 - 1j * om0 * A0
        B1 = dA1 - 1j * om1 * A1
        D0 = ddA0 - 1j * (dom0 * A0 + om0 * dA0)
        D1 = ddA1 - 1j * (dom1 * A1 + om1 * dA1)

        # cubic Hermite coefficients in powers of tau
        slope = (B1 - B0) / h
        b = xp.zeros((4, n_knots, num_modes), dtype=np.complex128)
        b[0, :-1] = B0
        b[1, :-1] = D0
        b[2, :-1] = (3.0 * slope - 2.0 * D0 - D1) / h
        b[3, :-1] = (D0 + D1 - 2.0 * slope) / h**2

        out = xp.empty((4, n_knots, 2 * num_modes), dtype=np.float64)
        out[..., :num_modes] = b.real
        out[..., num_modes:] = b.imag
        return out.reshape(-1)

    def _sum_half(
        self,
        t0,
        dt,
        dense_knot_boundary_inds,
        custom_t_grid,
        use_custom_t_grid,
        device,
        time_derivative: bool = False,
    ):
        """Half-precision (tensor-core) summation into `self.out`; see `sum`."""
        xp = self.xp
        interp_array = (
            self._half_derivative_interp_array()
            if time_derivative
            else self.spline.interp_array
        )
        plan = self._half_plan()
        n_segs = len(self.t_knots) - 1
        n_cols, n_ksteps = plan["n_cols"], plan["n_ksteps"]
        # scratch: C (complex, per segment), per-column maxima, fp16 B fragments (2 halves per uint32) and 1 / scale
        C_work = xp.empty(n_segs * 2 * n_ksteps * 4 * n_cols * 2, dtype=np.float64)
        cmax_work = xp.empty(n_segs * n_cols, dtype=np.uint64)
        B_frag = xp.empty(n_segs * n_ksteps * 16 * n_cols, dtype=np.uint32)
        inv_scale = xp.empty(n_segs * n_cols, dtype=np.float32)

        self.backend.get_waveform_half_wrap(
            self.out.reshape(-1),
            self.t_knots,
            interp_array,
            xp.asarray(self.phase_interp_array),
            xp.ascontiguousarray(xp.asarray(self._ordered_summation_weights, dtype=np.complex128)),
            dense_knot_boundary_inds,
            len(self.trajectory_result),
            self.spline.ninterps // 2,
            use_custom_t_grid,
            custom_t_grid,
            t0,
            dt,
            plan["plan"],
            plan["n_entries"],
            plan["n_min"],
            n_ksteps,
            plan["nt_block"],
            plan["n_col_blocks"],
            plan["n_cols_used"],
            C_work,
            cmax_work,
            B_frag,
            inv_scale,
            device,
        )


class LMKNInterpolatedFDModeSum(
    LMKNInterpolatedModeSumBase, InterpolatedFDSummationBase
):
    """Create a frequency-domain waveform from interpolated mode amplitudes and phases using the
    stationary-phase approximation. Assumes input mode amplitudes are Fourier modes specified
    according to the `(l, m, k, n)` convention.

    The output is the Fourier transform `h(f) = ∫ h(t) exp(-2πift) dt` of the complex strain
    `h = h_plus - i h_cross` produced by `LMKNInterpolatedTDModeSum`, with the same shapes,
    mode grouping and weighting options. Mode frequencies are derived from the trajectory's
    phase splines. The output frequencies of the last call are stored in `frequencies`.

    `t0` and `duration` select the time window of the signal being transformed, exactly as they
    do for `LMKNInterpolatedTDModeSum`: only stationary points inside the window contribute, so
    frequencies the source sweeps through before `t0` or after the window's end are absent.
    Times stay on the trajectory's own clock (the Fourier phase is referenced to its `t = 0`,
    not to `t0`), and no edge terms are added for a window that cuts the signal abruptly.
    """

    frequencies: "xp_ndarray | None" = None
    """Output frequencies (Hz) of the most recent call, in the caller's order (sorted for the
    default grid; a custom `f_out` is returned in the order it was given)."""

    _frequency_setup_cache: "tuple | None" = None
    """`(key, (grid, pass A bin ranges, pass B bin ranges))` of the last default-grid call."""

    _warned_degenerate: bool = False
    """Whether the degenerate-mode warning has been emitted by this module."""

    @property
    def get_fd_bin_ranges(self) -> Callable:
        """GPU or CPU per-(mode, segment) output bin ranges."""
        return self.backend.get_fd_bin_ranges_wrap

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.FD] + super().module_references()

    @property
    def _device(self) -> int:
        return self.xp.cuda.Device().id if self.backend.uses_gpu else -1

    def bin_ranges(
        self,
        f: "xp_ndarray",
        sign: float,
        t_lo: float | None = None,
        t_hi: float | None = None,
    ) -> "tuple[xp_ndarray, xp_ndarray]":
        """Inclusive ranges of indices into the sorted frequencies `f` whose values `sign * f` each
        mode sweeps through within each knot interval, restricted to the time window
        `[t_lo, t_hi]` (default: the whole trajectory). Returns `(start, end)` int32 arrays of
        shape `(num_modes, n_knots - 1)`; an empty range has `end < start`."""
        num_modes = self.mode_result.modes_arr.shape[0]
        n_knots = len(self.t_knots)
        start = self.xp.zeros((num_modes, max(n_knots - 1, 0)), dtype=np.int32)
        end = self.xp.zeros((num_modes, max(n_knots - 1, 0)), dtype=np.int32)
        if num_modes == 0 or n_knots < 2:
            # Nothing to sweep: no modes, or too few knots to form a segment. Skip the kernel
            # launch rather than calling it with an empty/degenerate grid.
            return start, end
        f = self.xp.ascontiguousarray(self.xp.asarray(f, dtype=np.float64))
        t_lo = float(self.t_knots[0]) if t_lo is None else float(t_lo)
        t_hi = float(self.t_knots[-1]) if t_hi is None else float(t_hi)
        self.get_fd_bin_ranges(
            start,
            end,
            self.t_knots,
            self.xp.ascontiguousarray(self.phase_interp_array),
            self._mode_inds,
            n_knots,
            num_modes,
            f,
            len(f),
            float(sign),
            t_lo,
            t_hi,
            self._device,
        )
        return start, end

    def _frequency_setup(self, dt, f_out, t_lo: float, t_hi: float) -> tuple:
        """Frequency grid and per-(mode, segment) bin ranges for pass A and, when the grid has
        unpaired bins, pass B. The trajectory and modes are fixed at construction, so a default
        grid's setup depends only on its length, `dt` and the time window, and is reused
        between calls that share them (e.g. grouped and ungrouped calls)."""
        key = None
        if f_out is None and dt is not None:
            key = (
                self.num_pts + self.num_pts_pad,
                float(dt),
                t_lo,
                t_hi,
                self.mode_result.modes_arr.shape[0],
            )
            if (
                self._frequency_setup_cache is not None
                and self._frequency_setup_cache[0] == key
            ):
                return self._frequency_setup_cache[1]

        grid = self._setup_frequency_grid(dt=dt, f_out=f_out)
        ranges_a = self.bin_ranges(grid.f, 1.0, t_lo, t_hi)
        ranges_b = None
        if grid.unpaired_inds.size > 0:
            ranges_b = self.bin_ranges(grid.f[grid.unpaired_inds], -1.0, t_lo, t_hi)
        setup = (grid, ranges_a, ranges_b)
        if key is not None:
            self._frequency_setup_cache = (key, setup)
        return setup

    @property
    def get_waveform_fd(self) -> Callable:
        """GPU or CPU frequency-domain waveform generation."""
        return self.backend.get_waveform_fd_wrap

    @staticmethod
    def _degenerate_modes(modes_arr) -> "xp_ndarray":
        """Mask of modes with `m = k = n = 0`, whose frequency is identically zero, so the
        stationary-phase approximation does not apply."""
        return (modes_arr[:, 1:] == 0).all(axis=1)

    def sum(
        self,
        /,
        t0: float | None = None,
        dt: float | None = None,
        f_out: "xp_ndarray | None" = None,
        polish_steps: int = 1,
        duration: float | None = None,
        time_derivative: bool = False,
        **kwargs,
    ):
        r"""Construct the frequency-domain waveform with the stationary-phase approximation.

        Arguments:
            t0: Start of the time window, on the trajectory's clock. Defaults to the start of the
                trajectory. Stationary points before it do not contribute. It does not shift the
                Fourier phase reference.
            dt: Time cadence in seconds, fixing the default FFT frequency grid. Ignored if f_out is provided.
            f_out: Custom output frequencies in Hz, any spacing. Frequencies swept by no mode are
                filled with zeroes.
            polish_steps: Newton steps refining each stationary time on the exact phase-spline
                frequency after the closed-form cubic solve. Default 1: one Newton step takes the
                stationary times from the Hermite frequency model's ~1e-3 relative accuracy to
                ~1e-6, for about 15% more runtime (measured on a representative fixture: 0.15 s vs.
                0.13 s summing all 153 modes). 0 skips the polish and reproduces the legacy
                (Hermite-only) accuracy. Must be a non-negative Python or numpy integer.
            duration: End time of the window on the trajectory's clock (as for the time-domain
                sum, which samples up to the last multiple of `dt` before it). The window ends at
                `min(duration, end of trajectory)`; defaults to the end of the trajectory.
            time_derivative: If True, return the Fourier transform of the time derivative of the
                waveform instead of that of the waveform itself. Default is False.
            **kwargs: For flexibility, not used in this module.
        """
        if isinstance(polish_steps, bool) or not isinstance(
            polish_steps, (int, np.integer)
        ):
            raise ValueError(
                f"polish_steps must be a non-negative integer; got {polish_steps!r}."
            )
        if polish_steps < 0:
            raise ValueError(f"polish_steps must be non-negative; got {polish_steps}.")
        if bool(self.t_knots[-1] < self.t_knots[0]):
            raise NotImplementedError(
                "Frequency-domain summation does not support trajectories with decreasing time."
            )

        # time window [t_lo, t_hi], on the trajectory's clock, matching the time-domain samples
        t_start, t_end = float(self.t_knots[0]), float(self.t_knots[-1])
        t_lo = t_start if t0 is None else float(t0)
        if not (t_start <= t_lo <= t_end):
            raise ValueError(
                f"t0={t0} is outside the trajectory's time span [{t_start}, {t_end}]."
            )
        # The window ends at `duration` itself rather than at the last time-domain sample, so the
        # default grid and a custom f_out give the same values; the two differ only by the part
        # of the final dt interval that time-domain sampling cannot resolve.
        t_hi = t_end if duration is None else min(float(duration), t_end)

        num_modes = self.mode_result.modes_arr.shape[0]
        if num_modes == 0 or len(self.t_knots) < 2 or t_hi < t_lo:
            # Nothing to sum: no modes, too few knots to form a segment, or an empty time
            # window. Leave `self.out` at its zero-initialised value and skip the kernels.
            grid = self._setup_frequency_grid(dt=dt, f_out=f_out)
            self.frequencies = (
                grid.f
                if grid.inverse_sort_order is None
                else grid.f[grid.inverse_sort_order]
            )
            return

        grid, (bin_start, bin_end), ranges_b = self._frequency_setup(
            dt, f_out, t_lo, t_hi
        )
        self.frequencies = grid.f

        group_modes, num_groups, group_inds = self._kernel_grouping_args()

        # warn once per module, and only about degenerate modes this call actually sums
        degenerate = self._degenerate_modes(self.xp.asarray(self.mode_result.modes_arr))
        if group_modes:
            degenerate = degenerate & (group_inds >= 0)
        if not self._warned_degenerate and bool(self.xp.any(degenerate)):
            self._warned_degenerate = True
            get_logger().warning(
                "Skipping modes with m = k = n = 0: their frequency is identically zero, so the stationary-phase approximation does not apply."
            )

        n_knots = len(self.t_knots)
        phase = self.xp.ascontiguousarray(self.phase_interp_array)
        weights = self.xp.ascontiguousarray(
            self.xp.asarray(self.summation_weights, dtype=np.complex128)
        )
        mode_inds = self._mode_inds

        # Pass A (sign +1) always mirrors: it writes the conjugate term directly to bin i, and
        # the plus-m term to the mirror bin mirror_inds[i] whenever that bin is itself present in
        # the grid (the kernel's write is a no-op wherever mirror_inds[i] < 0). A bin's negation
        # is not always a grid value -- e.g. the unpaired -Nyquist bin of an even-length default
        # grid, or every bin of a one-sided f_out -- so those bins never get their plus-m term
        # from pass A and need a direct evaluation at F = -f (pass B, below).
        self.get_waveform_fd(
            self.out.reshape(
                -1
            ),  # self.out is already C-contiguous (see _allocate_output_memory)
            self.t_knots,
            self.spline.interp_array,
            phase,
            weights,
            mode_inds,
            bin_start,
            bin_end,
            n_knots,
            num_modes,
            self.out.shape[-1],
            grid.f,
            grid.mirror_inds,
            1.0,
            True,
            True,
            group_modes,
            num_groups,
            group_inds,
            int(polish_steps),
            t_lo,
            t_hi,
            self._device,
            time_derivative=bool(time_derivative),
        )

        # Pass B fills in the plus-m term at the bins pass A's mirror write could not reach
        # (grid.unpaired_inds), evaluated directly on that sub-grid with sign -1, then added
        # into out at those same columns. Fixes test_positive_only_f_out_matches_default_grid,
        # test_mixed_f_out_matches_default_grid, test_positive_f_out_with_zero_matches_default_grid.
        if grid.unpaired_inds.size > 0:
            f_sub = grid.f[grid.unpaired_inds]
            bin_start_sub, bin_end_sub = ranges_b
            buffer = self.xp.zeros(
                self.out.shape[:-1] + (f_sub.size,), dtype=np.complex128
            )
            self.get_waveform_fd(
                buffer.reshape(-1),
                self.t_knots,
                self.spline.interp_array,
                phase,
                weights,
                mode_inds,
                bin_start_sub,
                bin_end_sub,
                n_knots,
                num_modes,
                f_sub.size,
                f_sub,
                grid.mirror_inds[grid.unpaired_inds],
                -1.0,
                False,
                False,
                group_modes,
                num_groups,
                group_inds,
                int(polish_steps),
                t_lo,
                t_hi,
                self._device,
                time_derivative=bool(time_derivative),
            )
            self.out[..., grid.unpaired_inds] += buffer

        if grid.inverse_sort_order is not None:
            n_f = grid.f.size
            if self.mode_groups is not None:
                self.out[:, :n_f] = self.out[:, :n_f][:, grid.inverse_sort_order]
            else:
                self.out[:n_f] = self.out[:n_f][grid.inverse_sort_order]
            self.frequencies = grid.f[grid.inverse_sort_order]


class LMKNDirectTDModeSum(SummationBase):
    """Create waveform by direct summation.

    This class sums the amplitude and phase information as received;
    no interpolation with respect to time is performed.

    `LMKNDirectTDModeSum` does not currently support mode grouping.
    Only waveform polarisations can be returned.
    """

    @classmethod
    def supported_backends(cls):
        return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()  # TODO: why is this?

    @property
    def output_domain(self) -> str:
        return "td"

    def sum(
        self,
        /,
        t_out: None = None,
        time_derivative: bool = False,
        **kwargs,
    ):
        r"""Direct summation module.

        This function directly sums the amplitude and phase information, weighting modes by
        their corresponding spin-weighted spherical harmonics.

        Arguments:
            t_out: Ignored. Added for flexibility, but not used in this module as no interpolation is performed.
            time_derivative: Not supported, as this module fits no amplitude splines to take
                derivatives of. Must be False.
            **kwargs: For flexibility, not used in this module.

        """
        if time_derivative:
            raise NotImplementedError(
                "time_derivative is not supported by LMKNDirectTDModeSum; use LMKNInterpolatedTDModeSum."
            )

        if self.mode_groups is not None:
            raise NotImplementedError(
                "Mode grouping is not implemented for LMKNDirectTDModeSum."
            )

        if t_out is not None:
            from few import get_logger

            get_logger().warning(
                "t_out is provided but will be ignored in LMKNDirectTDModeSum, as no interpolation is performed."
            )

        Phi_phi = self.xp.asarray(
            self.trajectory_result.get(
                "Phi_phi", default=0.0, cast_to_npoint_array=True
            )
        )
        Phi_theta = self.xp.asarray(
            self.trajectory_result.get(
                "Phi_theta", default=0.0, cast_to_npoint_array=True
            )
        )
        Phi_r = self.xp.asarray(
            self.trajectory_result.get("Phi_r", default=0.0, cast_to_npoint_array=True)
        )

        amplitudes = self.xp.asarray(
            self.mode_result.get_amplitudes(
                apply_mass_distance_amplitude_scaling=self.apply_mass_distance_amplitude_scaling
            )
        )
        weights = self.xp.asarray(self.summation_weights)

        (l_arr, m_arr, k_arr, n_arr) = self.xp.asarray(self.mode_result.modes_arr.T)

        # waveform with m >= 0
        w1 = self.xp.sum(
            weights[self.xp.newaxis, : amplitudes.shape[1]]
            * amplitudes
            * self.xp.exp(
                -1j
                * (
                    m_arr[self.xp.newaxis, :] * Phi_phi[:, self.xp.newaxis]
                    + k_arr[self.xp.newaxis, :] * Phi_theta[:, self.xp.newaxis]
                    + n_arr[self.xp.newaxis, :] * Phi_r[:, self.xp.newaxis]
                )
            ),
            axis=1,
        )

        inds = self.xp.where(m_arr > 0)[0]

        # waveform sum where m < 0
        w2 = self.xp.sum(
            (m_arr[self.xp.newaxis, inds] > 0)
            * (-1) ** (l_arr + k_arr)[self.xp.newaxis, inds]
            * weights[self.xp.newaxis, amplitudes.shape[1] :][:, inds]
            * self.xp.conj(amplitudes[:, inds])
            * self.xp.exp(
                -1j
                * (
                    -m_arr[self.xp.newaxis, inds] * Phi_phi[:, self.xp.newaxis]
                    - k_arr[self.xp.newaxis, inds] * Phi_theta[:, self.xp.newaxis]
                    - n_arr[self.xp.newaxis, inds] * Phi_r[:, self.xp.newaxis]
                )
            ),
            axis=1,
        )

        # they can be directly summed
        # the base class function __call__ will return the waveform
        self.out[: self.num_pts] = w1 + w2
