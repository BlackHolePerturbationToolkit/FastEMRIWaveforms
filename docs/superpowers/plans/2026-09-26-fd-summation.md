# Frequency-Domain SPA Summation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy `FDInterpolatedModeSum` with `LMKNInterpolatedFDModeSum`, a stationary-phase frequency-domain mode sum that mirrors `LMKNInterpolatedTDModeSum` in API, grouping and output conventions.

**Architecture:** A shared `LMKNInterpolatedModeSumBase` holds the amplitude/phase spline set-up and mode grouping for both domains. `InterpolatedFDSummationBase` builds the frequency grid. Two new C++/CUDA kernels in `interpolate.cu` do the work: `fd_bin_ranges` finds, per (mode, knot segment), which output bins a mode sweeps through. `make_waveform_fd` finds the stationary points of each bin in each segment and accumulates the SPA value into plus-m and conjugate outputs. Mode frequencies come only from the trajectory's 8-coefficient phase spline.

**Tech Stack:** Python (numpy / cupy via `self.xp`), Cython (`pyinterp.pyx`), C++/CUDA (`interpolate.cu`, one source compiled for CPU and GPU), pytest, scikit-build editable install.

**Spec:** `docs/superpowers/specs/2026-09-26-fd-summation-design.md`

## Global Constraints

- Python env: `few-env` only. `PY=/Users/znasipak/miniforge3/envs/few-env/bin/python`. Never use the base miniforge python (stale install, different numerics).
- Run tests: `$PY -m pytest src/few/tests/<file> -q -p no:cacheprovider` from the repo root.
- Rebuild after any `.cu`, `.hh` or `.pyx` change: `$PY -m pip install -e . --no-build-isolation` from the repo root (scikit-build; a stale build breaks `import few`).
- Branch: `refactoring-fd-summation`. Commit after every task. End each commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Output convention: `out(f) = ∫ h(t) e^{-2πift} dt` with absolute trajectory time. Default grid `f = arange(-(N//2), (N-1)//2 + 1) / (N·dt)`, so `out ≈ dt · fftshift(fft(h_td))`.
- Output layout identical to TD: `(N,)` ungrouped, or `(2G, N)` grouped with plus-m rows `[0, G)` then conjugate rows `[G, 2G)`. No conjugate contribution for `m = 0`.
- Phase-spline layout shared with TD: `phase_interp_array[c * (3 * n_knots) + 3 * knot + phase]`, `c = 0..7`, `phase ∈ {Phi_phi, Phi_theta, Phi_r}`. Amplitude layout shared with TD: `interp_array[c * n_knots * 2 * num_modes + knot * 2 * num_modes + mode]` (real), `+ num_modes` (imag), cubic in `x = t - t_knot`.
- Conjugate-mode factor `(-1)^(l+k)` is applied inside the kernel, exactly as in TD.
- Stationary points: closed-form real-arithmetic cubic solve of the per-segment Hermite frequency model, with everything independent of the target frequency precomputed per (mode, segment). Newton polish on the exact phase-spline frequency is optional via `polish_steps` (default 0, as in legacy). Efficiency matters: no iterative solve in the default per-bin path.
- Trajectories with decreasing `t` raise `NotImplementedError`.
- Out of scope: h̃+/h̃× split, OpenMP, methods other than SPA.

## Review Focus

These are the input classes most likely to bite a user that no single spec test targets directly. Each has a test in the owning task:

1. **Nyquist bin on an even-length default grid:** `out[..., 0]` gets no plus-m term, and no write ever goes out of bounds, even when a mode's frequency reaches `−Nyquist`. Pinned in Task 4 (`test_even_grid_nyquist_bin_has_no_plus_term`).
2. **Degenerate or near-degenerate Hermite cubic (frequency constant, linear or quadratic across a segment):** the closed-form solver must fall back to the quadratic/linear formula, not return NaN or drop bins. Pinned in Task 3 (`test_bin_ranges_for_linear_frequency_segment`) and Task 4 (`test_synthetic_chirp_matches_analytic_spa`, analytic chirps through both kernels).
3. **Custom `f_out` entirely on one side of zero (e.g. positive frequencies only):** the grid counts as "symmetric" (no in-range partners missing), so pass B must not run and the plus terms fall off-grid silently. Pinned in Task 5 (`test_positive_only_f_out_matches_default_grid`).
4. **Backwards-integrated trajectory:** a clear `NotImplementedError`, not silent garbage. Pinned in Task 4 (`test_backwards_trajectory_raises`).
5. **User-supplied `out` longer than the grid:** writes stay within the first `N` columns of each row. Pinned in Task 5 (`test_oversized_out_is_written_only_in_grid_columns`).

---

## File Structure

| File | Responsibility |
|---|---|
| `src/few/summation/base.py` | `InterpolatedFDSummationBase` + `FrequencyGrid` dataclass: grid construction, mirror indices, sort handling. |
| `src/few/summation/lmkn.py` | `LMKNInterpolatedModeSumBase` (shared set-up and grouping), `LMKNInterpolatedTDModeSum`, `LMKNInterpolatedFDModeSum`. |
| `src/few/cutils/interpolate.cu` / `.hh` | New FD device helpers, `fd_bin_ranges` + `get_fd_bin_ranges`, `make_waveform_fd` + `get_waveform_fd`. Legacy FD kernels removed. |
| `src/few/cutils/pyinterp.pyx` | `get_fd_bin_ranges_wrap`, `get_waveform_fd_wrap`. |
| `src/few/cutils/__init__.py` | Backend registration of the two wrappers. |
| `src/few/waveform/base.py` | `"fd"` maps to `LMKNInterpolatedFDModeSum`. |
| `src/few/summation/fdinterp.py` | Deleted. |
| `docs/source/user/sum.rst` | Documents the new class. |
| `src/few/tests/test_fd_summation.py` | All new tests. |

---

### Task 1: Extract `LMKNInterpolatedModeSumBase`

**Files:**
- Modify: `src/few/summation/lmkn.py:13-89` (class header, `__init__`, `supported_backends`, grouping methods)
- Create: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Produces: `LMKNInterpolatedModeSumBase(SummationBase)` with attributes `self.phase_interp_array` (xp, flat), `self.t_knots` (xp float64), `self.spline` (`StackedCubicSplineInterpolant`, ninterps = 2·num_modes), and methods `mode_grouping_options`, `perform_custom_mode_grouping`, `supported_backends`. `LMKNInterpolatedTDModeSum(LMKNInterpolatedModeSumBase, InterpolatedTDSummationBase)`.

- [ ] **Step 1: Capture a TD baseline before touching code**

Create `$SCRATCH/td_baseline.py`, where `$SCRATCH` is the session scratchpad directory (any directory outside the repo also works):

```python
import numpy as np
from few.waveform.models import GSFEccentricWaveform

gen = GSFEccentricWaveform(force_backend="cpu")(
    dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2),
    output_domain="td", output_frame="source", trajectory_kwargs=dict(duration=2e5),
)
np.save("td_pol.npy", np.asarray(gen.get_polarisations(dt=4.0, output_frame="source")))
np.save("td_multipole.npy", np.asarray(gen.get_modes(dt=4.0, group_modes_by="multipole")))
```

Run: `cd $SCRATCH && $PY td_baseline.py`. Expected: two `.npy` files written.

- [ ] **Step 2: Write the failing test**

Create `src/few/tests/test_fd_summation.py`:

```python
"""Tests for the frequency-domain SPA mode sum (`few.summation.lmkn.LMKNInterpolatedFDModeSum`)
and the pieces it shares with the time-domain mode sum."""

import numpy as np
import pytest


def test_td_mode_sum_uses_the_shared_lmkn_base():
    from few.summation.base import InterpolatedTDSummationBase
    from few.summation.lmkn import LMKNInterpolatedModeSumBase, LMKNInterpolatedTDModeSum

    assert issubclass(LMKNInterpolatedTDModeSum, LMKNInterpolatedModeSumBase)
    assert issubclass(LMKNInterpolatedTDModeSum, InterpolatedTDSummationBase)
    assert "perform_custom_mode_grouping" in LMKNInterpolatedModeSumBase.__dict__
    assert "perform_custom_mode_grouping" not in LMKNInterpolatedTDModeSum.__dict__
```

- [ ] **Step 3: Run test to verify it fails**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: FAIL with `ImportError: cannot import name 'LMKNInterpolatedModeSumBase'`.

- [ ] **Step 4: Implement the extraction**

In `src/few/summation/lmkn.py`, replace the class header and the block from `class LMKNInterpolatedTDModeSum` down to the end of `perform_custom_mode_grouping` with:

```python
class LMKNInterpolatedModeSumBase(SummationBase):
    """Shared set-up for summing interpolated mode amplitudes specified according to the
    `(l, m, k, n)` convention, in either the time or the frequency domain.

    On initialisation, this class builds cubic spline interpolants of the mode amplitudes and
    collects the 8-coefficient phase splines of the trajectory. Subclasses supply the output
    domain and the `sum` method.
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

        amp_modes = self.mode_result.get_amplitudes(apply_mass_distance_amplitude_scaling = self.apply_mass_distance_amplitude_scaling)
        y_all = self.xp.concatenate((amp_modes.T.real, amp_modes.T.imag), axis=0)

        self.t_knots = self.xp.asarray(self.trajectory_result.t, dtype=np.float64)
        self.spline = self.build_with_same_backend(
            StackedCubicSplineInterpolant, args=[self.t_knots, y_all]
        )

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


class LMKNInterpolatedTDModeSum(LMKNInterpolatedModeSumBase, InterpolatedTDSummationBase):
    """Create waveform by interpolating mode amplitudes and phases and summing them together.
    Assumes input mode amplitudes are Fourier modes specified according to the `(l, m, k, n)` convention.

    On initialisation, this class creates cubic spline interpolants for the mode amplitudes.
    Then, when called, these interpolants are evaluated at the requested time nodes and summed
    together with the appropriate ylm values to create the final waveform.

    """

    @property
    def get_waveform(self) -> Callable:
        """GPU or CPU waveform generation."""
        return self.backend.get_waveform_wrap
```

The `perform_custom_mode_grouping` above is the existing TD method moved verbatim; delete it from the TD class. Keep `LMKNInterpolatedTDModeSum.sum` unchanged. MRO: `LMKNInterpolatedTDModeSum → LMKNInterpolatedModeSumBase → InterpolatedTDSummationBase → SummationBase`. `super().__init__` in the base reaches `SummationBase.__init__`, because `InterpolatedTDSummationBase` defines none.

- [ ] **Step 5: Run the new test and the TD baseline comparison**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider` → Expected: 1 passed.

Create `$SCRATCH/td_compare.py`:

```python
import numpy as np
from few.waveform.models import GSFEccentricWaveform

gen = GSFEccentricWaveform(force_backend="cpu")(
    dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2),
    output_domain="td", output_frame="source", trajectory_kwargs=dict(duration=2e5),
)
assert np.array_equal(np.load("td_pol.npy"), np.asarray(gen.get_polarisations(dt=4.0, output_frame="source")))
assert np.array_equal(np.load("td_multipole.npy"), np.asarray(gen.get_modes(dt=4.0, group_modes_by="multipole")))
print("TD output bit-identical")
```

Run: `cd $SCRATCH && $PY td_compare.py` → Expected: `TD output bit-identical`.

- [ ] **Step 6: Run the full suite**

Run: `$PY -m pytest src/few/tests/ -q -p no:cacheprovider`
Expected: all pass. The pass count is the previous count + 1.

- [ ] **Step 7: Commit**

```bash
git add src/few/summation/lmkn.py src/few/tests/test_fd_summation.py
git commit -m "refactor(summation): extract LMKNInterpolatedModeSumBase shared by TD and FD sums

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: `InterpolatedFDSummationBase` and the frequency grid

**Files:**
- Modify: `src/few/summation/base.py` (append after `InterpolatedTDSummationBase`; add `import dataclasses` at the top)
- Test: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Produces:
  - `FrequencyGrid` dataclass with fields `f` (xp float64, sorted ascending, C-contiguous), `mirror_inds` (xp int32, `-1` = no partner), `symmetric: bool`, `inverse_sort_order` (xp int or `None`).
  - `InterpolatedFDSummationBase(SummationBase)` with `output_domain == "fd"` and `_setup_frequency_grid(dt: float | None = None, f_out=None) -> FrequencyGrid`. The grid length for the default case is `self.num_pts + self.num_pts_pad`.

- [ ] **Step 1: Write the failing tests**

Append to `src/few/tests/test_fd_summation.py`:

```python
import logging

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
DT = 4.0


@pytest.fixture(scope="module")
def generator():
    """A short eccentric inspiral that plunges at ~1.2e5 s. Its (2,2,0,0) mode chirps across many
    frequency bins, and its (2,0,0,±1) modes pass through frequency turnovers."""
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform(force_backend="cpu")(
        dict(PARAMS), output_domain="td", output_frame="source",
        trajectory_kwargs=dict(duration=2e5),
    )


def _grid_only(generator):
    from few.summation.base import InterpolatedFDSummationBase

    class _GridOnly(InterpolatedFDSummationBase):
        @classmethod
        def supported_backends(cls):
            return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()

        def sum(self, *args, dt=None, f_out=None, **kwargs):
            self.grid = self._setup_frequency_grid(dt=dt, f_out=f_out)

    return _GridOnly(generator.trajectory_result, generator.mode_result, "source", force_backend="cpu")


@pytest.mark.parametrize("parity", [0, 1])
def test_default_grid_matches_fftshifted_fftfreq(generator, parity):
    module = _grid_only(generator)
    for dt in np.linspace(3.9, 4.1, 41):  # find a cadence giving the requested length parity
        module(dt=dt, pad_output=False)
        n = module.num_pts + module.num_pts_pad
        if n % 2 == parity:
            break
    else:
        pytest.fail("no cadence in range gives the requested length parity")
    grid = module.grid
    assert np.allclose(grid.f, np.fft.fftshift(np.fft.fftfreq(n, dt)), rtol=0, atol=1e-15)
    assert grid.symmetric
    assert grid.inverse_sort_order is None
    zero = n // 2
    for i in (1, zero - 3, zero, n - 1):
        assert grid.mirror_inds[i] == 2 * zero - i
    if n % 2 == 0:
        assert grid.mirror_inds[0] == -1  # the unpaired Nyquist bin


def test_unsorted_f_out_is_sorted_and_warns(generator, caplog):
    module = _grid_only(generator)
    f = np.array([3e-3, -1e-3, 2e-3, 0.0])
    with caplog.at_level(logging.WARNING, logger="few"):
        module(f_out=f)
    assert "unsorted" in caplog.text
    assert np.array_equal(module.grid.f, np.sort(f))
    assert np.array_equal(module.grid.f[module.grid.inverse_sort_order], f)


def test_non_symmetric_f_out_is_flagged(generator):
    module = _grid_only(generator)
    module(f_out=np.array([-2e-3, -1e-3, 0.0, 1.5e-3, 2e-3]))
    assert not module.grid.symmetric  # -1.5e-3 is inside the grid but absent
    assert module.grid.mirror_inds.tolist() == [4, -1, 2, -1, 0]


def test_one_sided_f_out_counts_as_symmetric(generator):
    module = _grid_only(generator)
    module(f_out=np.array([1e-3, 2e-3, 3e-3]))
    assert module.grid.symmetric  # every negation lies off-grid; nothing is missing
    assert module.grid.mirror_inds.tolist() == [-1, -1, -1]


def test_grid_requires_dt_or_f_out(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="dt or f_out"):
        module()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: new tests FAIL with `ImportError: cannot import name 'InterpolatedFDSummationBase'`.

- [ ] **Step 3: Implement**

Append to `src/few/summation/base.py`:

```python
@dataclasses.dataclass
class FrequencyGrid:
    """Sorted output frequencies for frequency-domain summation, with the index of each
    frequency's negation."""

    f: xp_ndarray
    """Output frequencies in Hz, sorted ascending."""

    mirror_inds: xp_ndarray
    """Index of `-f[i]` in `f`, or -1 when `-f[i]` is not a grid value."""

    symmetric: bool
    """True when every `-f[i]` inside `[f[0], f[-1]]` is a grid value, so each plus-m term can be
    written to the mirror bin of the conjugate term that shares its stationary point."""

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
            order = self.xp.argsort(f)
            if not bool(self.xp.all(order == self.xp.arange(f.size))):
                get_logger().warning(
                    "f_out is unsorted. The output waveform will require additional sorting operations after summation, which may increase memory costs and runtime."
                )
                inverse_sort_order = self.xp.argsort(order)
                f = f[order]
        f = self.xp.ascontiguousarray(f)

        candidates = self.xp.clip(self.xp.searchsorted(f, -f), 0, f.size - 1)
        tolerance = 1e-12 * float(self.xp.max(self.xp.abs(f))) if f.size else 0.0
        matched = self.xp.abs(f[candidates] + f) <= tolerance
        mirror_inds = self.xp.where(matched, candidates, -1).astype(np.int32)
        off_grid = (-f < f[0]) | (-f > f[-1])
        symmetric = bool(self.xp.all(matched | off_grid))

        return FrequencyGrid(
            f=f,
            mirror_inds=self.xp.ascontiguousarray(mirror_inds),
            symmetric=symmetric,
            inverse_sort_order=inverse_sort_order,
        )
```

Add `import dataclasses` at the top of `base.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/few/summation/base.py src/few/tests/test_fd_summation.py
git commit -m "feat(summation): add InterpolatedFDSummationBase with frequency grid and mirror indices

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: FD device helpers and the `fd_bin_ranges` kernel

**Files:**
- Modify: `src/few/cutils/interpolate.cu` (append at end of file, after `get_waveform_generic_fd`; `SPAFunc` is defined earlier in the file)
- Modify: `src/few/cutils/interpolate.hh`, `src/few/cutils/pyinterp.pyx`, `src/few/cutils/__init__.py`
- Modify: `src/few/summation/lmkn.py` (add `LMKNInterpolatedFDModeSum` skeleton)
- Test: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Consumes: `LMKNInterpolatedModeSumBase` (Task 1), `InterpolatedFDSummationBase`, `FrequencyGrid` (Task 2).
- Produces:
  - C: `FDModeState fd_mode_state(...)`, `fd_segment_hermite(...)`, `fd_cubic(...)`, `fd_cubic_critical_points(...)`, `get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds, int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev)`.
  - Python: `backend.get_fd_bin_ranges_wrap` (same positional args), `LMKNInterpolatedFDModeSum.bin_ranges(f: xp_ndarray, sign: float) -> tuple[xp_ndarray, xp_ndarray]` returning int32 `(num_modes, n_knots - 1)` start/end arrays (empty range ⇔ `end < start`), `LMKNInterpolatedFDModeSum._mode_inds` (flat int32 `[l..., m..., k..., n...]`), `LMKNInterpolatedFDModeSum._device` (int).

- [ ] **Step 1: Write the failing tests**

Append to `src/few/tests/test_fd_summation.py`:

```python
from few.odeint.dopr853 import evaluate_dense_output_given_coefficients as _dense

PHASES = ["Phi_phi", "Phi_theta", "Phi_r"]


def _fd_module(generator, output_frame="source"):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    return LMKNInterpolatedFDModeSum(
        generator.trajectory_result, generator.mode_result, output_frame, force_backend="cpu"
    )


def _mode_frequency(trajectory, mode, t, order=1):
    """d^order(m Phi_phi + k Phi_theta + n Phi_r)/dt^order / 2 pi, from the phase spline."""
    coeffs = trajectory.get_spline_coefficients_for_labels(PHASES)
    return _dense(np.atleast_1d(t), trajectory.t, coeffs, order=order) @ np.asarray(mode[1:], float) / (2 * np.pi)


def test_bin_ranges_cover_the_bins_each_segment_sweeps(generator):
    module = _fd_module(generator)
    trajectory = generator.trajectory_result
    t = trajectory.t
    f = np.fft.fftshift(np.fft.fftfreq(30001, DT))
    modes = np.asarray(module.mode_result.modes_arr)
    for sign in (1.0, -1.0):
        start, end = module.bin_ranges(f, sign)
        assert start.shape == end.shape == (len(modes), len(t) - 1)
        for seg in range(len(t) - 1):
            ts = np.linspace(t[seg], t[seg + 1], 2001)
            F = np.stack([_mode_frequency(trajectory, mode, ts) for mode in modes])
            lo, hi = F.min(axis=1), F.max(axis=1)
            if sign < 0:
                lo, hi = -hi, -lo
            ref_start = np.searchsorted(f, lo, side="left")
            ref_end = np.searchsorted(f, hi, side="right") - 1
            # the kernel uses a cubic Hermite frequency model; allow one bin at each edge
            assert np.abs(start[:, seg] - ref_start).max() <= 1
            assert np.abs(end[:, seg] - ref_end).max() <= 1


def _call_bin_ranges(phase, t_knots, mode_rows, f, sign=1.0):
    from few.utils.globals import get_backend

    backend = get_backend("cpu")
    mode_inds = np.ascontiguousarray(np.asarray(mode_rows, dtype=np.int32).T.flatten())
    num_modes, n_seg = len(mode_rows), len(t_knots) - 1
    start = np.zeros((num_modes, n_seg), dtype=np.int32)
    end = np.zeros((num_modes, n_seg), dtype=np.int32)
    backend.get_fd_bin_ranges_wrap(
        start, end, np.ascontiguousarray(t_knots, dtype=np.float64), np.ascontiguousarray(phase),
        mode_inds, len(t_knots), num_modes, np.ascontiguousarray(f), len(f), float(sign), -1,
    )
    return start, end


def _polynomial_phase_array(t_knots, omega, alpha=0.0, beta=0.0):
    """Phase-spline array (TD layout) for Phi_phi(t) = omega t + alpha t^2 / 2 + beta t^3 / 6,
    Phi_theta = Phi_r = 0. On each knot interval the phase is a cubic in s = (t - t_i) / h,
    a0 + a1 s + a2 s^2 + a3 s^3, whose nested 8-coefficient form is c0 = a0, c1 = a1 + a2 + a3,
    c2 = -a2 - a3, c3 = -a3 (c4..c7 = 0)."""
    n_knots = len(t_knots)
    h = np.diff(t_knots, append=2 * t_knots[-1] - t_knots[-2])
    t = t_knots
    a0 = omega * t + alpha * t**2 / 2 + beta * t**3 / 6
    a1 = (omega + alpha * t + beta * t**2 / 2) * h
    a2 = (alpha + beta * t) * h**2 / 2
    a3 = beta * h**3 / 6
    coeffs = np.zeros((n_knots, 3, 8))
    coeffs[:, 0, 0] = a0
    coeffs[:, 0, 1] = a1 + a2 + a3
    coeffs[:, 0, 2] = -a2 - a3
    coeffs[:, 0, 3] = -a3
    return np.transpose(coeffs, [2, 0, 1]).flatten()


def test_bin_ranges_for_linear_frequency_segment():
    """Constant mode frequency makes the Hermite cubic degenerate (c1 = c2 = c3 = 0). The range
    must still be the single bin at that frequency, with no NaN. Knot widths and frequencies are
    powers of two so the kernel reproduces the frequency exactly."""
    t_knots = np.array([0.0, 128.0, 384.0])
    F = 8 / 1024  # Phi_phi frequency; mode (2, 1, 0, 0) sits at F
    f = np.arange(-32, 33) / 1024  # F is f[40]
    start, end = _call_bin_ranges(_polynomial_phase_array(t_knots, 2 * np.pi * F), t_knots, [[2, 1, 0, 0]], f)
    assert start.tolist() == [[40, 40]] and end.tolist() == [[40, 40]]


def test_bin_ranges_are_empty_for_a_zero_frequency_mode():
    t_knots = np.array([0.0, 128.0, 384.0])
    f = np.arange(-32, 33) / 1024
    start, end = _call_bin_ranges(_polynomial_phase_array(t_knots, 1.0), t_knots, [[2, 0, 0, 0]], f)
    assert np.all(end < start)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider -k bin_ranges`
Expected: FAIL. `ImportError: cannot import name 'LMKNInterpolatedFDModeSum'` and `AttributeError: ... get_fd_bin_ranges_wrap`.

- [ ] **Step 3: Add the device helpers and the bin-range kernel**

Append to the end of `src/few/cutils/interpolate.cu`:

```c++
/////////////////////////////////
/////////
/////////  FREQUENCY-DOMAIN (STATIONARY-PHASE) SUMMATION
/////////
/////////////////////////////////

#define FD_NUM_THREADS 256
// Newton polishing on the exact phase-spline frequency is skipped when |Fdot| is below this
// fraction of |Fddot| * (segment width), i.e. close to a frequency turnover.
#define FD_TURNOVER_EPS 1e-8

// Phase and mode-frequency derivatives of one (m, k, n) mode at x = t - t_knot.
// F = d(phase)/dt / 2 pi, Fdot = dF/dt, Fddot = d^2F/dt^2.
typedef struct
{
  double phase;
  double F;
  double Fdot;
  double Fddot;
} FDModeState;

// Evaluates the 8-coefficient phase splines (layout shared with make_waveform:
// phase_interp_array[c * 3 * n_knots + 3 * knot + phase]) and their first three
// derivatives, and combines them into the (m, k, n) mode.
CUDA_CALLABLE_MEMBER
FDModeState fd_mode_state(const double *phase_interp_array, int n_knots, int knot, double h, double x, int m, int k, int n)
{
  const int stride = 3 * n_knots;
  const int mkn[3] = {m, k, n};
  const double s = x / h;
  const double s1 = 1.0 - s;
  const double s2 = s * s, s3 = s2 * s, s4 = s3 * s, s5 = s4 * s, s6 = s5 * s;

  FDModeState out = {0.0, 0.0, 0.0, 0.0};
  for (int p = 0; p < 3; p++)
  {
    if (mkn[p] == 0)
      continue;
    const double *c = phase_interp_array + 3 * knot + p;
    const double c0 = c[0], c1 = c[stride], c2 = c[2 * stride], c3 = c[3 * stride];
    const double c4 = c[4 * stride], c5 = c[5 * stride], c6 = c[6 * stride], c7 = c[7 * stride];

    const double val = c0 + s * (c1 + s1 * (c2 + s * (c3 + s1 * (c4 + s * (c5 + s1 * (c6 + s * c7))))));
    const double d1 = c1 + c2 * (1. - 2. * s) + c3 * (2. * s - 3. * s2) + c4 * (2. * s - 6. * s2 + 4. * s3) + c5 * (3. * s2 - 8. * s3 + 5. * s4) + c6 * (3. * s2 - 12. * s3 + 15. * s4 - 6. * s5) + c7 * (4. * s3 - 15. * s4 + 18. * s5 - 7. * s6);
    const double d2 = -2. * c2 + c3 * (2. - 6. * s) + c4 * (2. - 12. * s + 12. * s2) + c5 * (6. * s - 24. * s2 + 20. * s3) + c6 * (6. * s - 36. * s2 + 60. * s3 - 30. * s4) + c7 * (12. * s2 - 60. * s3 + 90. * s4 - 42. * s5);
    const double d3 = -6. * c3 + c4 * (-12. + 24. * s) + c5 * (6. - 48. * s + 60. * s2) + c6 * (6. - 72. * s + 180. * s2 - 120. * s3) + c7 * (24. * s - 180. * s2 + 360. * s3 - 210. * s4);

    out.phase += mkn[p] * val;
    out.F += mkn[p] * d1;
    out.Fdot += mkn[p] * d2;
    out.Fddot += mkn[p] * d3;
  }
  out.F /= (2. * M_PI * h);
  out.Fdot /= (2. * M_PI * h * h);
  out.Fddot /= (2. * M_PI * h * h * h);
  return out;
}

CUDA_CALLABLE_MEMBER
inline double fd_cubic(const double *c, double x)
{
  return c[0] + x * (c[1] + x * (c[2] + x * c[3]));
}

// Cubic Hermite model of the mode frequency on knot interval seg, in x = t - t_knots[seg],
// matching the exact frequency and its derivative at both ends. c[0..3] are the monomial
// coefficients; *h_out is the interval width.
CUDA_CALLABLE_MEMBER
void fd_segment_hermite(const double *phase_interp_array, const double *t_knots, int n_knots, int seg, int m, int k, int n, double *c, double *h_out)
{
  const double h = t_knots[seg + 1] - t_knots[seg];
  const FDModeState a = fd_mode_state(phase_interp_array, n_knots, seg, h, 0.0, m, k, n);
  const FDModeState b = fd_mode_state(phase_interp_array, n_knots, seg, h, h, m, k, n);
  const double slope = (b.F - a.F) / h;
  c[0] = a.F;
  c[1] = a.Fdot;
  c[2] = (3. * slope - 2. * a.Fdot - b.Fdot) / h;
  c[3] = (a.Fdot + b.Fdot - 2. * slope) / (h * h);
  *h_out = h;
}

// Critical points of the cubic strictly inside (0, h), sorted ascending; returns how many (0-2).
// Uses the cancellation-free form of the quadratic formula, so a vanishing leading
// coefficient is harmless.
CUDA_CALLABLE_MEMBER
int fd_cubic_critical_points(const double *c, double h, double *xc)
{
  const double a = 3. * c[3], b = 2. * c[2], cc = c[1];
  double r[2];
  int nr = 0;
  if (a == 0.0)
  {
    if (b != 0.0)
      r[nr++] = -cc / b;
  }
  else
  {
    const double disc = b * b - 4. * a * cc;
    if (disc >= 0.0)
    {
      const double q = -0.5 * (b + copysign(sqrt(disc), b));
      if (q != 0.0)
      {
        r[nr++] = q / a;
        r[nr++] = cc / q;
      }
      else
      {
        r[nr++] = 0.0;
      }
    }
  }
  int count = 0;
  for (int i = 0; i < nr; i++)
  {
    if (r[i] > 0.0 && r[i] < h)
      xc[count++] = r[i];
  }
  if (count == 2 && xc[0] > xc[1])
  {
    const double tmp = xc[0];
    xc[0] = xc[1];
    xc[1] = tmp;
  }
  return count;
}

CUDA_CALLABLE_MEMBER
inline int fd_lower_bound(const double *f, int n_f, double v)
{
  int lo = 0, hi = n_f;
  while (lo < hi)
  {
    const int mid = lo + (hi - lo) / 2;
    if (f[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

CUDA_CALLABLE_MEMBER
inline int fd_upper_bound(const double *f, int n_f, double v)
{
  int lo = 0, hi = n_f;
  while (lo < hi)
  {
    const int mid = lo + (hi - lo) / 2;
    if (f[mid] <= v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// For every (mode, knot interval), the inclusive index range [bin_start, bin_end] of sorted grid
// frequencies f with sign * f inside the range of the mode's Hermite frequency model on that
// interval. Output arrays have shape (num_modes, n_knots - 1); an empty range has end < start.
CUDA_KERNEL
void fd_bin_ranges(int *bin_start, int *bin_end, const double *t_knots, const double *phase_interp_array, const int *mode_inds,
                   int n_knots, int num_modes, const double *f_grid, int n_f, double sign)
{
  const int n_seg = n_knots - 1;
  const int total = num_modes * n_seg;
#ifdef __CUDACC__
  const int start = blockIdx.x * blockDim.x + threadIdx.x;
  const int diff = blockDim.x * gridDim.x;
#else
  const int start = 0;
  const int diff = 1;
#endif
  for (int idx = start; idx < total; idx += diff)
  {
    const int mode = idx / n_seg;
    const int seg = idx % n_seg;
    const int m = mode_inds[num_modes + mode];
    const int k = mode_inds[2 * num_modes + mode];
    const int n = mode_inds[3 * num_modes + mode];
    if (m == 0 && k == 0 && n == 0)
    {
      bin_start[idx] = 0;
      bin_end[idx] = -1;
      continue;
    }

    double c[4], h;
    fd_segment_hermite(phase_interp_array, t_knots, n_knots, seg, m, k, n, c, &h);
    double Fmin = fmin(c[0], fd_cubic(c, h));
    double Fmax = fmax(c[0], fd_cubic(c, h));
    double xc[2];
    const int nc = fd_cubic_critical_points(c, h, xc);
    for (int i = 0; i < nc; i++)
    {
      const double v = fd_cubic(c, xc[i]);
      Fmin = fmin(Fmin, v);
      Fmax = fmax(Fmax, v);
    }
    const double lo = (sign > 0.0) ? Fmin : -Fmax;
    const double hi = (sign > 0.0) ? Fmax : -Fmin;
    bin_start[idx] = fd_lower_bound(f_grid, n_f, lo);
    bin_end[idx] = fd_upper_bound(f_grid, n_f, hi) - 1;
  }
}

void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                       int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  const int total = num_modes * (n_knots - 1);
  int num_blocks = (total + FD_NUM_THREADS - 1) / FD_NUM_THREADS;
  if (num_blocks < 1)
    num_blocks = 1;
  fd_bin_ranges<<<num_blocks, FD_NUM_THREADS>>>(bin_start, bin_end, t_knots, phase_interp_array, mode_inds,
                                                n_knots, num_modes, f_grid, n_f, sign);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  fd_bin_ranges(bin_start, bin_end, t_knots, phase_interp_array, mode_inds, n_knots, num_modes, f_grid, n_f, sign);
#endif
}
```

- [ ] **Step 4: Declare, wrap and register**

`src/few/cutils/interpolate.hh`, before `#endif // __INTERP_H__`:

```c++
void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                       int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev);
```

`src/few/cutils/pyinterp.pyx`: add inside the `cdef extern from "interpolate.hh":` block:

```cython
    void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                           int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev);
```

and append:

```cython
def get_fd_bin_ranges_wrap(*args, **kwargs):

    targs, kwargs = wrapper(*args, **kwargs)

    (
        bin_start,
        bin_end,
        t_knots,
        phase_interp_array,
        mode_inds,
        n_knots,
        num_modes,
        f_grid,
        n_f,
        sign,
        device
    ) = targs

    cdef size_t bin_start_in = bin_start
    cdef size_t bin_end_in = bin_end
    cdef size_t t_knots_in = t_knots
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t mode_inds_in = mode_inds
    cdef size_t f_grid_in = f_grid

    get_fd_bin_ranges(
        <int *>bin_start_in,
        <int *>bin_end_in,
        <double *>t_knots_in,
        <double *>phase_interp_array_in,
        <int *>mode_inds_in,
        n_knots,
        num_modes,
        <double *>f_grid_in,
        n_f,
        sign,
        device
    )
```

`src/few/cutils/__init__.py` has five places to edit. In each one, add a line directly after the matching `get_waveform_generic_fd_wrap` line:
- `BackendMethods` field: `get_fd_bin_ranges_wrap: typing.Callable[(...), None]`
- `Backend` class annotation: `get_fd_bin_ranges_wrap: typing.Callable[(...), None]`
- `Backend.__init__`: `self.get_fd_bin_ranges_wrap = methods.get_fd_bin_ranges_wrap`
- CPU backend methods: `get_fd_bin_ranges_wrap=few_backend_cpu.pyinterp.get_fd_bin_ranges_wrap,`
- CUDA backend methods: `get_fd_bin_ranges_wrap=pyinterp.get_fd_bin_ranges_wrap,`

Run `grep -n get_waveform_generic_fd_wrap src/few/cutils/__init__.py` to find all five.

- [ ] **Step 5: Add the `LMKNInterpolatedFDModeSum` skeleton**

In `src/few/summation/lmkn.py`, add `InterpolatedFDSummationBase` to the `from .base import ...` line, add `from ..utils.citations import REFERENCE`, and append after `LMKNInterpolatedTDModeSum`:

```python
class LMKNInterpolatedFDModeSum(LMKNInterpolatedModeSumBase, InterpolatedFDSummationBase):
    """Create a frequency-domain waveform from interpolated mode amplitudes and phases using the
    stationary-phase approximation. Assumes input mode amplitudes are Fourier modes specified
    according to the `(l, m, k, n)` convention.

    The output is the Fourier transform `h(f) = ∫ h(t) exp(-2πift) dt` of the complex strain
    `h = h_plus - i h_cross` produced by `LMKNInterpolatedTDModeSum`, with the same shapes,
    mode grouping and weighting options. Mode frequencies are derived from the trajectory's
    phase splines. The output frequencies of the last call are stored in `frequencies`.
    """

    frequencies: "xp_ndarray | None" = None
    """Sorted output frequencies (Hz) of the most recent call."""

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

    @property
    def _mode_inds(self) -> "xp_ndarray":
        """Mode indices flattened as `[l..., m..., k..., n...]`, as the kernels expect."""
        return self.xp.ascontiguousarray(
            self.xp.asarray(self.mode_result.modes_arr.T).flatten().astype(np.int32)
        )

    def bin_ranges(self, f: "xp_ndarray", sign: float) -> "tuple[xp_ndarray, xp_ndarray]":
        """Inclusive ranges of indices into the sorted frequencies `f` whose values `sign * f` each
        mode sweeps through within each knot interval. Returns `(start, end)` int32 arrays of shape
        `(num_modes, n_knots - 1)`; an empty range has `end < start`."""
        num_modes = self.mode_result.modes_arr.shape[0]
        n_knots = len(self.t_knots)
        start = self.xp.zeros((num_modes, n_knots - 1), dtype=np.int32)
        end = self.xp.zeros((num_modes, n_knots - 1), dtype=np.int32)
        f = self.xp.ascontiguousarray(self.xp.asarray(f, dtype=np.float64))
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
            self._device,
        )
        return start, end

    def sum(self, /, dt: float | None = None, f_out: "xp_ndarray | None" = None, **kwargs):
        raise NotImplementedError("Implemented in the next task.")
```

`frequencies` is declared at class level so it exists before the first call. It is overwritten per instance in `sum` (Task 4).

- [ ] **Step 6: Rebuild and run tests**

Run: `$PY -m pip install -e . --no-build-isolation` → Expected: build succeeds.
Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: all pass. If `test_bin_ranges_cover_the_bins_each_segment_sweeps` fails by more than one bin, print the offending (mode, segment, ref, kernel) values. The likely causes are a transposed phase layout or a `mode_inds` block mix-up. Do not widen the tolerance.

- [ ] **Step 7: Run the full suite and commit**

Run: `$PY -m pytest src/few/tests/ -q -p no:cacheprovider` → Expected: all pass.

```bash
git add src/few/cutils/interpolate.cu src/few/cutils/interpolate.hh src/few/cutils/pyinterp.pyx src/few/cutils/__init__.py src/few/summation/lmkn.py src/few/tests/test_fd_summation.py
git commit -m "feat(cutils): add FD phase-spline helpers and per-segment bin-range kernel

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: `make_waveform_fd` kernel and `LMKNInterpolatedFDModeSum.sum`

**Files:**
- Modify: `src/few/cutils/interpolate.cu` (append), `interpolate.hh`, `pyinterp.pyx`, `__init__.py`
- Modify: `src/few/summation/lmkn.py` (replace the `sum` stub, add `get_waveform_fd`, `_degenerate_modes`)
- Test: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Consumes: everything from Task 3. `SPAFunc(double) -> cmplx`, `few_sincos`, and `atomicAddComplex` (existing, in `interpolate.cu`).
- Produces (solver): `FDCubicSolver fd_cubic_prepare(const double *hc, double h)` (once per mode and segment) and `int fd_cubic_roots(const FDCubicSolver *sv, double F, bool last_seg, double *roots)` (per bin; closed form, real arithmetic).
- Produces:
  - C: `get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array, cmplx *weights, int *mode_inds, int *bin_start, int *bin_end, int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds, double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev)`.
  - Python: `backend.get_waveform_fd_wrap` (same positional args); working `LMKNInterpolatedFDModeSum.__call__` accepting `polish_steps: int = 0`; `self.frequencies` set per call; staticmethod `LMKNInterpolatedFDModeSum._degenerate_modes(modes_arr) -> xp bool mask`.

- [ ] **Step 1: Write the failing tests**

Append to `src/few/tests/test_fd_summation.py`:

```python
from scipy.signal.windows import tukey
from scipy.special import kv

TAPER = 0.2  # Tukey window: 10% taper at each end
FLAT = (0.15, 0.85)  # stationary times, as a fraction of T, well inside the flat part


def _mismatch(a, b):
    return 1.0 - np.real(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


def _mode_index(module, mode):
    return int(np.where((np.asarray(module.mode_result.modes_arr) == mode).all(axis=1))[0][0])


def _selection(module, indices):
    groups = -np.ones(module.mode_result.modes_arr.shape[0], dtype=np.int32)
    groups[list(indices)] = 0
    return groups


def _band(trajectory, mode, fraction, sign):
    T = trajectory.t[-1]
    F = _mode_frequency(trajectory, mode, np.linspace(fraction[0] * T, fraction[1] * T, 2001))
    lo, hi = F.min(), F.max()
    return (lo, hi) if sign > 0 else (-hi, -lo)


def _windowed_fft(td):
    return DT * np.fft.fftshift(np.fft.fft(tukey(td.shape[-1], TAPER) * td, axis=-1), axes=-1)


def test_single_mode_matches_fft_of_td(generator):
    fd = _fd_module(generator)
    mode = (2, 2, 0, 0)
    groups = _selection(fd, [_mode_index(fd, mode)])
    td = np.asarray(generator.get_modes(dt=DT, group_modes_by=groups))
    out = fd(dt=DT, group_modes_by=groups, apply_harmonics=False)
    assert out.shape == td.shape
    fft = _windowed_fft(td)
    f = fd.frequencies
    for row, sign in ((0, -1.0), (1, 1.0)):  # plus-m term sits at -F, conjugate term at +F
        lo, hi = _band(generator.trajectory_result, mode, FLAT, sign)
        band = (f >= lo) & (f <= hi)
        assert band.sum() > 50
        mismatch = _mismatch(out[row, band], fft[row, band])
        print(f"row {row}: mismatch {mismatch:.3e} over {band.sum()} bins")
        assert mismatch < 1e-3


def test_low_frequency_mode_sum_matches_fft_of_td(generator):
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    modes = np.asarray(fd.mode_result.modes_arr)
    t = np.linspace(trajectory.t[0], trajectory.t[-1], 4001)
    nyquist = 0.5 / DT
    chosen = [j for j, mode in enumerate(modes) if np.abs(_mode_frequency(trajectory, mode, t)).max() < 0.4 * nyquist]
    assert len(chosen) >= 5
    groups = _selection(fd, chosen)
    td_rows = np.asarray(generator.get_modes(dt=DT, group_modes_by=groups, apply_harmonics=True))
    out = fd(dt=DT, group_modes_by=groups, apply_harmonics=True)
    fft = _windowed_fft(td_rows.sum(axis=0))
    total = out.sum(axis=0)
    f = fd.frequencies
    flat = np.zeros(f.size, bool)
    edge = np.zeros(f.size, bool)
    for j in chosen:
        for sign in (1.0, -1.0):
            lo, hi = _band(trajectory, modes[j], FLAT, sign)
            flat |= (f >= lo) & (f <= hi)
            for piece in ((0.0, FLAT[0]), (FLAT[1], 1.0)):
                lo, hi = _band(trajectory, modes[j], piece, sign)
                edge |= (f >= lo) & (f <= hi)
    mask = flat & ~edge
    assert mask.sum() > 100
    mismatch = _mismatch(total[mask], fft[mask])
    print(f"sum of {len(chosen)} modes: mismatch {mismatch:.3e} over {mask.sum()} bins")
    assert mismatch < 1e-3


def test_plus_and_conjugate_rows_are_mirror_images(generator):
    fd = _fd_module(generator)
    j = _mode_index(fd, (2, 2, 0, 0))
    out = fd(dt=DT, group_modes_by=_selection(fd, [j]), apply_harmonics=False)
    f = fd.frequencies
    assert np.all(out[0, f > 0] == 0) and np.all(out[1, f < 0] == 0)
    weights = np.asarray(fd.summation_weights)
    num_modes = fd.mode_result.modes_arr.shape[0]
    l, m, k, n = fd.mode_result.modes_arr[j]
    w_plus, w_conj = weights[j], (-1) ** (l + k) * weights[num_modes + j]
    zero = f.size // 2
    i = np.arange(1, f.size)
    mirror = 2 * zero - i
    ok = (mirror >= 0) & (mirror < f.size)
    expected = w_conj * np.conj(out[0, mirror[ok]] / w_plus)
    assert np.allclose(out[1, i[ok]], expected, rtol=1e-12, atol=1e-12 * np.abs(out[1]).max())


def test_even_grid_nyquist_bin_has_no_plus_term(generator):
    fd = _fd_module(generator)
    n = 2 * 4001
    f = np.fft.fftshift(np.fft.fftfreq(n, DT))
    out = fd(f_out=f, group_modes_by="mode", apply_harmonics=False)
    num_modes = fd.mode_result.modes_arr.shape[0]
    assert np.all(out[:num_modes, 0] == 0)  # -Nyquist: plus-m partner +Nyquist is off-grid
    assert np.all(np.isfinite(out))


def test_backwards_trajectory_raises(generator, monkeypatch):
    fd = _fd_module(generator)
    monkeypatch.setattr(fd, "t_knots", fd.t_knots[::-1].copy())
    with pytest.raises(NotImplementedError, match="decreasing"):
        fd(dt=DT)


def test_degenerate_modes_are_flagged(caplog):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    modes = np.array([[2, 2, 0, 0], [2, 0, 0, 0], [3, 0, 0, 1]])
    assert LMKNInterpolatedFDModeSum._degenerate_modes(modes).tolist() == [False, True, False]


def test_zero_frequency_mode_contributes_nothing():
    from few.utils.globals import get_backend

    t_knots = np.array([0.0, 128.0, 384.0])
    phase = _polynomial_phase_array(t_knots, 1.0)
    rows = [[2, 0, 0, 0]]
    f = np.linspace(-0.02, 0.02, 41)
    start, end = _call_bin_ranges(phase, t_knots, rows, f)
    # force a non-empty range to prove the main kernel itself skips the mode
    start[:] = 0
    end[:] = f.size - 1
    out = np.zeros(f.size, dtype=np.complex128)
    amp = np.zeros(4 * len(t_knots) * 2)
    amp[0 : len(t_knots) * 2 : 2] = 1.0  # unit real amplitude at every knot
    get_backend("cpu").get_waveform_fd_wrap(
        out, t_knots, amp, phase, np.ones(2, dtype=np.complex128),
        np.ascontiguousarray(np.asarray(rows, np.int32).T.flatten()), start, end,
        len(t_knots), 1, f.size, f, np.full(f.size, -1, np.int32), 1.0, True, False,
        False, 1, np.zeros(1, np.int32), 0, -1,
    )
    assert np.all(out == 0)

@pytest.mark.parametrize(
    "beta, rtol",
    [
        (0.0, 1e-9),  # linear frequency: linear solver branch, Fddot = 0 SPA branch
        (2 * np.pi * 2e-10, 1e-5),  # quadratic frequency: near-degenerate cubic falls back to quadratic;
        # SPAFunc uses an asymptotic series for |x| > 7, hence the looser tolerance
    ],
)
def test_synthetic_chirp_matches_analytic_spa(beta, rtol):
    """Unit-amplitude chirp Phi_phi = omega t + alpha t^2 / 2 + beta t^3 / 6 in mode (2, 1, 0, 0),
    whose stationary times are known in closed form."""
    from few.utils.globals import get_backend

    two_pi = 2 * np.pi
    t_knots = np.array([0.0, 1000.0, 2500.0, 4000.0])
    omega, alpha = two_pi * 0.01, two_pi * 1e-6
    phase = _polynomial_phase_array(t_knots, omega, alpha, beta)
    rows = [[2, 1, 0, 0]]
    f = 0.0095 + 1e-4 * np.arange(61)
    start, end = _call_bin_ranges(phase, t_knots, rows, f)
    n_knots = len(t_knots)
    amp = np.zeros(4 * n_knots * 2)
    amp[0 : n_knots * 2 : 2] = 1.0  # unit real amplitude
    out = np.zeros(f.size, dtype=np.complex128)
    get_backend("cpu").get_waveform_fd_wrap(
        out, t_knots, amp, phase, np.ones(2, dtype=np.complex128),
        np.ascontiguousarray(np.asarray(rows, np.int32).T.flatten()), start, end,
        n_knots, 1, f.size, f, np.full(f.size, -1, np.int32), 1.0, True, False,
        False, 1, np.zeros(1, np.int32), 0, -1,
    )
    for i, F in enumerate(f):
        # stationary times: omega + alpha t + beta t^2 / 2 = 2 pi F
        if beta:
            candidates = np.roots([beta / 2, alpha, omega - two_pi * F])
        else:
            candidates = np.array([(two_pi * F - omega) / alpha])
        S = 0j
        for root in np.atleast_1d(candidates):
            t = root.real
            if root.imag != 0 or not (0 <= t <= t_knots[-1]):
                continue
            Fdot, Fddot = (alpha + beta * t) / two_pi, beta / two_pi
            if Fddot == 0:
                amp_term2 = np.exp(-1j * np.sign(Fdot) * np.pi / 4) / np.sqrt(abs(Fdot))
            else:
                x = two_pi * Fdot**3 / (3 * Fddot**2)
                spafunc = 1j * np.sqrt(x + 0j) * np.exp(-1j * x) * kv(1 / 3, -1j * x)
                amp_term2 = -Fdot / abs(Fddot) * 2 / np.sqrt(3) * spafunc / np.sqrt(x + 0j)
            phi = omega * t + alpha * t**2 / 2 + beta * t**3 / 6
            S += amp_term2 * np.exp(1j * (two_pi * F * t - phi))
        # (l + k) even and unit weights: the conjugate bin holds conj(S)
        assert np.isclose(out[i], np.conj(S), rtol=rtol, atol=1e-12), (i, F)


def test_negative_polish_steps_raise(generator):
    with pytest.raises(ValueError, match="polish_steps"):
        _fd_module(generator)(dt=DT, polish_steps=-1)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: the new tests FAIL (`NotImplementedError: Implemented in the next task.`, `AttributeError: ... get_waveform_fd_wrap`, `AttributeError: ... _degenerate_modes`, and `TypeError` for the unknown `polish_steps` keyword). Earlier tests still pass.

- [ ] **Step 3: Add the closed-form cubic solver and the main kernel**

Append to `src/few/cutils/interpolate.cu`:

```c++
// Closed-form real roots of the Hermite frequency cubic F_H(x) = F on one knot interval. Written
// in u = x / h. Everything independent of F is set up once per (mode, segment) by
// fd_cubic_prepare; per bin only the constant term changes (fd_cubic_roots).
//
// This is the legacy closed-form cubic solve in real arithmetic. A leading coefficient below
// sqrt(eps) of the largest coefficient switches to the stable quadratic (or linear) formula
// (this balances the error of dropping the cubic term against the cancellation error of the
// cubic formula), and the discriminant decides how many real roots exist, so complex roots
// never leak in as spurious stationary points.
#define FD_CUBIC_DEGENERATE_EPS 1.4901161193847656e-08 // sqrt(DBL_EPSILON)

typedef struct
{
  int order;         // 3 cubic, 2 quadratic, 1 linear, 0 constant (no roots)
  double h;          // interval width
  double a, b, c, d; // F_H = a u^3 + b u^2 + c u + d
  double shift;      // cubic: u = y + shift, y^3 + p y + q = 0
  double p;
  double q0;         // cubic: q = q0 - F / a
  double inv_a;
} FDCubicSolver;

CUDA_CALLABLE_MEMBER
FDCubicSolver fd_cubic_prepare(const double *hc, double h)
{
  FDCubicSolver sv;
  sv.h = h;
  sv.a = hc[3] * h * h * h;
  sv.b = hc[2] * h * h;
  sv.c = hc[1] * h;
  sv.d = hc[0];
  sv.shift = 0.0;
  sv.p = 0.0;
  sv.q0 = 0.0;
  sv.inv_a = 0.0;

  const double scale = fmax(fabs(sv.a), fmax(fabs(sv.b), fabs(sv.c)));
  if (scale == 0.0)
    sv.order = 0;
  else if (fabs(sv.a) > FD_CUBIC_DEGENERATE_EPS * scale)
  {
    sv.order = 3;
    sv.inv_a = 1.0 / sv.a;
    const double B = sv.b * sv.inv_a, C = sv.c * sv.inv_a, D = sv.d * sv.inv_a;
    sv.shift = -B / 3.0;
    sv.p = C - B * B / 3.0;
    sv.q0 = 2.0 * B * B * B / 27.0 - B * C / 3.0 + D;
  }
  else if (fabs(sv.b) > FD_CUBIC_DEGENERATE_EPS * scale)
    sv.order = 2;
  else
    sv.order = 1;
  return sv;
}

// Solutions x in [0, h] of F_H(x) = F; x = h belongs to the next interval unless last_seg.
// Exact duplicates count once. Returns how many (0-3).
CUDA_CALLABLE_MEMBER
int fd_cubic_roots(const FDCubicSolver *sv, double F, bool last_seg, double *roots)
{
  double u[3];
  int nu = 0;
  const double e = sv->d - F;
  if (sv->order == 3)
  {
    const double q = sv->q0 - F * sv->inv_a;
    const double half_q = 0.5 * q;
    const double third_p = sv->p / 3.0;
    const double disc = half_q * half_q + third_p * third_p * third_p;
    if (disc > 0.0)
    {
      // one real root (Cardano), arranged so the two cube-root terms never cancel
      const double t = cbrt(fabs(half_q) + sqrt(disc));
      u[nu++] = -copysign(1.0, q) * (t - third_p / t) + sv->shift;
    }
    else if (third_p == 0.0)
    {
      u[nu++] = sv->shift; // triple root, p = q = 0
    }
    else
    {
      // three real roots (trigonometric form)
      const double r = sqrt(-third_p);
      const double cos_theta = fmax(-1.0, fmin(1.0, -half_q / (r * r * r)));
      const double theta = acos(cos_theta) / 3.0;
      for (int j = 0; j < 3; j++)
        u[nu++] = 2.0 * r * cos(theta - 2.0 * M_PI * j / 3.0) + sv->shift;
    }
  }
  else if (sv->order == 2)
  {
    const double disc = sv->c * sv->c - 4.0 * sv->b * e;
    if (disc >= 0.0)
    {
      const double qq = -0.5 * (sv->c + copysign(sqrt(disc), sv->c));
      u[nu++] = qq / sv->b;
      if (qq != 0.0)
        u[nu++] = e / qq;
    }
  }
  else if (sv->order == 1)
  {
    u[nu++] = -e / sv->c;
  }

  int count = 0;
  for (int j = 0; j < nu; j++)
  {
    const double x = u[j] * sv->h;
    // !(x >= 0) also rejects NaN
    if (!(x >= 0.0) || x > sv->h || (x == sv->h && !last_seg))
      continue;
    bool duplicate = false;
    for (int i = 0; i < count; i++)
      duplicate = duplicate || (roots[i] == x);
    if (!duplicate)
      roots[count++] = x;
  }
  return count;
}

CUDA_CALLABLE_MEMBER
inline void fd_accumulate(cmplx *target, cmplx value)
{
#ifdef __CUDA_ARCH__
  atomicAddComplex(target, value);
#else
  *target += value;
#endif
}

CUDA_CALLABLE_MEMBER
inline bool fd_isfinite(double v)
{
  return (v == v) && (fabs(v) <= 1.7976931348623157e308);
}

// Stationary-phase frequency-domain mode sum.
//
// For each (mode, knot interval) and each output bin i in [bin_start, bin_end], the target mode
// frequency is F = sign * f_grid[i]. S(F) = ∫ A e^{-iΦ} e^{2πiFt} dt is evaluated at every
// stationary point of the interval, and scattered as:
//   - sign > 0: conjugate term (-1)^(l+k) W- conj(S) to bin i (m != 0, write_conjugate), and the
//     plus term W+ S to mirror_inds[i] when write_mirror (skipped when that index is -1);
//   - sign < 0: plus term W+ S to bin i.
// Stationary points come from the closed-form Hermite cubic solve, optionally refined by
// polish_steps Newton steps on the exact phase-spline frequency (0 matches legacy).
// Output layout and grouping follow make_waveform.
CUDA_KERNEL
void make_waveform_fd(cmplx *waveform, const double *t_knots, const double *interp_array, const double *phase_interp_array,
                      const cmplx *weights, const int *mode_inds, const int *bin_start, const int *bin_end,
                      int n_knots, int num_modes, int n_out_array, const double *f_grid, const int *mirror_inds,
                      double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, const int *group_inds,
                      int polish_steps)
{
  const int n_seg = n_knots - 1;
  const int num_base = n_knots * (2 * num_modes);

#ifdef __CUDACC__
  const int seg_first = blockIdx.x, seg_diff = gridDim.x;
  const int mode_first = blockIdx.y, mode_diff = gridDim.y;
#else
  const int seg_first = 0, seg_diff = 1;
  const int mode_first = 0, mode_diff = 1;
#endif

  for (int mode = mode_first; mode < num_modes; mode += mode_diff)
  {
    const int l = mode_inds[mode];
    const int m = mode_inds[num_modes + mode];
    const int k = mode_inds[2 * num_modes + mode];
    const int n = mode_inds[3 * num_modes + mode];
    if (m == 0 && k == 0 && n == 0)
      continue;

    int group_idx = 0;
    if (group_modes)
    {
      group_idx = group_inds[mode];
      if (group_idx < 0)
        continue;
    }
    const int plus_row = group_modes ? group_idx : 0;
    const int conj_row = group_modes ? group_idx + num_groups : 0;
    const cmplx w_plus = weights[mode];
    const cmplx w_conj = weights[num_modes + mode] * (((l + k) & 1) ? -1.0 : 1.0); // conjugate mode symmetry factor

    for (int seg = seg_first; seg < n_seg; seg += seg_diff)
    {
      const int first_bin = bin_start[mode * n_seg + seg];
      const int last_bin = bin_end[mode * n_seg + seg];
      if (last_bin < first_bin)
        continue;

      double hc[4], h;
      fd_segment_hermite(phase_interp_array, t_knots, n_knots, seg, m, k, n, hc, &h);
      const FDCubicSolver solver = fd_cubic_prepare(hc, h);
      const bool last_seg = (seg == n_seg - 1);

      const int ind_re = seg * (2 * num_modes) + mode;
      const int ind_im = ind_re + num_modes;
      const double re0 = interp_array[ind_re], re1 = interp_array[num_base + ind_re];
      const double re2 = interp_array[2 * num_base + ind_re], re3 = interp_array[3 * num_base + ind_re];
      const double im0 = interp_array[ind_im], im1 = interp_array[num_base + ind_im];
      const double im2 = interp_array[2 * num_base + ind_im], im3 = interp_array[3 * num_base + ind_im];

#ifdef __CUDACC__
      const int bin_first = first_bin + threadIdx.x, bin_diff = blockDim.x;
#else
      const int bin_first = first_bin, bin_diff = 1;
#endif
      for (int i = bin_first; i <= last_bin; i += bin_diff)
      {
        const double F = sign * f_grid[i];
        double roots[3];
        const int nroots = fd_cubic_roots(&solver, F, last_seg, roots);
        if (nroots == 0)
          continue;

        cmplx S(0.0, 0.0);
        for (int r = 0; r < nroots; r++)
        {
          double x = roots[r];
          FDModeState st = fd_mode_state(phase_interp_array, n_knots, seg, h, x, m, k, n);

          // optional polish on the exact phase-spline frequency; the neighbouring interval owns a root that leaves this one
          bool keep = true;
          for (int it = 0; it < polish_steps; it++)
          {
            if (fabs(st.Fdot) <= FD_TURNOVER_EPS * fabs(st.Fddot) * h)
              break;
            x -= (st.F - F) / st.Fdot;
            if (x < 0.0 || x > h)
            {
              keep = false;
              break;
            }
            st = fd_mode_state(phase_interp_array, n_knots, seg, h, x, m, k, n);
          }
          if (!keep || (x >= h && !last_seg) || st.Fdot == 0.0)
            continue;

          const double amp_re = re0 + x * (re1 + x * (re2 + x * re3));
          const double amp_im = im0 + x * (im1 + x * (im2 + x * im3));

          cmplx amp_term2;
          if (st.Fddot == 0.0)
          {
            // large-x limit of the uniform approximation below
            amp_term2 = cmplx(cos(M_PI / 4.), -copysign(sin(M_PI / 4.), st.Fdot)) / sqrt(fabs(st.Fdot));
          }
          else
          {
            // x = (2 pi / 3) Fdot^3 / Fddot^2; SPAFunc(x) = i sqrt(x) e^{-ix} K_{1/3}(-ix)
            const double arg = 2. * M_PI * st.Fdot * st.Fdot * st.Fdot / (3. * st.Fddot * st.Fddot);
            amp_term2 = -1.0 * st.Fdot / fabs(st.Fddot) * 2. / sqrt(3.) * SPAFunc(arg) / gcmplx::sqrt(cmplx(arg, 0.0));
          }

          const double t = t_knots[seg] + x;
          double sin_p, cos_p;
          few_sincos(2. * M_PI * F * t - st.phase, &sin_p, &cos_p);
          const cmplx contribution = cmplx(amp_re, amp_im) * amp_term2 * cmplx(cos_p, sin_p);
          if (fd_isfinite(contribution.real()) && fd_isfinite(contribution.imag()))
            S += contribution;
        }

        int plus_bin = -1, conj_bin = -1;
        if (sign > 0.0)
        {
          if (write_mirror)
            plus_bin = mirror_inds[i];
          if (write_conjugate && m != 0)
            conj_bin = i;
        }
        else
        {
          plus_bin = i;
        }
        if (plus_bin >= 0)
          fd_accumulate(&waveform[plus_row * n_out_array + plus_bin], w_plus * S);
        if (conj_bin >= 0)
          fd_accumulate(&waveform[conj_row * n_out_array + conj_bin], w_conj * gcmplx::conj(S));
      }
    }
  }
}

void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                     cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                     int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                     double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  const int mode_blocks = num_modes < 65535 ? num_modes : 65535;
  dim3 grid(n_knots - 1, mode_blocks);
  make_waveform_fd<<<grid, FD_NUM_THREADS>>>(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                                             bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                                             sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  make_waveform_fd(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                   bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                   sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps);
#endif
}
```

Check of the `F̈ = 0` branch: `exp(-i·sign(Ḟ)·π/4) = cos(π/4) − i·sign(Ḟ)·sin(π/4)`. That is what `cmplx(cos(M_PI/4.), -copysign(sin(M_PI/4.), st.Fdot))` builds.

- [ ] **Step 4: Declare, wrap and register**

`interpolate.hh`, before `#endif`:

```c++
void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                     cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                     int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                     double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev);
```

`pyinterp.pyx`: add inside `cdef extern from "interpolate.hh":`

```cython
    void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                         cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                         int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                         double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev);
```

and append:

```cython
def get_waveform_fd_wrap(*args, **kwargs):

    targs, kwargs = wrapper(*args, **kwargs)

    (
        waveform,
        t_knots,
        interp_array,
        phase_interp_array,
        weights,
        mode_inds,
        bin_start,
        bin_end,
        n_knots,
        num_modes,
        n_out_array,
        f_grid,
        mirror_inds,
        sign,
        write_conjugate,
        write_mirror,
        group_modes,
        num_groups,
        group_inds,
        polish_steps,
        device
    ) = targs

    cdef size_t waveform_in = waveform
    cdef size_t t_knots_in = t_knots
    cdef size_t interp_array_in = interp_array
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t weights_in = weights
    cdef size_t mode_inds_in = mode_inds
    cdef size_t bin_start_in = bin_start
    cdef size_t bin_end_in = bin_end
    cdef size_t f_grid_in = f_grid
    cdef size_t mirror_inds_in = mirror_inds
    cdef size_t group_inds_in = group_inds

    get_waveform_fd(
        <cmplx *>waveform_in,
        <double *>t_knots_in,
        <double *>interp_array_in,
        <double *>phase_interp_array_in,
        <cmplx *>weights_in,
        <int *>mode_inds_in,
        <int *>bin_start_in,
        <int *>bin_end_in,
        n_knots,
        num_modes,
        n_out_array,
        <double *>f_grid_in,
        <int *>mirror_inds_in,
        sign,
        write_conjugate,
        write_mirror,
        group_modes,
        num_groups,
        <int *>group_inds_in,
        polish_steps,
        device
    )
```

`__init__.py`: register `get_waveform_fd_wrap` in the same five places as `get_fd_bin_ranges_wrap` in Task 3, Step 4.

- [ ] **Step 5: Implement `sum`**

In `LMKNInterpolatedFDModeSum` (`lmkn.py`), add the property and replace the `sum` stub:

```python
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
        dt: float | None = None,
        f_out: "xp_ndarray | None" = None,
        polish_steps: int = 0,
        **kwargs,
    ):
        r"""Construct the frequency-domain waveform with the stationary-phase approximation.

        Arguments:
            dt: Time cadence in seconds, fixing the default FFT frequency grid. Ignored if f_out is provided.
            f_out: Custom output frequencies in Hz, any spacing. Frequencies swept by no mode are
                filled with zeroes.
            polish_steps: Newton steps refining each stationary time on the exact phase-spline
                frequency after the closed-form cubic solve. Default 0: the phase is stationary
                there, so small root-time errors only enter at second order.
            **kwargs: For flexibility, not used in this module.
        """
        if polish_steps < 0:
            raise ValueError(f"polish_steps must be non-negative; got {polish_steps}.")
        if bool(self.t_knots[-1] < self.t_knots[0]):
            raise NotImplementedError(
                "Frequency-domain summation does not support trajectories with decreasing time."
            )

        grid = self._setup_frequency_grid(dt=dt, f_out=f_out)
        self.frequencies = grid.f

        if bool(self.xp.any(self._degenerate_modes(self.xp.asarray(self.mode_result.modes_arr)))):
            get_logger().warning(
                "Skipping modes with m = k = n = 0: their frequency is identically zero, so the stationary-phase approximation does not apply."
            )

        if self.mode_groups is not None and self.num_mode_groups is not None:
            group_modes = True
            num_mode_groups = self.num_mode_groups
            group_inds = self.xp.asarray(self.mode_groups).flatten().astype(np.int32)
        else:
            group_modes = False
            num_mode_groups = 2
            group_inds = self.xp.zeros(1, dtype=np.int32)  # dummy group_inds since not grouping modes

        n_knots = len(self.t_knots)
        num_modes = self.mode_result.modes_arr.shape[0]
        phase = self.xp.ascontiguousarray(self.phase_interp_array)
        weights = self.xp.ascontiguousarray(self.xp.asarray(self.summation_weights, dtype=np.complex128))
        mode_inds = self._mode_inds

        # one pass when every plus-m term can be mirrored from the conjugate pass, else a second
        # pass evaluating the plus-m terms at F = -f
        passes = [(1.0, True, grid.symmetric)]
        if not grid.symmetric:
            passes.append((-1.0, False, False))

        for sign, write_conjugate, write_mirror in passes:
            bin_start, bin_end = self.bin_ranges(grid.f, sign)
            self.get_waveform_fd(
                self.out.reshape(-1),  # self.out is already C-contiguous (see _allocate_output_memory)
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
                sign,
                write_conjugate,
                write_mirror,
                group_modes,
                num_mode_groups // 2,
                group_inds,
                int(polish_steps),
                self._device,
            )

        if grid.inverse_sort_order is not None:
            n_f = grid.f.size
            if self.mode_groups is not None:
                self.out[:, :n_f] = self.out[:, :n_f][:, grid.inverse_sort_order]
            else:
                self.out[:n_f] = self.out[:n_f][grid.inverse_sort_order]
            self.frequencies = grid.f[grid.inverse_sort_order]
```

Add `from ..utils.globals import get_logger` to the imports in `lmkn.py`.

Notes:
- `self.frequencies` ends up in the caller's order, matching the output columns.
- `LMKNDirectTDModeSum` is untouched.
- The TD `sum` passes `num_mode_groups // 2` with `num_mode_groups = 1` when ungrouped; the kernel ignores it then, so `2` here is equally harmless.

- [ ] **Step 6: Rebuild and run tests**

Run: `$PY -m pip install -e . --no-build-isolation`
Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider -s`
Expected: all pass. The `-s` flag shows the printed mismatches.

If a mismatch test fails, diagnose before touching thresholds:
- Mismatch ≈ 2 (anti-correlated): overall sign error. Compare `np.vdot(out, fft) / np.vdot(out, out)` for the single mode.
- Mismatch ≈ 1 with the power in the wrong half: the plus/conjugate placement is swapped.
- Mismatch between `1e-3` and `1e-2`, with correct sign and placement: this is an SPA accuracy question for the fixture. **Stop and report the observed values to the user.** Do not loosen the threshold yourself.

- [ ] **Step 7: Run the full suite and commit**

Run: `$PY -m pytest src/few/tests/ -q -p no:cacheprovider` → Expected: all pass.

```bash
git add src/few/cutils/interpolate.cu src/few/cutils/interpolate.hh src/few/cutils/pyinterp.pyx src/few/cutils/__init__.py src/few/summation/lmkn.py src/few/tests/test_fd_summation.py
git commit -m "feat(summation): stationary-phase FD kernel and LMKNInterpolatedFDModeSum.sum

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: FD/TD API parity (grouping, custom grids, flags, `out`)

**Files:**
- Test: `src/few/tests/test_fd_summation.py`
- Modify (only if a test exposes a bug): `src/few/summation/lmkn.py`, `src/few/summation/base.py`

**Interfaces:**
- Consumes: `LMKNInterpolatedFDModeSum.__call__`, `.frequencies`, `.get_mode_group_dict`, `generator.instantiated_summation_module` (the TD module).

- [ ] **Step 1: Write the tests**

Append to `src/few/tests/test_fd_summation.py`:

```python
@pytest.fixture(scope="module")
def fd_default(generator):
    fd = _fd_module(generator)
    out = fd(dt=DT, apply_harmonics=True).copy()
    return fd, out, fd.frequencies.copy()


@pytest.mark.parametrize("option", ["mode", "l", "m", "multipole"])
def test_grouped_rows_sum_to_the_ungrouped_output(generator, fd_default, option):
    fd, total, _ = fd_default
    grouped = fd(dt=DT, group_modes_by=option, apply_harmonics=True)
    assert np.allclose(grouped.sum(axis=0), total, rtol=0, atol=1e-10 * np.abs(total).max())
    fd_keys = list(fd.get_mode_group_dict(grouped).keys())
    td_keys = list(generator.get_modes(dt=DT, group_modes_by=option, return_dict=True).keys())
    assert fd_keys == td_keys


def test_f_out_subsets_match_the_default_grid(generator, fd_default):
    fd, total, f = fd_default
    zero = f.size // 2
    every_seventh = np.arange(0, f.size, 7)  # its negations are mostly off-grid: second pass
    symmetric = np.where(np.abs(np.arange(f.size) - zero) % 7 == 0)[0]  # mirror pass only
    scale = np.abs(total).max()
    for idx in (every_seventh, symmetric):
        out = fd(f_out=f[idx], apply_harmonics=True)
        assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * scale)


def test_positive_only_f_out_matches_default_grid(generator, fd_default):
    fd, total, f = fd_default
    idx = np.where(f > 0)[0][::5]
    out = fd(f_out=f[idx], apply_harmonics=True)
    assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * np.abs(total).max())


def test_unsorted_f_out_is_returned_in_the_callers_order(generator, fd_default, caplog):
    fd, total, f = fd_default
    idx = np.arange(0, f.size, 11)
    perm = np.random.default_rng(1).permutation(idx.size)
    with caplog.at_level(logging.WARNING, logger="few"):
        out = fd(f_out=f[idx][perm], apply_harmonics=True)
    assert "unsorted" in caplog.text
    assert np.allclose(out, total[idx][perm], rtol=0, atol=1e-10 * np.abs(total).max())
    assert np.array_equal(fd.frequencies, f[idx][perm])


def test_weighting_flags_scale_fd_exactly_as_td(generator):
    """Per-mode rows differ between flag settings only by constant complex weights, so the
    FD ratio at a bin must equal the TD ratio at a sample."""
    from few.summation.lmkn import LMKNInterpolatedTDModeSum

    fd_src, fd_det = _fd_module(generator, "source"), _fd_module(generator, "detector")
    td_src = LMKNInterpolatedTDModeSum(generator.trajectory_result, generator.mode_result, "source", force_backend="cpu")
    td_det = LMKNInterpolatedTDModeSum(generator.trajectory_result, generator.mode_result, "detector", force_backend="cpu")
    groups = _selection(fd_src, [_mode_index(fd_src, (2, 2, 0, 0))])

    def ratio(a, b):
        peak = np.unravel_index(np.argmax(np.abs(b)), b.shape)
        return a[peak] / b[peak]

    fd_h = fd_src(dt=DT, group_modes_by=groups, apply_harmonics=True).copy()
    fd_b = fd_src(dt=DT, group_modes_by=groups, apply_harmonics=False).copy()
    td_h = td_src(dt=DT, group_modes_by=groups, apply_harmonics=True).copy()
    td_b = td_src(dt=DT, group_modes_by=groups, apply_harmonics=False).copy()
    for row in (0, 1):
        assert np.isclose(ratio(fd_h[row], fd_b[row]), ratio(td_h[row], td_b[row]), rtol=1e-10)

    fd_d = fd_det(dt=DT, group_modes_by=groups, apply_harmonics=True)
    td_d = td_det(dt=DT, group_modes_by=groups, apply_harmonics=True)
    for row in (0, 1):
        assert np.isclose(ratio(fd_d[row], fd_h[row]), ratio(td_d[row], td_h[row]), rtol=1e-10)


def test_oversized_out_is_written_only_in_grid_columns(generator, fd_default):
    fd, total, f = fd_default
    out = np.zeros(f.size + 17, dtype=np.complex128)
    result = fd(dt=DT, apply_harmonics=True, out=out)
    assert result is out
    assert np.allclose(out[: f.size], total, rtol=0, atol=1e-10 * np.abs(total).max())
    assert np.all(out[f.size :] == 0)
```

- [ ] **Step 2: Run tests**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider`
Expected: all pass. These are parity checks on behaviour Task 4 should already give.

If one fails, fix the cause in `lmkn.py` / `base.py` rather than the test. For example, `test_oversized_out_is_written_only_in_grid_columns` fails if the grid length is taken from `self.out.shape[-1]` instead of `num_pts + num_pts_pad`. Add a one-line comment above the fix naming the test it satisfies.

- [ ] **Step 3: Run the full suite and commit**

Run: `$PY -m pytest src/few/tests/ -q -p no:cacheprovider` → Expected: all pass.

```bash
git add src/few/tests/test_fd_summation.py src/few/summation/lmkn.py src/few/summation/base.py
git commit -m "test(summation): FD/TD parity for grouping, custom grids, weighting flags and out

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Stationary-point reference check (including turnovers)

**Files:**
- Test: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Consumes: `LMKNInterpolatedFDModeSum` (`.spline`, `.summation_weights`, `.frequencies`), `_mode_frequency` helper (Task 3).

- [ ] **Step 1: Write the test**

Append to `src/few/tests/test_fd_summation.py`:

```python
from scipy.optimize import brentq


def _spa_reference(fd, j, F):
    """S(F) for mode j by brute force: every stationary point on the whole trajectory from dense
    sampling plus brentq on the exact phase-spline frequency, then the legacy SPA formula."""
    trajectory = fd.trajectory_result
    mode = np.asarray(fd.mode_result.modes_arr[j])
    num_modes = fd.mode_result.modes_arr.shape[0]
    t = np.linspace(trajectory.t[0], trajectory.t[-1], 40001)
    g = _mode_frequency(trajectory, mode, t) - F
    S = 0j
    for a in np.where(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
        ts = brentq(lambda s: _mode_frequency(trajectory, mode, s)[0] - F, t[a], t[a + 1], xtol=1e-12)
        Fdot = _mode_frequency(trajectory, mode, ts, order=2)[0]
        Fddot = _mode_frequency(trajectory, mode, ts, order=3)[0]
        phase = 2 * np.pi * _mode_frequency(trajectory, mode, ts, order=0)[0]
        y = np.asarray(fd.spline(np.atleast_1d(ts)))[:, 0]
        A = y[j] + 1j * y[num_modes + j]
        x = 2 * np.pi * Fdot**3 / (3 * Fddot**2)
        spafunc = 1j * np.sqrt(x + 0j) * np.exp(-1j * x) * kv(1 / 3, -1j * x)
        amp = -Fdot / abs(Fddot) * 2 / np.sqrt(3) * spafunc / np.sqrt(x + 0j)
        S += A * amp * np.exp(1j * (2 * np.pi * F * ts - phase))
    return S


@pytest.mark.parametrize("polish_steps", [0, 2])
@pytest.mark.parametrize("mode", [(2, 2, 0, 0), (2, 1, 0, -1), (2, 0, 0, 1)])
def test_kernel_matches_brute_force_spa(generator, mode, polish_steps):
    """(2, 0, 0, 1) has a frequency turnover in this fixture (checked below), so bins near the
    turnover frequency have two stationary points."""
    fd = _fd_module(generator)
    j = _mode_index(fd, mode)
    trajectory = generator.trajectory_result
    F_track = _mode_frequency(trajectory, mode, np.linspace(trajectory.t[0], trajectory.t[-1], 4001))
    if mode == (2, 0, 0, 1):
        Fdot_track = _mode_frequency(trajectory, mode, np.linspace(trajectory.t[0], trajectory.t[-1], 4001), order=2)
        assert Fdot_track.min() < 0 < Fdot_track.max()
    out = fd(dt=DT, group_modes_by=_selection(fd, [j]), apply_harmonics=False, polish_steps=polish_steps)
    f = fd.frequencies
    weights = np.asarray(fd.summation_weights)
    num_modes = fd.mode_result.modes_arr.shape[0]
    l, m, k, n = mode
    w_plus, w_conj = weights[j], (-1) ** (l + k) * weights[num_modes + j]
    inside = np.where((f > F_track.min()) & (f < F_track.max()))[0]
    # include the bins nearest the frequency extrema, where turnovers put two stationary points
    picks = np.unique(np.concatenate([inside[:: max(1, inside.size // 8)], inside[:3], inside[-3:]]))
    for i in picks:
        S = _spa_reference(fd, j, f[i])
        if m != 0:
            assert np.isclose(out[1, i], w_conj * np.conj(S), rtol=1e-5, atol=1e-9 * abs(S)), (mode, f[i])
        mirror = 2 * (f.size // 2) - i
        if 0 <= mirror < f.size:
            assert np.isclose(out[0, mirror], w_plus * S, rtol=1e-5, atol=1e-9 * abs(S)), (mode, f[i])
```

Why `(2, 0, 0, 1)` should work: the Task 3 probe showed `Ḟ` changing sign for modes `(2,0,0,±1…±3)` in this fixture. The assertion inside the test pins that assumption. If it fails, the fixture no longer exercises a turnover: pick another mode from `[m == 0, n ≠ 0]` whose `Ḟ` changes sign, and update the parametrization.

If `(2, 1, 0, -1)` is not in `modes_arr` for this fixture, `_mode_index` raises `IndexError`. Replace it with any mode where `m ≠ 0` and `n < 0` that is present.

- [ ] **Step 2: Run the test**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider -k brute_force`
Expected: 6 passed.

The tolerance is `rtol=1e-5` because the kernel's `SPAFunc` uses an asymptotic series for `|x| > 7`, while the reference uses scipy's exact `kv`. If only the `polish_steps=0` cases fail and the `polish_steps=2` cases pass, the Hermite frequency model is not accurate enough for this fixture at the default. **Stop and report the observed errors to the user**, since choosing the default is their decision. Do not change the default or the tolerance yourself.

If a turnover bin fails, check first whether the kernel dropped a root or double-counted one. Count the stationary points the reference finds against `fd_cubic_roots` roots by adding a temporary `printf` in the CPU build, and remove it afterwards. Do not loosen `rtol`.

- [ ] **Step 3: Commit**

```bash
git add src/few/tests/test_fd_summation.py
git commit -m "test(summation): check FD kernel against brute-force stationary-phase reference

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Remove legacy FD code, wire `"fd"`, docs, GPU parity

**Files:**
- Delete: `src/few/summation/fdinterp.py`
- Modify: `src/few/waveform/base.py:6,39-43,125-132`
- Modify: `src/few/cutils/interpolate.cu` (delete `interp_time_for_fd` + `interp_time_for_fd_wrap`, the commented `get_mode_value_fd` block, `cube_roots`, `#define NUM_THREADS_FD`, `#define MAX_SPLINE_POINTS`, `make_generic_kerr_waveform_fd`, `get_waveform_generic_fd`)
- Modify: `src/few/cutils/interpolate.hh`, `src/few/cutils/pyinterp.pyx`, `src/few/cutils/__init__.py` (drop every `get_waveform_generic_fd*`)
- Modify: `docs/source/user/sum.rst:22`
- Test: `src/few/tests/test_fd_summation.py`

**Interfaces:**
- Produces: `WaveformModelBase.summation_options == {"td": LMKNInterpolatedTDModeSum, "fd": LMKNInterpolatedFDModeSum}`.

- [ ] **Step 1: Write the failing tests**

Append to `src/few/tests/test_fd_summation.py`:

```python
def test_waveform_model_fd_output_uses_the_new_mode_sum():
    from few.summation.lmkn import LMKNInterpolatedFDModeSum
    from few.waveform.models import GSFEccentricWaveform

    gen = GSFEccentricWaveform(force_backend="cpu")(
        dict(PARAMS), output_domain="fd", output_frame="source", trajectory_kwargs=dict(duration=2e5)
    )
    assert type(gen.instantiated_summation_module) is LMKNInterpolatedFDModeSum
    h = gen.get_polarisations(dt=DT, output_frame="source")
    assert h.ndim == 1 and np.all(np.isfinite(h)) and np.abs(h).max() > 0


def test_legacy_fd_code_is_gone():
    import importlib.util

    from few.utils.globals import get_backend

    assert importlib.util.find_spec("few.summation.fdinterp") is None
    assert not hasattr(get_backend("cpu"), "get_waveform_generic_fd_wrap")


@pytest.mark.skipif(
    not __import__("few.utils.globals", fromlist=["has_backend"]).has_backend("gpu"),
    reason="no GPU backend available",
)
def test_gpu_matches_cpu(generator):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    cpu = _fd_module(generator)(dt=DT, group_modes_by="multipole", apply_harmonics=True)
    gpu_module = LMKNInterpolatedFDModeSum(
        generator.trajectory_result, generator.mode_result, "source", force_backend="gpu"
    )
    gpu = gpu_module(dt=DT, group_modes_by="multipole", apply_harmonics=True)
    gpu = gpu.get() if hasattr(gpu, "get") else np.asarray(gpu)
    assert np.allclose(gpu, cpu, rtol=1e-10, atol=1e-10 * np.abs(cpu).max())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest src/few/tests/test_fd_summation.py -q -p no:cacheprovider -k "waveform_model_fd or legacy_fd"`
Expected: FAIL, because `type(...)` is `FDInterpolatedModeSum`, `fdinterp` is still importable, and the legacy wrapper is still present.

- [ ] **Step 3: Rewire the waveform layer and delete legacy Python**

`src/few/waveform/base.py`:
- line 6: delete `from ..summation.fdinterp import FDInterpolatedModeSum`
- line 7: `from ..summation.lmkn import LMKNInterpolatedFDModeSum, LMKNInterpolatedTDModeSum`
- `summation_options`: `return {"td": LMKNInterpolatedTDModeSum, "fd": LMKNInterpolatedFDModeSum}`
- both docstrings (around lines 39-43 and 125-131): replace `FDInterpolatedModeSum` / `few.summation.FDInterpolatedModeSum` with `LMKNInterpolatedFDModeSum` / `few.summation.lmkn.LMKNInterpolatedFDModeSum`.

Then `git rm src/few/summation/fdinterp.py`.

`docs/source/user/sum.rst` line 22: replace `.. .. automodule:: few.summation.fdinterp` with the entry for `LMKNInterpolatedFDModeSum`, formatted like the TD class entry in the same file. Check that file for the exact directive style (`autoclass` vs `automodule`, options) and copy it.

- [ ] **Step 4: Delete legacy C++/Cython**

- `interpolate.cu`: delete `interp_time_for_fd` and `interp_time_for_fd_wrap` (the block after `interpolate_arrays`, ending just before the `MODE SUMMATION` banner). Delete everything from the commented `// build mode value with specific phase and amplitude values` block through the end of `get_waveform_generic_fd`: this covers `cube_roots`, `#define NUM_THREADS_FD 256`, `#define MAX_SPLINE_POINTS 210` and `make_generic_kerr_waveform_fd`. Keep `SPAFunc` and its Bessel helpers, which sit **before** that block. Keep everything under the new `FREQUENCY-DOMAIN (STATIONARY-PHASE) SUMMATION` banner.
- `interpolate.hh`: delete the `get_waveform_generic_fd` declaration.
- `pyinterp.pyx`: delete the `get_waveform_generic_fd` extern declaration and `def get_waveform_generic_fd_wrap`.
- `__init__.py`: delete the five `get_waveform_generic_fd_wrap` lines.

Then check nothing else references them:

Run: `grep -rn "generic_fd\|interp_time_for_fd\|cube_roots\|fdinterp\|FDInterpolatedModeSum" src docs examples --include='*.py' --include='*.pyx' --include='*.cu' --include='*.hh' --include='*.rst'`
Expected: no output. Notebooks (`*.ipynb`) are out of scope; if any match `FDInterpolatedModeSum`, list them in the commit message body instead of editing them.

- [ ] **Step 5: Rebuild and run everything**

Run: `$PY -m pip install -e . --no-build-isolation`
Run: `$PY -m pytest src/few/tests/ -q -p no:cacheprovider`
Expected: all pass. `test_gpu_matches_cpu` is skipped on this machine.

- [ ] **Step 6: Commit**

```bash
git add -A src/few/summation src/few/waveform/base.py src/few/cutils docs/source/user/sum.rst src/few/tests/test_fd_summation.py
git commit -m "feat(waveform): route output_domain='fd' to LMKNInterpolatedFDModeSum; remove legacy FD code

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Self-Review Notes (for the executor)

- Spec §6 test 9 (GPU parity) is skipped locally. Run it on a CUDA machine before merging.
- Spec §3.2 "arithmetic for the default grid" is replaced by binary search everywhere. The spec was updated to match; it is one code path with identical results.
- Spec §3.3 root finding is the legacy closed-form cubic in real arithmetic (Cardano / trigonometric), with a quadratic/linear fallback and per-segment precomputation. It replaces the complex-arithmetic `cube_roots`; polish is optional and defaults to 0.
