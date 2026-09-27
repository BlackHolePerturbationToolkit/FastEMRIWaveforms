# Frequency-domain summation kernel — design

- **Branch:** `refactoring-fd-summation` (from `refactoring` @ `121d105d`)
- **Date:** 2026-09-26
- **Status:** implemented on branch.

## 1. Goal

Port the legacy stationary-phase (SPA) frequency-domain summation
(`few/summation/fdinterp.py` + `make_generic_kerr_waveform_fd` in
`few/cutils/interpolate.cu`) onto the refactored summation API, so that the FD
module mirrors the time-domain module `LMKNInterpolatedTDModeSum` as closely as
possible.

### Decisions (from the user)

1. Keep the SPA methodology; restructure to match the new code.
2. Keep the legacy kernel structure where possible, but adopt the new output
   conventions and API.
3. All mode frequencies and their derivatives come from the 8-coefficient phase
   spline of `Phi_phi`, `Phi_theta`, `Phi_r` held by `TrajectoryResult`.
4. FD output and mode-grouping semantics match TD; the FD module mirrors TD.

### Success criteria

- `LMKNInterpolatedFDModeSum` is a drop-in `"fd"` summation for
  `WaveformModelBase` with the same `__call__` signature as TD.
- For modes below Nyquist, FD output agrees with `dt * fftshift(fft(h_td))`
  (windowed, in-band) to the tolerance set in §6.
- Grouping options, `get_mode_group_dict`, `apply_harmonics`,
  `summation_weights` and `output_frame` scaling behave identically to TD.
- Legacy FD code (`fdinterp.py`, legacy kernel and wrappers) is removed.

### Out of scope

- Splitting output into `h̃+` / `h̃×` (waveform-layer concern, later work).
- New summation methods other than SPA.
- OpenMP parallelism for the CPU path (TD has none either).

## 2. Architecture and Python API

### Class layout

- **`few/summation/base.py`**
  - Add `InterpolatedFDSummationBase(SummationBase)`, sibling of
    `InterpolatedTDSummationBase`, with `output_domain = "fd"` and
    `_setup_kernel_args(dt, f_out)` (§3.1).
- **`few/summation/lmkn.py`**
  - Extract a shared base class, `LMKNInterpolatedModeSumBase(SummationBase)`, holding everything
    in `LMKNInterpolatedTDModeSum` that is not domain-specific:
    - `__init__`: amplitude `StackedCubicSplineInterpolant` over
      `trajectory_result.t` (real parts stacked above imaginary parts), and the
      knot-major phase coefficient array
      (`transpose(coeffs, [2, 0, 1]).flatten()` of
      `get_spline_coefficients_for_labels(["Phi_phi", "Phi_theta", "Phi_r"])`);
    - `supported_backends`, `mode_grouping_options`,
      `perform_custom_mode_grouping`.
  - `LMKNInterpolatedTDModeSum(LMKNInterpolatedModeSumBase, InterpolatedTDSummationBase)`:
    keeps its `get_waveform` property and `sum()`; behaviour unchanged.
  - New `LMKNInterpolatedFDModeSum(LMKNInterpolatedModeSumBase, InterpolatedFDSummationBase)`:
    adds `get_waveform_fd` / `get_bin_ranges_fd` properties and `sum()`.
    Declares `module_references` including `REFERENCE.FD`.
- **`few/summation/fdinterp.py`**: deleted.
- **`few/waveform/base.py`**: `"fd"` maps to `LMKNInterpolatedFDModeSum`;
  import and docstrings updated.
- **`docs/source/user/sum.rst`**: replace the commented `fdinterp` automodule
  with the new class.

### Call API

Identical to TD, plus one new keyword: `polish_steps` (default 1), the number of Newton
polish steps applied to each stationary time (§3.3 step 2).

`t0`, `duration` and `pad_output` only size the default frequency grid, exactly as for TD's
default time grid; they do not window the summation. The stationary-phase sum always covers
the whole trajectory, so a `duration` shorter than the trajectory, or a `t0` after its start,
only changes which frequencies the default grid samples, not which times contribute to the
value at each frequency (a warning is emitted when this looks like the caller expected
windowing; see `LMKNInterpolatedFDModeSum.sum`).

- **Default grid:** `N = num_pts + num_pts_pad` from `dt` / `duration` /
  `pad_output` (existing base-class logic), then
  `f = arange(-(N // 2), (N - 1) // 2 + 1) / (N * dt)` — ascending, signed,
  zero at index `N // 2` (same grid as legacy; built without `fftfreq` because
  numpy and cupy differ).
- **`f_out`:** custom frequencies, any spacing. Unsorted input is sorted,
  warned about, and permuted back after summation, exactly as TD handles
  `t_out`.
- **`t0`:** affects only the base-class point count; it does not shift the
  Fourier phase reference (§4.1).

### Output

- Complex `out`, shape `(N,)` ungrouped or `(num_mode_groups, N)` grouped;
  rows `[0, G)` hold plus-m contributions and rows `[G, 2G)` their conjugate
  counterparts — same layout as TD.
- `out(f)` is the Fourier transform of the complex TD signal
  `h = h_plus - i h_cross` in the numpy sign convention (§4.1).
- Mass–distance scaling, `apply_harmonics`, `summation_weights` and the
  `(-1)^(l+k)` conjugate-mode factor (applied inside the kernel) behave as in
  TD.

## 3. Kernel and data flow

### Mathematical core

For one stored mode with amplitude `A(t)` and phase
`Φ(t) = m Φ_φ + k Φ_θ + n Φ_r`, define mode frequency `F(t) = Φ̇ / 2π` and

```
S(F) = ∫ A(t) e^{-iΦ(t)} e^{+2πiFt} dt
```

(the legacy SPA quantity), stationary where `F(t*) = F`. Its SPA value is

```
S(F) ≈ A(t*) · amp_term2(Ḟ, F̈) · exp(i (2π F t* − Φ(t*)))
amp_term2 = −(Ḟ / |F̈|) · (2 / √3) · SPAFunc(x) / √x,   x = 2π Ḟ³ / (3 F̈²)
```

Note: this formula uses the mathematical definition `SPAFunc(x) = i√x e^{-ix} K_{1/3}(-ix)`.
The C++ `SPAFunc` returns its negative, so the kernel omits the leading minus sign; legacy
compensated with `fd_sig = -flip(...)`.

summed over stationary points. In the numpy convention
`h̃(f) = ∫ h(t) e^{-2πift} dt`:

- plus-m term at output bin `f`: `W+ · S(−f)`
- conjugate term at output bin `f`: `(−1)^(l+k) · W− · conj(S(f))`

so one evaluation of `S(F)` feeds the conjugate bin at `+F` and the plus bin
at `−F`. `W±` are the two halves of `summation_weights`.

### 3.1 Python side (`_setup_kernel_args` + `sum`)

1. Build the sorted frequency grid (default or `f_out`) and store it as
   `self.frequencies`. Build `mirror_inds[i]`: the index of `−f[i]` on the
   grid, or `−1` if `−f[i]` is not a grid value. Build `unpaired_inds`: the
   indices `i` with `mirror_inds[i] < 0`, i.e. bins whose negation is not
   itself a grid value, so the plus-m term cannot reach them by mirroring the
   conjugate-term computation at their partner bin. The default grid has
   `unpaired_inds = []` for odd `N`; with even `N` it has one unpaired bin,
   `−N/2 · df` (Nyquist), whose partner `+N/2 · df` lies outside the grid.
   A one-sided `f_out` (e.g. all-positive) has every bin unpaired except a
   `0` bin, which is its own mirror partner.
2. Launch pre-kernel `fd_bin_ranges` (§3.2) to get per-(mode, segment) bin
   index ranges on device.
3. Call `get_waveform_fd` with arguments laid out like TD `get_waveform`:
   `out, t_knots, amp interp_array, phase_interp_array, weights, mode_inds,
   bin_start, bin_end, n_knots, num_modes, n_out, f_grid, mirror_inds, sign,
   write_conjugate, write_mirror, group_modes, num_groups, group_inds,
   polish_steps, device`.
   Pass A (`sign = +1`, `write_conjugate = True`, `write_mirror = True`)
   always runs over the full grid: it writes the conjugate term to bin `i`,
   and the plus-m term to `mirror_inds[i]` whenever that is `≥ 0` (a no-op at
   unpaired bins). When `unpaired_inds` is non-empty, pass B (`sign = −1`,
   plus terms only) then runs on the sub-grid `f_out[unpaired_inds]` (still
   sorted, since `unpaired_inds` is a subsequence of the sorted grid), writing
   into a fresh zero buffer of that sub-grid's length, which is added into
   `out` at the `unpaired_inds` columns.
4. Undo the `f_out` sort permutation if needed.
5. Trajectories integrated backwards (decreasing `t`) raise
   `NotImplementedError`; the TD kernel makes the same increasing-time
   assumption.

### 3.2 Pre-kernel `fd_bin_ranges`

One thread per (mode, segment):

- Build a cubic Hermite `F_H(t)` on the segment from exact `F` and `Ḟ` at both
  ends, computed from the phase spline. No global spline solve; continuous in
  `F` and `Ḟ` across segments.
- `Fmin`, `Fmax` from the endpoint values plus interior extrema of `F_H`
  (roots of its quadratic derivative that lie in the segment).
- Pass A range: indices of grid values `f` with `f ∈ [Fmin, Fmax]`
  (conjugate bins; `F = +f`), found by binary search on the sorted grid (one
  code path for default and custom grids; `O(log N)` per thread).
- Pass B range (only when `unpaired_inds` is non-empty): indices, into the
  `unpaired_inds` sub-grid, of values `f` with `−f ∈ [Fmin, Fmax]` (plus bins;
  `F = −f`).
- Store as `int32` arrays of shape `(num_modes, n_knots − 1)` for start and
  end per pass; an empty range has `start > end`.
- In pass A, the plus bin for bin `i` is `mirror_inds[i]`; when that is `−1`
  the plus contribution is dropped there (it is filled by pass B instead).
- Modes with `m = k = n = 0` get an empty range.

### 3.3 Main kernel `make_waveform_fd`

Replaces `make_generic_kerr_waveform_fd`.

- **Launch:** grid `(n_knots − 1, min(num_modes, 65535))` with a stride loop
  over modes; `NUM_THREADS_FD = 256` threads striding over the bins of that
  (mode, segment). Each thread recomputes the per-(mode, segment) setup
  (segment phase coefficients, the mode's amplitude coefficients, and the
  `F`-independent parts of the cubic solve in step 1) independently; hoisting
  this shared setup into block-local/shared memory once per block, instead of
  recomputing it per thread, is a possible GPU optimisation not implemented
  here.
- **Per bin**, target frequency `F`:
  1. Solve the cubic `F_H(t) = F` in closed form, as legacy does, but in real
     arithmetic. Everything that does not depend on `F` is computed once per
     (mode, segment): the cubic in `u = (t − t_i)/h`, its leading coefficient,
     the depressed-cubic shift and `p`, and the constant part of `q`. Per bin
     only `q = q₀ − F/a` changes. The discriminant then picks one of two forms:
     - Cardano for one real root, with one `sqrt` and one `cbrt`, written to
       avoid cancellation;
     - the trigonometric form for three real roots, with one `acos` and three
       `cos`.

     This fixes the two legacy `cube_roots` defects without iteration:
     - a leading coefficient `|a| ≤ √ε · max(|a|, |b|, |c|)` switches to the
       stable quadratic formula, or the linear one, instead of dividing by ~0
       (legacy gives NaN);
     - complex roots are never produced, so their real parts can no longer
       pass as spurious stationary points (legacy
       `TODO: check imaginary part`).

     The `√ε` threshold balances the error of dropping the cubic term against
     the cancellation error of the cubic formula. A constant `F_H` has no
     roots. Exact duplicate roots count once. A root within `ε · h` of an
     interior knot (`ε = √DBL_EPSILON`) is found by both neighbouring
     intervals and is owned by whichever side the mode frequency is moving
     toward there: the previous interval owns it iff
     `(F − F_knot) · Ḟ_knot < 0`, evaluated identically by both intervals so
     they agree bit for bit; the other interval discards it (bin ranges are
     padded by the same window so neither interval's range excludes a root it
     might need to evaluate and then discard). Trajectory ends have no
     competing interval and are closed.
  2. Optional Newton polish on the exact `F(t) = Φ̇ / 2π` from the phase
     spline, `polish_steps` iterations (a `__call__` keyword, **default 1**).
     Measured on a representative fixture, one Newton step takes the
     stationary times from the Hermite frequency model's ~1e-3 relative
     accuracy to ~1e-6, for about 15% more runtime (0.15 s vs. 0.13 s summing
     all 153 modes); `polish_steps = 0` skips the polish and reproduces the
     legacy (Hermite-only) accuracy. At a stationary point the phase
     `2πFt − Φ` is flat, so a root-time error `δt` shifts it by only about
     `π·Ḟ·δt²`; polishing costs one extra phase-spline evaluation per step.
     When enabled: skip polishing when `|Ḟ| < ε_turn · |F̈| · Δt_seg` (near a
     turnover), and discard a root that leaves the segment (the neighbouring
     segment owns it).
  3. Evaluate `Φ`, `Ḟ`, `F̈` from the phase spline and `A` from the amplitude
     spline at `t*`; form `S` as in §3. Guards: skip a root with `Ḟ = 0`
     exactly; when `F̈ = 0` exactly use the leading-order SPA factor
     `exp(−i·sign(Ḟ)·π/4) / √|Ḟ|` (the large-`x` limit of `amp_term2`);
     drop non-finite contributions.
  4. Scatter:
     - conjugate bin (`+F`): `(−1)^(l+k) · W− · conj(S)`, skipped for `m = 0`
       (TD writes no conjugate row for `m = 0`);
     - plus bin (`−F`): `W+ · S`, via the mirror index in pass A (paired
       bins) or computed directly in pass B (unpaired bins), where the
       target is `F = −f` and only the plus contribution is written.
- **Accumulation:** `atomicAddComplex` on GPU, `+=` on CPU. Grouped output
  uses `group_inds` row offsets (`row` for plus, `row + num_groups` for
  conjugate) and skips `group_inds < 0`, as TD does.
- **CPU path:** plain loops over modes, segments, bins.
- **Phase-spline derivatives:** `Ḟ` and `F̈` use the legacy closed-form
  derivatives of the 8-coefficient nested form; `F` uses the analogous first
  derivative (new, same pattern).

### 3.4 Removed code

- `few/summation/fdinterp.py`.
- `make_generic_kerr_waveform_fd`, `get_waveform_generic_fd`,
  `interp_time_for_fd`, `interp_time_for_fd_wrap` in `interpolate.cu`
  (+ declarations in `interpolate.hh`).
- `get_waveform_generic_fd_wrap` in `pyinterp.pyx` and its registrations in
  `few/cutils/__init__.py`.
- `cube_roots` (replaced by the real-arithmetic closed-form solver; see §3.3 step 1).
- Kept: `SPAFunc` and its Bessel helpers, `atomicAddComplex`.

### 3.5 New code in `cutils`

- `interpolate.cu` / `interpolate.hh`: `fd_bin_ranges` kernel + host wrapper
  `get_fd_bin_ranges`; `make_waveform_fd` kernel + host wrapper
  `get_waveform_fd`.
- `pyinterp.pyx`: `get_fd_bin_ranges_wrap`, `get_waveform_fd_wrap`, using the
  existing `wrapper(*args)` pointer-casting pattern.
- `few/cutils/__init__.py`: register both on CPU and GPU backends, replacing
  `get_waveform_generic_fd_wrap`.

## 4. Conventions, edge cases, error handling

### 4.1 Conventions

- Fourier transform uses absolute trajectory time:
  `out(f) = ∫ h(t) e^{−2πift} dt`, with `t` as stored in `TrajectoryResult`.
  For the default case (trajectory starting at `t = 0`),
  `out ≈ dt · fftshift(fft(h_td))`.
- The legacy post-processing (`−flip`, h̃+/h̃× split, `mask_positive`) is not
  reproduced.

### 4.2 Edge cases

| Case | Handling |
|---|---|
| Turnover (`Ḟ → 0`) | Legacy `SPAFunc` uniform approximation; three-real-root branch of the cubic solver; optional Newton polish skipped below the `ε_turn` threshold. |
| Near-quadratic or linear frequency on a segment | Quadratic / linear fallback of the cubic solver (§3.3 step 1). |
| Root on segment boundary | Within `ε · h` of an interior knot (`ε = √DBL_EPSILON`): owned by the interval on the side the mode frequency is moving toward, i.e. the previous interval owns it iff `(F − F_knot) · Ḟ_knot < 0`; bin ranges padded by the same window. Trajectory ends are closed. |
| Degenerate mode (mode indices `m = k = n = 0`, so its frequency is identically zero) | Mode skipped; one warning per call. Detected in Python by `_degenerate_modes` directly from the mode indices, not from the phase-spline frequency. |
| Frequencies outside grid | Empty bin ranges skipped; no aliasing (unlike TD). |
| Unsorted `f_out` | Sort, warn, permute back (as TD `t_out`). |
| Non-uniform `f_out` | Binary-search ranges in `fd_bin_ranges`. |
| Neither `dt` nor `f_out` | `ValueError`, as TD. |
| `num_modes > 65535` | Stride loop over the mode grid dimension. |
| Retrograde / negative-frequency modes | Signed `F` ranges; no `abs()` hack. |
| Unpaired bins (bins whose negation is not a grid value, e.g. the default grid's `−N/2 · df` Nyquist bin for even `N`, or every bin of a one-sided `f_out`) | Every bin receives both terms: pass A's mirror write covers paired bins, and pass B fills unpaired bins on their own sub-grid. |

### 4.3 Legacy flags not carried over

`include_minus_m`, `separate_modes` → replaced by `summation_weights` selection
and `group_modes_by`. `mask_positive` → callers slice `out`.
`integrate_backwards` (already disabled in legacy) → dropped.

### 4.4 Legacy bugs intentionally not reproduced

Found by reading the legacy code (not by running it):

1. **Out-of-bounds mirror write.** In `make_generic_kerr_waveform_fd`, for bin
   `i = 0` (`−Nyquist`) the mirror index `zero_index + |zero_index − i|`
   equals `N`, one past the end of `waveform`. Python clamps `i` to
   `[0, N − 1]` but never the mirror index. Reached only by modes whose
   frequency range extends to `−Nyquist`. The new kernel bounds-checks the
   mirror index and drops off-grid contributions (§3.2).
2. **Off-by-one polarisation pairing for even `N`.** `fdinterp.py` forms
   `h̃+`/`h̃×` from `fd_sig + flip(fd_sig)`; `flip` pairs bin `j` with
   `N − 1 − j`, i.e. `f_j` with `−f_j − df` when `N` is even (exact only for
   odd `N`). The polarisation split is out of scope here; if it is added at
   the waveform layer it must pair `f` with `−f` explicitly.

## 5. Files touched

| File | Change |
|---|---|
| `src/few/summation/base.py` | Add `InterpolatedFDSummationBase`. |
| `src/few/summation/lmkn.py` | Extract shared `LMKNInterpolatedModeSumBase`; add `LMKNInterpolatedFDModeSum`. |
| `src/few/summation/fdinterp.py` | Delete. |
| `src/few/waveform/base.py` | Map `"fd"` to new class; update import/docstrings. |
| `src/few/cutils/interpolate.cu`, `interpolate.hh` | Add FD kernels; remove legacy FD kernels. |
| `src/few/cutils/pyinterp.pyx` | Add new wrappers; remove legacy wrapper. |
| `src/few/cutils/__init__.py` | Register new wrappers; drop legacy one. |
| `docs/source/user/sum.rst` | Document new class. |
| `src/few/tests/test_fd_summation.py` | New tests (§6). |

## 6. Testing

New `src/few/tests/test_fd_summation.py`, pytest function style as in
`test_waveform_model.py`, run in `few-env`. Fixtures use short
`GSFEccentricWaveform` trajectories. Tests are written before the
implementation.

1. **FD vs FFT of TD** — short eccentric inspiral, a few modes below Nyquist:
   compare FD against `dt · fftshift(fft(window · h_td))`. Mismatch below a
   threshold (initially `1e-3`, fixed once from a known-good run), over a band
   clear of window-edge effects. Single isolated modes first, then the full sum.
2. **Plus/conjugate placement** — with `group_modes_by="mode"`, an `m > 0`
   mode's plus row has its power at `f < 0` and its conjugate row at `f > 0`;
   the conjugate row equals `(−1)^(l+k) · (W−/W+) · conj` of the mirrored plus
   row.
3. **Grouping** — summed rows for `"mode"`, `"l"`, `"m"`, `"multipole"`
   reproduce the ungrouped output; `get_mode_group_dict` keys match TD.
4. **Custom grid** — `f_out` equal to a subset of the default grid gives the
   same values; unsorted `f_out` gives the same values after permutation and
   warns; a non-symmetric `f_out` (pass B) matches the symmetric path on shared
   bins.
5. **Flags** — `apply_harmonics=False`, `summation_weights` selection and
   `output_frame` scaling: FD/TD amplitude ratio independent of the flags.
6. **Root polish** — for a mode with a turnover, compare a few bins against a
   Python brute-force reference (dense `F(t)` sampling + bisection, then the
   SPA formula).
7. **Degenerate mode** — `m = k = n = 0` mode skipped with a warning; output
   unchanged. The shipped mode libraries contain no such mode, so this is
   tested by calling both kernels directly with synthetic `mode_inds`, and the
   warning through the Python helper that detects such modes.
8. **Errors** — missing `dt`/`f_out` raises `ValueError`; one smoke check for
   a wrong `out` shape.
9. **Backends** — CPU always; GPU parity vs CPU (`rtol ~ 1e-10`) skipped when
   no GPU backend is available, using the existing `tagged_test` / backend
   helpers.
10. **Regression** — existing TD tests pass after the `lmkn.py` base-class
    extraction; full suite run before each commit.
