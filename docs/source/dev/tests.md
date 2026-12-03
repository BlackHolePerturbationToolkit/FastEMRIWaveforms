# Testing

The test suite lives in the `tests/` directory of the repository, and is installed with FEW as
the `few.tests` package. It is organised by what the tests exercise:

- **Framework tests** (`tests/framework/`) cover the model-independent machinery: the ODE
  solver, spline interpolation, elliptic integrals, geodesics, spin-weighted spherical harmonics,
  events, mode summation, the trajectory and waveform interfaces, and the package core
  (configuration, logging, file management and backends). They run on minimal shim models
  (`tests/framework/shims.py`) rather than on the stock models, so they need no data files and
  cannot fail because of a fault in a particular model.
- **Model tests** (`tests/models/`) run one set of checks on every model of a module
  (trajectory, amplitude or waveform). They check that the output is consistent with the inputs,
  that the model is numerically self-consistent (e.g. forwards and backwards integration agree,
  the sampling rate does not change the signal, pickled models reproduce their results), and that
  it respects physical symmetries and invariances (e.g. mass scalings, phase offsets, equatorial
  reflection, reversal of the spin axis). `test_consistency.py` compares stock models with each
  other, and `tests/models/stock/` holds tests of behaviour specific to one stock model or
  family (e.g. its parameter domain).
- **Regression tests** (`tests/regression/`) compare the output of every stock model with stored
  reference output. A failure means that the results changed: they may now be wrong, or the
  change may be intended. They carry the `regression` marker, so `pytest -m "not regression"`
  leaves them out and `pytest -m regression` runs them alone.

## Running the test suite

From a source checkout, with FEW installed in the active environment:

```sh
pytest                                    # everything
pytest tests/framework                    # the framework tests
pytest tests/models                       # the model tests, for every model
pytest tests/models/test_trajectory.py    # the trajectory tests, for every trajectory model
pytest tests/models --model KerrEccentric0PAFluxPEX --model GSFEccentricWaveform
```

`--model` restricts the model tests to the named models, and can be repeated; the names are
those of the cases in `tests/models/cases.py` (an unknown name lists the known ones). The usual
`pytest` options apply, e.g. `-k` to select tests by name, `-x` to stop at the first failure, or
`--durations=20` to list the slowest tests.

The suite can be run in parallel with [pytest-xdist](https://pytest-xdist.readthedocs.io)
(`pip install pytest-xdist`), e.g. `pytest -n 4`, which is about three times quicker. On a GPU
each worker holds its own copy of the model data (over 5 GB for the Kerr amplitude grid), so
keep the number of workers small enough to fit in the GPU's memory.

To test an installed FEW, without a source checkout, run

```sh
python -m few.tests
```

which accepts the same options.

Tests that need a data file which cannot be obtained, or whose tag is disabled, are skipped, with
the reason shown in the summary at the end of the run. Tags are disabled with the
`FEW_DISABLED_TAGS` environment variable, or with `--disable TAG` (repeatable) when running
`python -m few.tests`. `--disable testfile` skips every test needing a downloaded file. The
backends tested are those FEW selects by default: set `FEW_ENABLED_BACKENDS` (see
[Configuration](../user/cfg.md)) to choose them, e.g. `FEW_ENABLED_BACKENDS="cpu" pytest`.

The model tests build each model once per test module, so running them for the large amplitude models needs a corresponding amount of memory.

### Heavy tests

Tests marked `heavy` are expensive (long runtime or large memory), and their code paths are
covered more cheaply by other tests. They are skipped, with the reason shown in the summary,
unless `--run-heavy` is given. To run only the heavy tests, use `pytest -m heavy --run-heavy`.

The continuous integration runs the default selection, on four workers, on every push and pull
request, to stay quick, and everything (`--run-heavy`) in a nightly scheduled run and in runs started by hand.
Whether a test is heavy is a matter of its cost alone, not of what it checks.

## Adding tests

### Testing a new model

To put a new model through the model tests, add a {class}`~few.tests.models.cases.ModelCase` for
it to the relevant list in `tests/models/cases.py` (`TRAJECTORY_CASES`, `AMPLITUDE_CASES` or
`WAVEFORM_CASES`):

```python
ModelCase(
    "MyKerrEccentricModel",
    partial(EvolveTrajectory, model=MyKerrEccentricModel),
    dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3, x=1.0),
    invalid_params=(dict(m1=1e6, m2=10.0, chi1=0.5, p=3.0, e=0.3, x=1.0),),
    mirror=_flip("chi1", "x"),
    tags=frozenset({"adiabatic"}),
)
```

`build` constructs the model (keyword arguments, such as `force_backend`, are passed on), and
`params` is a valid set of inputs away from the edges of the model's domain. Tests of symmetries
that not every model has only run if the case declares them: a `mirror` map for the reversal of
the spin axis, and `tags` for the others.

### Adding a model test

A generic model test is a test function in `tests/models/test_<module>.py` taking the case and
the model as fixtures:

| Fixture | Value |
| --- | --- |
| `trajectory_case`, `amplitude_case`, `waveform_case` | The {class}`~few.tests.models.cases.ModelCase` under test. |
| `trajectory`, `amplitude`, `waveform` | The model built from it, shared by the tests of a module. |

Each test is then run for every case of its module. The tests in `test_trajectory.py`,
`test_amplitude.py` and `test_waveform.py` also have module fixtures holding a baseline output
(e.g. `result`, `h`), which a new test can compare against.

A model test should only rely on what every model of the module provides. If it checks a property
not every model has, guard against this explicitly and skip if necessary:

```python
def test_equatorial_reflection(waveform, waveform_case, h):
    if "equatorial" not in waveform_case.tags:
        pytest.skip("not an equatorial model")
    ...
```

If a test is expensive, mark it `@pytest.mark.heavy`. If it is expensive for some cases only,
and the cheaper cases already exercise the same code, name it in the `heavy_tests` of those
cases instead: it is then heavy for those cases alone. Building a model can take seconds, so
prefer the module's model (e.g. `trajectory.model`) over building a new one, unless a fresh model
is what the test is about.

Waveform comparisons tighter than ~1e-6 must request `precision="double"` where the mode
summation offers it (the default sum is single precision): see `_double` in `test_waveform.py`.

Compare floating-point outputs with tolerances relative to their scale (e.g. that of the
accumulated phase, or the peak strain), and bring backend arrays to the host with
{func}`~few.tests.helpers.to_host` before comparing them.

Where a test compares with an independent result (a closed form, a limiting case, another
method), give its tolerance a reason (e.g. the order of the expansion compared against, or the
rounding of single precision) rather than tuning it until the test passes.

### Regression tests and their reference data

The regression tests in `tests/regression/test_reference_outputs.py` run for every case in
`tests/models/cases.py`, so a model added there is covered once its reference data exists. They
store a small sample of each model's output (the state along a trajectory at a few fixed
times, the amplitudes of a subset of modes, 64 samples of a short stretch of waveform) in
`tests/regression/data/`, as JSON text with one number per line. Keeping the sample small and
in text means that a regenerated reference shows in the diff of a pull request which values
moved, and by how much.

When a regression test fails, look at the difference it reports. If the change is not intended,
it is a bug. If it is (e.g. new model data, or a deliberate change of convention), regenerate the
reference data and commit it together with the change, saying in the commit message why the
output changed:

```sh
pytest tests/regression --regenerate-references                  # all references
pytest tests/regression --regenerate-references --model PN5      # those of one model
```

The tests are then reported as skipped, and the changed values show up in `git diff`. Do not regenerate reference data to make an unexplained failure go away.

The tolerances in `test_reference_outputs.py` allow for the differences between platforms and
backends, and are far tighter than any change to a model. To add a new comparison, compute the
arrays and pass them to {func}`~few.tests.regression.reference.compare_with_reference`.

### Adding a framework test

Framework tests are plain `pytest` test functions in `tests/framework/test_<area>.py`. Where
possible, check against an independent reference (a closed form, SciPy, or published values)
rather than against values FEW produced earlier. Tests that change FEW's global configuration
must run in a fresh interpreter, as `test_core.py` does.

**A framework test should not depend on a specific model.** If it needs a trajectory, amplitude or
waveform model to exercise the machinery, use the shims in `tests/framework/shims.py`
({class}`~few.tests.framework.shims.ShimInspiral` in its PEX, PEY and ELQ variants,
{class}`~few.tests.framework.shims.ShimAmplitude` and
{class}`~few.tests.framework.shims.ShimWaveform`). These are cheap analytic toy models, built on
the same base classes as the stock models but needing no data files. Otherwise, a fault in a
stock model, a change to its data, or a missing file would make a framework test fail although the
framework is fine. If the shims lack something a test needs (e.g. a new coordinate system or
constructor option), extend them rather than reaching for a stock model.

When fixing a bug, add a test that fails without the fix, with a docstring saying what it guards
against. Where it goes depends on where the bug is:

- in the framework: a framework test, using the shims;
- a property every model should have: a model test;
- specific to one stock model or family: a test in `tests/models/stock/`.

## API reference

### Model cases

```{eval-rst}
.. autoclass:: few.tests.models.cases.ModelCase
    :members:
```

```{eval-rst}
.. automodule:: few.tests.helpers
    :members:
```

### Shim models

```{eval-rst}
.. automodule:: few.tests.framework.shims
    :members:
    :show-inheritance:
```

### Model tests

```{eval-rst}
.. automodule:: few.tests.models.test_trajectory
    :members:
    :undoc-members:

.. automodule:: few.tests.models.test_amplitude
    :members:
    :undoc-members:

.. automodule:: few.tests.models.test_waveform
    :members:
    :undoc-members:

.. automodule:: few.tests.models.test_consistency
    :members:
    :undoc-members:
```

### Stock model tests

```{eval-rst}
.. automodule:: few.tests.models.stock.test_parameters
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_kerreccentric_caches
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_kerrspherical
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_gsfeccentric_options
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_pickling
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_sharing
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_metal_waveforms
    :members:
    :undoc-members:
```

### Regression tests

```{eval-rst}
.. automodule:: few.tests.regression.reference
    :members:

.. automodule:: few.tests.regression.test_reference_outputs
    :members:
    :undoc-members:
```

### Framework tests

```{eval-rst}
.. automodule:: few.tests.framework.test_odeint
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_events
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_interpolation
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_elliptic
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_geodesic
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_harmonics
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_trajectory_interface
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_trajectory_caches
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_resonance_events
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_mode_transforms
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_mode_dictionaries
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_fd_summation
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_waveform_interface
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_pickling
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_sharing_host_memory
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_metal_backend
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_core
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_package_layout
    :members:
    :undoc-members:
```
