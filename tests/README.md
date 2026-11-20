# FEW tests

```sh
pytest                                           # everything
pytest tests/framework                           # framework tests
pytest tests/models/test_trajectory.py           # trajectory tests, every trajectory model
pytest tests/models/test_waveform.py --model GSFEccentricWaveform   # one model (--model is repeatable)
python -m few.tests                              # an installed FEW (same options)
```

**Framework tests** (`framework/`) cover the model-independent machinery: the ODE solver, spline
interpolation, elliptic integrals, geodesics, harmonics, parameters and domains, events, mode
summation, the waveform interface, and the package core (config, logging, files, backends).

**Model tests** (`models/`) run the same checks on every model of a module: consistency of the
output with the inputs, numerical self-consistency (forwards/backwards integration, sampling,
pickling, RHS caching), and physical symmetries and invariances (mass scalings, phase offsets,
equatorial reflection, spin-axis reversal). `test_consistency.py` compares stock models with
each other.

To put a new model through the model tests, add a `ModelCase` for it in `models/cases.py`.
Symmetry tests run when the case declares them (`mirror`, `tags`).

Tests needing a data file that is disabled (`FEW_DISABLED_TAGS`, `--disable TAG`) or cannot be
obtained are skipped, with the reason shown in the summary.
