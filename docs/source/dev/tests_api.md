# Test Suite Reference

This page documents the helpers and the modules of the test suite, described in [Testing](tests.md).

## Model cases

```{eval-rst}
.. autoclass:: few.tests.models.cases.ModelCase
    :members:
```

```{eval-rst}
.. automodule:: few.tests.helpers
    :members:
```

## Shim models

```{eval-rst}
.. automodule:: few.tests.framework.shims
    :members:
    :show-inheritance:
```

## Model tests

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

## Stock model tests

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

.. automodule:: few.tests.models.stock.test_boyer_lindquist_orbit
    :members:
    :undoc-members:

.. automodule:: few.tests.models.stock.test_compiled_step_loop
    :members:
    :undoc-members:
```

## Regression tests

```{eval-rst}
.. automodule:: few.tests.regression.reference
    :members:

.. automodule:: few.tests.regression.test_reference_outputs
    :members:
    :undoc-members:
```

## Framework tests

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

.. automodule:: few.tests.framework.test_angle_conversions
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

.. automodule:: few.tests.framework.test_file_registries
    :members:
    :undoc-members:

.. automodule:: few.tests.framework.test_file_downloads
    :members:
    :undoc-members:
```
