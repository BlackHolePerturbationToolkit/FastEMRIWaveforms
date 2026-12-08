
.. _utilities-label:

Utilities
----------

The ``few.utils`` package holds tools for working with the waveforms produced by FEW. Its other modules are
deprecated aliases kept for backwards compatibility, whose contents have moved to ``few.core``,
``few.numerics``, ``few.parameters`` and ``few.constants``.

Frequency Domain Utilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.utils.fdutils
    :show-inheritance:
    :members:
    :inherited-members:

Analysis and Other Tools
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.utils.analysis
    :members:
    :show-inheritance:
    :inherited-members:

Constants
~~~~~~~~~

.. automodule:: few.constants
    :members:

Numerical Tools
----------------

.. automodule:: few.numerics

Elliptic integrals (Legendre and Carlson symmetric forms)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.numerics.elliptic
    :members:
    :show-inheritance:
    :inherited-members:

Spin-weighted spherical harmonics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.numerics.harmonics
    :members:
    :show-inheritance:

Root finders
~~~~~~~~~~~~~

.. automodule:: few.numerics.roots
    :members:
    :private-members: _solveCubic, _brentq_jit

Floating-point tolerances
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.numerics.tolerance
    :members:

Array helpers
~~~~~~~~~~~~~~

.. automodule:: few.numerics.arrays
    :members:

Spline evaluation kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: few.numerics.splines
    :members:

Stacked cubic splines
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: few.interpolate.piecewise.StackedCubicSplineInterpolant
    :members:
    :show-inheritance:
