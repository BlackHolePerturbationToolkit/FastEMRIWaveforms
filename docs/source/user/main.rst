
.. _waveform-label:

Waveform Models
---------------

.. automodule:: few.waveform

Generating a waveform takes two steps. First, we instantiate the waveform model, which
loads in data and sets up a specific backend.
Then, calling the model with a dictionary of source parameters integrates the
trajectory, computes mode amplitudes and returns a :class:`~few.waveform.base.WaveformGenerator`
holding these intermediate results. The waveform itself is computed by the methods of the generator:

.. code-block:: python

    import numpy as np
    from few.waveform import GSFEccentricWaveform

    # 1. Build the model (once)
    waveform_model = GSFEccentricWaveform()

    # 2. Compute the trajectory and mode amplitudes of a given source
    generator = waveform_model(
        dict(m1=1e6, m2=10.0, chi1=0.9, p=12.0, e=0.3, x=1.0,
             distance=1.0, theta=np.pi / 3),
        output_domain="td",
        trajectory_kwargs=dict(duration=1e6),  # seconds
    )

    # 3. Sum the modes into the waveform
    h = generator.get_polarisations(dt=10.0)  # h_plus - i h_cross

See the :doc:`waveform tutorial <../tutorial/Basic/Waveforms/generating_a_waveform>` for a
complete walk-through.

Generic Waveform Construction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Waveform models pair a trajectory model (:mod:`few.trajectory.models`) with an amplitude
model (:mod:`few.amplitude.models`). :func:`~few.waveform.models.construct_model` builds a
waveform model class from any such pair, and :func:`~few.waveform.models.get_model` returns the
default model matching a physical prescription.

.. autofunction:: few.waveform.models.construct_model

.. autofunction:: few.waveform.models.construct_aak_model

.. autofunction:: few.waveform.models.get_model

Waveform Model Base Class
^^^^^^^^^^^^^^^^^^^^^^^^^

All waveform models derive from :class:`~few.waveform.base.WaveformModelBase`. Subclass it
directly to customise the summation, mode generator or the harmonic content of a model.

.. autoclass:: few.waveform.base.WaveformModelBase
    :members:
    :show-inheritance:

Waveform Generator
^^^^^^^^^^^^^^^^^^

.. autoclass:: few.waveform.base.WaveformGenerator
    :members:
    :show-inheritance:

Prebuilt Waveform Models
~~~~~~~~~~~~~~~~~~~~~~~~

The prebuilt models are importable from :mod:`few.waveform`. Their constructor and call
arguments are those of :class:`~few.waveform.base.WaveformModelBase`.

Kerr Eccentric Equatorial Self-Force Waveform
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
This is the same model as `FastKerrEccentricEquatorialFlux` in previous versions of `few`.

.. autoclass:: few.waveform.models.GSFEccentricWaveform
    :members:
    :show-inheritance:

Quasi-Circular First Post-Adiabatic Waveform (1PAT1R)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
This is the same model as `Circ1PAT1R` in previous versions of `few`.

.. autoclass:: few.waveform.models.GSFCircular1PAT1RWaveform
    :members:
    :show-inheritance:

Generic Kerr AAK with 5PN Trajectory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: few.waveform.models.Pn5AAKWaveform
    :members:
    :show-inheritance:
