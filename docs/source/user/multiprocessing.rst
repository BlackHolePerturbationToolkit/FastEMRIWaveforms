.. _multiprocessing-label:

Multiprocessing
---------------

Generating one waveform on the CPU backend uses a single core, so many waveforms (e.g. for a
template bank or a population study) are best generated in parallel processes. The main cost to
manage is memory: a waveform model holds large, read-only data (the amplitude grid of
:class:`~few.waveform.models.GSFEccentricWaveform` takes several GB), which each process would
otherwise load for itself.

Sharing a model with worker processes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~few.core.sharing.export_model` serialises a model without its large arrays, and
:func:`~few.core.sharing.import_model` rebuilds it in another process, mapping those arrays from
the memory of the exporting process instead of loading them again. Host arrays (CPU and Metal
backends) are shared through POSIX shared memory, and device arrays (CUDA backends, Linux only)
through CUDA IPC.

Build and export the model once in the main process, and import it in each worker, e.g. in the
initializer of a :class:`multiprocessing.pool.Pool`:

.. code-block:: python

    import multiprocessing as mp

    import numpy as np

    from few.core.sharing import export_model, import_model
    from few.waveform import GSFEccentricWaveform

    _model = None


    def init_worker(data):
        global _model
        _model = import_model(data)


    def generate(p):
        generator = _model(
            dict(m1=1e6, m2=10.0, chi1=0.9, p=p, e=0.3, x=1.0, distance=1.0, theta=np.pi / 3),
            trajectory_kwargs=dict(duration=1e5),
        )
        return generator.get_polarisations(dt=10.0)


    if __name__ == "__main__":
        model = GSFEccentricWaveform()
        data = export_model(model)  # a few MB, whatever the size of the model data

        with mp.get_context("spawn").Pool(4, initializer=init_worker, initargs=(data,)) as pool:
            waveforms = pool.map(generate, np.linspace(10.0, 12.0, 16))

A few rules apply:

- Start workers with the ``spawn`` or ``forkserver`` method. A forked process must not use CUDA or
  Metal if its parent has already initialised them.
- Keep the exported model alive in the main process until every worker has imported it, and, on
  a CUDA backend, until the workers are done with it.
- Treat the shared arrays as read-only in the workers.
- On a CUDA backend, workers must use the same GPU as the exporting process.

Each worker still compiles or loads FEW's Numba kernels when it first uses them, so the first
waveform generated in a worker takes longer than the following ones. Keep workers alive across
tasks (as a pool does) rather than starting a process per waveform.

See :mod:`few.core.sharing` for the details of what is shared and what is copied.

Several models in one process
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Within a process, waveform models built with the same amplitude model, options and backend already
share one amplitude generator, through a process-wide cache (see the ``share_amplitude_generator``
option of :class:`~few.waveform.base.WaveformModelBase`). Building several such models, e.g. one
per thread driving the same GPU, therefore loads the amplitude data only once. Pass
``share_amplitude_generator=False`` to get a private copy, e.g. to modify it.

Pickling
~~~~~~~~

FEW models can also be pickled with the standard :mod:`pickle` module, e.g. by passing the model
itself to the workers. Modules holding large data, such as the amplitude models, trajectory
generators and flux interpolants, are pickled by their constructor arguments and rebuilt when
unpickled: each worker then reads the data files and holds its own copy of the data. Prefer
:func:`~few.core.sharing.export_model` for models with large data.

Both pickling and :func:`~few.core.sharing.export_model` need the waveform model class to be
importable by the workers. The classes returned by :func:`~few.waveform.models.construct_model`
are defined inside that function, and cannot be pickled: to use a custom model in worker
processes, subclass :class:`~few.waveform.base.WaveformModelBase` at module level instead (see
:class:`~few.waveform.models.GSFEccentricWaveform` for an example), or build the model in each
worker.
