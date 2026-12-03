"""
Tests for handing models to other processes with `export_model` / `import_model` when their
data is in host memory (the CPU and Metal backends): the large arrays of shareable modules are
mapped from POSIX shared memory by the importing process instead of being copied or reloaded.
"""

import gc
import multiprocessing as mp
import os

import numpy as np
import pytest

from few.core import sharing
from few.core.modules import PicklesByReconstruction
from few.core.sharing import export_model, import_model

MIN_BYTES = 1 << 10


class _Shareable(PicklesByReconstruction):
    """Stands in for a module that is read-only once built. (Deriving from a FEW class is what
    makes the export search look inside it.)"""

    shareable = True

    def __init__(self):
        rng = np.random.default_rng(0)
        self.coeff = rng.normal(size=(8, 16, 32))
        self.coeff_flatten = self.coeff.reshape(-1)  # a view, as in the spline evaluators
        self.fortran = np.asfortranarray(rng.normal(size=(16, 64)))
        self.strided = self.coeff[::2, :, ::4]
        self.small = np.arange(4.0)  # below the size threshold: copied
        self.work = _Private()


class _Private(PicklesByReconstruction):
    """Stands in for a module that writes to its arrays."""

    shareable = False

    def __init__(self):
        self.buffer = np.zeros(4096)


def _in_spawned_process(function, *args):
    with mp.get_context("spawn").Pool(1) as pool:
        return pool.apply(function, args)


def _inspect(data):
    model = import_model(data)
    return dict(
        pid=os.getpid(),
        coeff=model.coeff.copy(),
        fortran=model.fortran.copy(),
        strided=model.strided.copy(),
        small=model.small.copy(),
        aliased=bool(np.shares_memory(model.coeff, model.coeff_flatten)),
        strided_aliased=bool(np.shares_memory(model.coeff, model.strided)),
        fortran_layout=bool(model.fortran.flags.f_contiguous),
        shared_read_only=not (
            model.coeff.flags.writeable
            or model.coeff_flatten.flags.writeable
            or model.fortran.flags.writeable
        ),
        private_writeable=bool(model.small.flags.writeable and model.work.buffer.flags.writeable),
        segments=len(sharing._attached_segments),
    )


def _segment_exists(name):
    try:
        segment = sharing._attach_segment(name)
    except FileNotFoundError:
        return False
    segment.close()
    return True


def _exported_names():
    return {entry[0].name for entry in sharing._exported_segments.values()}


def test_host_arrays_are_mapped_by_the_importing_process():
    model = _Shareable()
    before = _exported_names()
    seen = _in_spawned_process(_inspect, export_model(model, min_bytes=MIN_BYTES))

    assert seen["pid"] != os.getpid()
    assert np.array_equal(seen["coeff"], model.coeff)
    assert np.array_equal(seen["fortran"], model.fortran)
    assert np.array_equal(seen["strided"], model.strided)
    assert np.array_equal(seen["small"], model.small)
    # views of one array still alias it, and the memory layout is kept
    assert seen["aliased"] and seen["strided_aliased"] and seen["fortran_layout"]
    assert seen["shared_read_only"]
    assert seen["private_writeable"]
    # one segment per owning array: `coeff` (with its views) and `fortran`
    assert seen["segments"] == 2
    assert len(_exported_names() - before) == 2


def test_segments_are_reused_and_freed_with_the_arrays():
    model = _Shareable()
    before = _exported_names()
    export_model(model, min_bytes=MIN_BYTES)
    names = _exported_names() - before
    export_model(model, min_bytes=MIN_BYTES)
    assert _exported_names() - before == names  # nothing is copied again

    assert all(_segment_exists(name) for name in names)
    del model
    gc.collect()
    assert not (_exported_names() & names)
    assert not any(_segment_exists(name) for name in names)


def test_exporter_switches_to_the_shared_copy():
    """After an export the exporting process holds the data once: its model views the shared
    memory, and the arrays it was built with are freed."""
    import weakref

    model = _Shareable()
    expected = model.coeff.copy()
    original = weakref.ref(model.coeff)
    was_writeable = model.coeff.flags.writeable
    before = _exported_names()
    data = export_model(model, min_bytes=MIN_BYTES)

    gc.collect()
    assert original() is None
    assert np.array_equal(model.coeff, expected)
    assert np.shares_memory(model.coeff, model.coeff_flatten)
    assert np.shares_memory(model.coeff, model.strided)
    assert model.fortran.flags.f_contiguous
    assert model.coeff.flags.writeable == was_writeable
    # the model now keeps the segments alive, and a later export reuses them
    names = _exported_names() - before
    assert len(names) == 2 and all(_segment_exists(name) for name in names)
    assert export_model(model, min_bytes=MIN_BYTES) == data
    assert _exported_names() - before == names
    seen = _in_spawned_process(_inspect, data)
    assert np.array_equal(seen["coeff"], expected) and seen["aliased"]


def test_exporter_can_keep_its_own_arrays():
    model = _Shareable()
    coeff, flat = model.coeff, model.coeff_flatten
    data = export_model(model, min_bytes=MIN_BYTES, move_host_arrays=False)
    assert model.coeff is coeff and model.coeff_flatten is flat
    seen = _in_spawned_process(_inspect, data)
    assert np.array_equal(seen["coeff"], coeff)
    # a later export may still switch the model over, reusing the shared copy
    before = _exported_names()
    export_model(model, min_bytes=MIN_BYTES)
    assert model.coeff is not coeff and np.array_equal(model.coeff, coeff)
    assert _exported_names() == before


def test_import_in_the_exporting_process_is_refused():
    with pytest.raises(ValueError, match="another process"):
        import_model(export_model(_Shareable(), min_bytes=MIN_BYTES))


def test_import_after_the_exporter_released_the_data_is_reported():
    model = _Shareable()
    data = export_model(model, min_bytes=MIN_BYTES)
    del model
    gc.collect()
    with pytest.raises(RuntimeError, match="keep the model alive"):
        _in_spawned_process(_inspect, data)


def test_arrays_of_unflagged_objects_are_copied():
    data = export_model(dict(values=np.arange(4096.0)), min_bytes=MIN_BYTES)
    restored = import_model(data)  # nothing is shared, so this is an ordinary pickle
    assert restored["values"].flags.writeable


def test_attaching_does_not_take_ownership_of_a_segment():
    """An importing process exiting must leave the segment in place for the others."""
    model = _Shareable()
    data = export_model(model, min_bytes=MIN_BYTES)
    _in_spawned_process(_inspect, data)
    _in_spawned_process(_inspect, data)  # the first worker has exited by now
    names = _exported_names()
    assert names and all(_segment_exists(name) for name in names)


# ---------------------------------------------------------------------------------------
# a real amplitude model
# ---------------------------------------------------------------------------------------

POINTS = dict(p=np.linspace(9, 12, 6), e=np.full(6, 0.2))


def _amplitudes(model):
    result = model.get_amplitudes_from_model_parameters(
        dict(POINTS), require_mass_distance_amplitude_scaling=False
    )
    return np.asarray(result.amplitudes)


def _imported_amplitudes(data):
    model = import_model(data)
    return _amplitudes(model), len(sharing._attached_segments)


def _host_backends():
    from few.core.globals import get_backend

    names = ["cpu"]
    try:
        get_backend("metal")
    except Exception:
        pass
    else:
        names.append("metal")
    return names


@pytest.mark.parametrize("backend", _host_backends())
def test_exported_amplitude_model_gives_identical_amplitudes(backend):
    from few.amplitude.models.schwarzeccentric import SchwarzEccentricInterpAmplitude

    model = SchwarzEccentricInterpAmplitude(force_backend=backend)
    expected = _amplitudes(model)
    data = export_model(model, min_bytes=1 << 16)
    amplitudes, segments = _in_spawned_process(_imported_amplitudes, data)
    assert segments > 0  # its data was mapped, not copied
    assert np.array_equal(amplitudes, expected)
