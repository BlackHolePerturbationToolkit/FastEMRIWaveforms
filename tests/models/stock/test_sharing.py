"""A stock amplitude model handed to another process with `export_model` / `import_model`: its
grid data is mapped from shared memory, and it gives identical amplitudes there. (The mechanism
is tested on toy modules in `tests/framework/test_sharing_host_memory.py`.)"""

import numpy as np
import pytest

from few.core import sharing
from few.core.sharing import export_model, import_model

from ...helpers import in_spawned_process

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
    amplitudes, segments = in_spawned_process(_imported_amplitudes, data)
    assert segments > 0  # its data was mapped, not copied
    assert np.array_equal(amplitudes, expected)
