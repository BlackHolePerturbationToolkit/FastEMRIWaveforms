# The regression tests run on the same model cases as the generic model tests: reuse their
# fixtures, and the hook that applies ``--model``.
from ..models.conftest import (  # noqa: F401
    amplitude,
    amplitude_case,
    built_trajectories,
    pytest_collection_modifyitems,
    trajectory,
    trajectory_case,
    waveform,
    waveform_case,
)
