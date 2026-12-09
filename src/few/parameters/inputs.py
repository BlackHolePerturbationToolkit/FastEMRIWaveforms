"""
Checks on the names of user-supplied inputs.

Each stage of a waveform (trajectory, amplitudes, harmonics, summation) reads the parameters it
needs from one shared dictionary and leaves the others alone. A misspelt or outdated name is
therefore not noticed by any stage: the parameter keeps its default value and the output is
silently wrong. The helpers below let the entry points reject names that no stage understands.
"""

import difflib
from collections.abc import Iterable, Mapping

from ..core.kwargs import report_ignored
from .angles import OBSERVER_ANGLES, SOURCE_ANGLES
from .masses import MASS_PARAMETERS_LABELS, MASS_RATIO_LABELS

COMMON_INPUT_NAMES: frozenset[str] = frozenset(
    (
        *MASS_PARAMETERS_LABELS,
        *MASS_RATIO_LABELS,
        *(parameter.name for parameter in SOURCE_ANGLES),
        *(parameter.name for parameter in OBSERVER_ANGLES),
        "distance",
    )
)
"""Names understood whatever the model: the mass parameters (given or derived), the viewing
angles of either frame, and the luminosity distance."""

RENAMED_INPUTS: dict[str, str] = {
    # parameters
    "a": "'chi1'",
    "p0": "'p'",
    "e0": "'e'",
    "x0": "'x'",
    "xI": "'x'",
    "xI0": "'x'",
    "Y0": "'Y'",
    "dist": "'distance' (in Gpc)",
    "Phi_phi0": "'Phi_phi'",
    "Phi_theta0": "'Phi_theta'",
    "Phi_r0": "'Phi_r'",
    "qS": "'delta' (= pi/2 - qS)",
    "phiS": "'alpha'",
    "qK": "'thetazS'",
    "phiK": "'phizS'",
    # keyword arguments
    "T": "'duration' (in seconds, not years), a keyword argument of the trajectory",
}
"""Names used by FEW v2, with what replaces them (as it is worded in error messages)."""


def describe_unknown_names(unknown: Iterable[str], known: Iterable[str]) -> str:
    """
    Describe the names of ``unknown``, each with a suggested replacement if there is one.

    Args:
        unknown: The names which were not recognised.
        known: The names which would have been.

    Returns:
        A string such as ``"'Phi_phi0' (now 'Phi_phi'), 'ecc'"``.
    """
    known = sorted(known)
    described = []
    for name in unknown:
        if name in RENAMED_INPUTS:
            described.append(f"{name!r} (now {RENAMED_INPUTS[name]})")
            continue
        close = difflib.get_close_matches(str(name), known, n=1, cutoff=0.8)
        described.append(
            f"{name!r} (did you mean {close[0]!r}?)" if close else f"{name!r}"
        )
    return ", ".join(described)


def check_input_names(inputs, known: Iterable[str], context: str) -> None:
    """
    Report the keys of ``inputs`` which are not in ``known``, and would therefore be ignored.

    What happens is decided by the ``unused_kwargs`` configuration option, as for unused keyword
    arguments (see :mod:`few.core.kwargs`): by default a :class:`ValueError` is raised.

    Args:
        inputs: The user-supplied parameters. Only mappings are checked: other containers
            (e.g. a :class:`~few.trajectory.result.TrajectoryResult`) are left alone.
        known: The names that are understood.
        context: What is being called, for the message (e.g. the name of the model).
    """
    if not isinstance(inputs, Mapping):
        return
    known = set(known)
    unknown = [name for name in inputs if name not in known]
    if not unknown:
        return
    described = describe_unknown_names(unknown, known)
    report_ignored(
        context,
        unknown,
        error=(
            f"{context} does not understand the input parameter(s) {described}. They would "
            f"be ignored: remove or rename them. The parameters understood are {sorted(known)}."
        ),
        warning=(
            f"{context} does not understand the input parameter(s) {described}, which are "
            "ignored. Remove or rename them."
        ),
        exception=ValueError,
    )
