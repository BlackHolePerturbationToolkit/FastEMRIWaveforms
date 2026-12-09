"""Stored reference output for the regression tests.

A regression test computes some arrays and hands them to :func:`compare_with_reference`, which
compares them with the arrays stored under the same name in ``tests/regression/data``. The
reference data was produced by an earlier version of the code, so a failure says that the output
changed, not that it is wrong: if the change is intended, regenerate the data with

    pytest tests/regression --regenerate-references

and commit it, saying in the commit message why the output changed.

The data is kept small (tens of numbers per reference) and stored as JSON text with one number
per line, so that a regenerated reference shows in a diff which values moved and by how much.
Floats are written with the shortest representation that reads back exactly.
"""

import json
import pathlib
import platform
from typing import Optional

import numpy as np
import pytest

import few

from ..helpers import to_host

DATA = pathlib.Path(__file__).parent / "data"
"""Directory of the reference data: one ``.json`` file per reference."""


def _origin() -> str:
    return f"few {few.__version__} on {platform.system()} {platform.machine()}"


def _encode(array: np.ndarray) -> dict:
    """An array as JSON-serialisable lists: its shape, kind and flattened values (the real and
    imaginary parts separately for complex arrays)."""
    flat = array.ravel()
    if np.iscomplexobj(array):
        values = dict(real=flat.real.tolist(), imag=flat.imag.tolist())
        kind = "complex"
    elif np.issubdtype(array.dtype, np.integer):
        values = dict(values=flat.tolist())
        kind = "int"
    else:
        values = dict(values=flat.astype(np.float64).tolist())
        kind = "float"
    return dict(shape=list(array.shape), kind=kind, **values)


def _decode(entry: dict) -> np.ndarray:
    if entry["kind"] == "complex":
        flat = np.array(entry["real"], dtype=np.float64) + 1j * np.array(
            entry["imag"], dtype=np.float64
        )
    else:
        dtype = np.int64 if entry["kind"] == "int" else np.float64
        flat = np.array(entry["values"], dtype=dtype)
    return flat.reshape(entry["shape"])


def _load(path: pathlib.Path) -> tuple[str, dict]:
    with open(path, "rt", encoding="utf-8") as file:
        stored = json.load(file)
    return stored["generated_with"], {
        label: _decode(entry) for label, entry in stored["arrays"].items()
    }


def stored_reference(request, name: str) -> Optional[dict]:
    """The arrays stored as reference `name`, or None if there are none or they are being
    regenerated. For tests whose sample depends on the reference (e.g. which bins of a sparse
    signal were stored)."""
    path = DATA / f"{name}.json"
    if request.config.getoption("regenerate_references") or not path.exists():
        return None
    return _load(path)[1]


def max_relative_difference(actual: np.ndarray, expected: np.ndarray) -> float:
    """Largest difference between two arrays, relative to the largest reference value."""
    if expected.size == 0:
        return 0.0
    scale = np.max(np.abs(expected))
    difference = np.max(np.abs(actual - expected))
    return float(difference / scale) if scale > 0 else float(difference)


def compare_with_reference(request, name: str, arrays: dict, rtol: float) -> None:
    """Compare `arrays` with the reference stored as `name`, or store them as the new reference
    if ``--regenerate-references`` was given.

    Args:
        request: The test's ``request`` fixture.
        name: Name of the reference (the file is ``data/<name>.json``).
        arrays: The arrays to compare, by label. Keep them small: they are stored as text.
        rtol: Largest difference allowed in any array, relative to its largest reference value.
    """
    path = DATA / f"{name}.json"
    arrays = {label: np.asarray(to_host(array)) for label, array in arrays.items()}

    if request.config.getoption("regenerate_references"):
        DATA.mkdir(exist_ok=True)
        content = dict(
            generated_with=_origin(),
            arrays={label: _encode(array) for label, array in arrays.items()},
        )
        with open(path, "wt", encoding="utf-8") as file:
            json.dump(content, file, indent=1)
            file.write("\n")
        pytest.skip(f"reference {path.name} regenerated")

    if not path.exists():
        pytest.fail(
            f"There is no reference data {path.name}. Generate it with "
            "`pytest tests/regression --regenerate-references` and commit it.",
            pytrace=False,
        )

    origin, expected = _load(path)

    problems = []
    worst = 0.0
    if set(arrays) != set(expected):
        problems.append(
            f"arrays {sorted(arrays)} do not match the stored {sorted(expected)}"
        )
    for label in sorted(set(arrays) & set(expected)):
        actual, reference = arrays[label], expected[label]
        if actual.shape != reference.shape:
            problems.append(
                f"`{label}` has shape {actual.shape}, reference {reference.shape}"
            )
            continue
        difference = max_relative_difference(actual, reference)
        worst = max(worst, difference)
        if not difference <= rtol:  # also catches NaN
            problems.append(
                f"`{label}` differs by {difference:.1e} relative to its largest value "
                f"(tolerance {rtol:.0e})"
            )
    # recorded in the JUnit report, to see how close a passing test is to its tolerance
    request.node.user_properties.append(("max_relative_difference", worst))

    if problems:
        pytest.fail(
            f"Output differs from the reference {path.name} (generated with {origin}):\n  - "
            + "\n  - ".join(problems)
            + "\nThis means the results changed, not necessarily that they are wrong. If the "
            "change is intended, regenerate the reference with "
            "`pytest tests/regression --regenerate-references` and commit it, saying why the "
            "output changed.",
            pytrace=False,
        )
