import collections
import hashlib
import importlib
import os

# Unused keyword arguments are errors in the tests (as by default), so that misspelt options in
# FEW and in the tests themselves are caught even if a local config relaxes the option. Set
# before FEW reads its config.
os.environ.setdefault("FEW_UNUSED_KWARGS", "raise")

import numpy as np
import pytest

from few.core.exceptions import (
    FileDownloadException,
    FileManagerDisabledAccess,
    FileNotFoundLocally,
)

# Ensure that tests depending on unavailable files are skipped rather than erroring out
DATA_UNAVAILABLE = (
    FileManagerDisabledAccess,
    FileDownloadException,
    FileNotFoundLocally,
)

# Opt-in test groups: tests carrying one of these markers are skipped unless the matching
# ``--run-<marker>`` option is given.
OPT_IN_MARKERS = {
    "heavy": "expensive test (long runtime or large memory), not run by default",
}


def pytest_addoption(parser):
    for marker, description in OPT_IN_MARKERS.items():
        parser.addoption(
            f"--run-{marker}",
            action="store_true",
            default=False,
            help=f"Run the tests marked '{marker}' ({description}).",
        )
    parser.addoption(
        "--regenerate-references",
        action="store_true",
        default=False,
        help="Rewrite the reference data of the regression tests from the current output "
        "instead of comparing with it (the tests are then reported as skipped).",
    )
    parser.addoption(
        "--model",
        action="append",
        default=[],
        metavar="NAME",
        help="Run the model tests only for this model (repeatable). "
        "Names are those of the cases in tests/models/cases.py.",
    )


def _skip_if_data_unavailable():
    try:
        return (yield)
    except DATA_UNAVAILABLE as exc:
        pytest.skip(f"data file unavailable: {exc}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from _skip_if_data_unavailable())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _skip_if_data_unavailable())


def pytest_configure(config):
    for marker, description in OPT_IN_MARKERS.items():
        config.addinivalue_line(
            "markers", f"{marker}: {description}; enable with --run-{marker}"
        )
    config.addinivalue_line(
        "markers",
        "regression: compares the output with stored reference output (the tests in "
        "tests/regression); a failure means the results changed, which may or may not be "
        "intended",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # trylast: conftests below this one may add opt-in markers in their own hook
    for item in items:
        for marker in OPT_IN_MARKERS:
            if item.get_closest_marker(marker) and not config.getoption(
                f"run_{marker}"
            ):
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"{marker} test: enable with --run-{marker}"
                    )
                )


# ---------------------------------------------------------------------------------------------
# Sharing the flux splines of the grid trajectory models between tests
# ---------------------------------------------------------------------------------------------
#
# Building the tricubic flux splines of a Kerr trajectory model, and packing their coefficients
# for the compiled right-hand side, takes seconds per model and is the same work every time: it
# was ~70% of the run time of the suite. The fixture below makes every model built from the same
# grid data share one set of splines. The splines are keyed by a digest of their inputs, so a
# model built with different data or options (e.g. `downsample`) still gets its own.

SPLINE_MODEL_MODULES = (
    "few.trajectory.models.kerreccentric",
    "few.trajectory.models.kerrspherical",
)
# Splines kept at a time (least recently used are dropped). A KerrEccentric model has four,
# holding ~1.2 GB with their packed coefficients, so this bounds the memory held per process.
MAX_SHARED_SPLINES = 8


class _SharedSplines:
    """Cache of built splines and their packed coefficients, keyed by the spline inputs."""

    def __init__(self, max_splines):
        self.max_splines = max_splines
        self._splines = collections.OrderedDict()  # key -> spline
        self._packed = {}  # id(spline) -> packed data, for the splines held above
        self.builds = 0
        self.hits = 0

    @staticmethod
    def _digest(value):
        array = np.ascontiguousarray(value)
        digest = hashlib.blake2b(array.tobytes(), digest_size=16)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        return digest.hexdigest()

    def constructor(self, spline_class):
        def construct(*args, **kwargs):
            if kwargs:
                return spline_class(
                    *args, **kwargs
                )  # not a form the models use: do not cache
            key = (spline_class.__name__, *(self._digest(arg) for arg in args))
            spline = self._splines.get(key)
            if spline is None:
                self.builds += 1
                spline = self._splines[key] = spline_class(*args)
                while len(self._splines) > self.max_splines:
                    _, dropped = self._splines.popitem(last=False)
                    self._packed.pop(id(dropped), None)
            else:
                self.hits += 1
                self._splines.move_to_end(key)
            return spline

        return construct

    def packer(self, pack):
        def pack_shared(spline):
            packed = self._packed.get(id(spline))
            if packed is None:
                packed = pack(spline)
                # an id is only a safe key while the spline is alive, i.e. held above
                if any(held is spline for held in self._splines.values()):
                    self._packed[id(spline)] = packed
            return packed

        return pack_shared


@pytest.fixture(scope="session", autouse=True)
def shared_flux_splines():
    """Share the flux splines of the grid trajectory models between the tests of a session."""
    cache = _SharedSplines(MAX_SHARED_SPLINES)
    originals = []
    for name in SPLINE_MODEL_MODULES:
        module = importlib.import_module(name)
        for attribute, wrap in (
            ("TricubicSpline", cache.constructor),
            ("pack_tricubic_spline", cache.packer),
        ):
            original = getattr(module, attribute)
            originals.append((module, attribute, original))
            setattr(module, attribute, wrap(original))
    yield cache
    for module, attribute, original in originals:
        setattr(module, attribute, original)
