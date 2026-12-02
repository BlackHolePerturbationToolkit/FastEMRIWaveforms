import pytest

from few.core.exceptions import (
    FileDownloadException,
    FileManagerDisabledAccess,
    FileNotFoundLocally,
)

# Ensure that tests depending on unavailable files are skipped rather than erroring out
DATA_UNAVAILABLE = (FileManagerDisabledAccess, FileDownloadException, FileNotFoundLocally)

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
                    pytest.mark.skip(reason=f"{marker} test: enable with --run-{marker}")
                )
