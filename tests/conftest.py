import pytest

from few.core.exceptions import (
    FileDownloadException,
    FileManagerDisabledAccess,
    FileNotFoundLocally,
)

# Ensure that tests depending on unavailable files are skipped rather than erroring out
DATA_UNAVAILABLE = (FileManagerDisabledAccess, FileDownloadException, FileNotFoundLocally)


def pytest_addoption(parser):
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
