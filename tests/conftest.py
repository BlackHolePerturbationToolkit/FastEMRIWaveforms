import pytest

from few.core.exceptions import FileDownloadException, FileManagerDisabledAccess

# A test needing a data file that is disabled (FEW_DISABLED_TAGS) or cannot be obtained is
# skipped rather than failed: it says nothing about the code under test.
DATA_UNAVAILABLE = (FileManagerDisabledAccess, FileDownloadException)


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
