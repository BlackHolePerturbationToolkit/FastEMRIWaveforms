import pytest

from .cases import CASES

CASE_FIXTURES = {f"{kind}_case": cases for kind, cases in CASES.items()}


def pytest_generate_tests(metafunc):
    for fixture, cases in CASE_FIXTURES.items():
        if fixture in metafunc.fixturenames:
            metafunc.parametrize(fixture, cases, ids=repr, scope="module")


def pytest_configure(config):
    unknown = set(config.getoption("model")) - {
        c.name for cases in CASES.values() for c in cases
    }
    if unknown:
        known = ", ".join(c.name for cases in CASES.values() for c in cases)
        raise pytest.UsageError(
            f"Unknown --model {', '.join(sorted(unknown))}. Known models: {known}"
        )


def pytest_collection_modifyitems(config, items):
    selected = set(config.getoption("model"))
    if not selected:
        return

    def deselect(item):
        params = getattr(item, "callspec", None)
        cases = [
            params.params[f] for f in CASE_FIXTURES if params and f in params.params
        ]
        return bool(cases) and cases[0].name not in selected

    deselected = [item for item in items if deselect(item)]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if not deselect(item)]


@pytest.fixture(scope="module")
def trajectory(trajectory_case):
    return trajectory_case.build()


@pytest.fixture(scope="module")
def amplitude(amplitude_case):
    return amplitude_case.build()


@pytest.fixture(scope="module")
def waveform(waveform_case):
    return waveform_case.build()
