import pytest

from .cases import CASES

CASE_FIXTURES = {f"{kind}_case": cases for kind, cases in CASES.items()}


# The cases are parameters of module-scoped fixtures (rather than parametrized from
# pytest_generate_tests) so that pytest groups the tests of each case together, and builds each
# model once per module even for tests carrying further parameters of their own.


@pytest.fixture(scope="module", params=CASES["trajectory"], ids=repr)
def trajectory_case(request):
    return request.param


@pytest.fixture(scope="module", params=CASES["amplitude"], ids=repr)
def amplitude_case(request):
    return request.param


@pytest.fixture(scope="module", params=CASES["waveform"], ids=repr)
def waveform_case(request):
    return request.param


def pytest_configure(config):
    unknown = set(config.getoption("model")) - {
        c.name for cases in CASES.values() for c in cases
    }
    if unknown:
        known = ", ".join(c.name for cases in CASES.values() for c in cases)
        raise pytest.UsageError(
            f"Unknown --model {', '.join(sorted(unknown))}. Known models: {known}"
        )


def _case(item):
    params = getattr(item, "callspec", None)
    for fixture in CASE_FIXTURES:
        if params and fixture in params.params:
            return params.params[fixture]
    return None


def pytest_collection_modifyitems(config, items):
    # runs before the root conftest's hook (trylast), which skips the heavy tests
    for item in items:
        case = _case(item)
        if case is not None and item.originalname in case.heavy_tests:
            item.add_marker(pytest.mark.heavy)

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


@pytest.fixture(scope="session")
def built_trajectories():
    """Trajectory generators by case name, built on first use and shared by every test module:
    trajectory models are small, but some take seconds to build."""
    built = {}
    cases = {case.name: case for case in CASES["trajectory"]}

    def get(name):
        if name not in built:
            built[name] = cases[name].build()
        return built[name]

    return get


@pytest.fixture(scope="module")
def trajectory(trajectory_case, built_trajectories):
    return built_trajectories(trajectory_case.name)


@pytest.fixture(scope="module")
def amplitude(amplitude_case):
    return amplitude_case.build()


@pytest.fixture(scope="module")
def waveform(waveform_case):
    return waveform_case.build()
