"""Regression tests for memory held by backend selection (`few.cutils.BackendsManager`).

Backend selection happens once per process, while the first object that asks for a default
backend is being built. A backend that fails to load (e.g. CUDA on a CPU-only machine) is
recorded with its exception; that record must not keep the frames of the failed attempt alive,
or they pin whatever object was under construction at the time (for an amplitude model, ~10 GB).
"""

import subprocess
import sys
import textwrap


def _run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_first_object_to_select_a_backend_is_freed():
    out = _run(
        """
        import gc, weakref
        from few.core.modules import ParallelModuleBase

        class Probe(ParallelModuleBase):
            @classmethod
            def supported_backends(cls):
                return cls.GPU_RECOMMENDED()

        def build():
            return weakref.ref(Probe())

        ref = build()
        gc.collect()
        print("alive" if ref() is not None else "freed")
        """
    )
    assert out == "freed"


def test_unavailable_backend_reasons_hold_no_tracebacks():
    out = _run(
        """
        from few.cutils import BackendStatusUnavailable
        from few.core.globals import Globals, get_first_backend
        from few.core.modules import ParallelModuleBase

        get_first_backend(ParallelModuleBase.GPU_RECOMMENDED())
        registry = Globals().backends_manager._registry
        bad = []
        for name, status in registry.items():
            if isinstance(status, BackendStatusUnavailable):
                exc = status.reason
                while exc is not None:
                    if exc.__traceback__ is not None:
                        bad.append(f"{name}: {type(exc).__name__}")
                    exc = exc.__cause__ or exc.__context__
        print(bad)
        """
    )
    assert out == "[]"


def test_unavailable_backend_reasons_keep_their_traceback_as_text():
    if sys.version_info < (3, 11):
        import pytest

        pytest.skip("exception notes need Python 3.11+")
    # Try every backend, not just the first available one: on a GPU machine the first
    # choice loads, and only the backends that aren't installed are left to fail.
    out = _run(
        """
        from few.cutils import BackendStatusUnavailable
        from few.core.globals import Globals

        manager = Globals().backends_manager
        for name in manager.backend_list:
            manager.has_backend(name)
        reasons = [s.reason for s in manager._registry.values() if isinstance(s, BackendStatusUnavailable)]
        if not reasons:
            print("none unavailable")
        else:
            print(all(any("Traceback" in note for note in getattr(r, "__notes__", ())) for r in reasons))
        """
    )
    if out == "none unavailable":
        import pytest

        pytest.skip("every backend loaded, so there is no unavailable reason to inspect")
    assert out == "True"
