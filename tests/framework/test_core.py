"""The package core: configuration, logging, file management and backend selection.

Each test runs in a fresh interpreter, as FEW's globals are set up once per process.
"""

import os
import subprocess
import sys
import textwrap


def _run(code: str, **env) -> str:
    """Run `code` in a fresh interpreter and return the last line it prints."""
    environ = {k: v for k, v in os.environ.items() if not k.startswith("FEW_")}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**environ, **env},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


# --- configuration and logging ------------------------------------------------------------


def test_log_level_from_the_environment():
    out = _run(
        """
        import logging, few
        print(few.get_config().log_level == logging.DEBUG, few.get_logger().getEffectiveLevel() == logging.DEBUG)
        """,
        FEW_LOG_LEVEL="DEBUG",
    )
    assert out == "True True"


def test_setter_takes_precedence_over_the_environment():
    out = _run(
        """
        import logging, few
        few.get_config_setter().set_log_level("ERROR")
        print(few.get_config().log_level == logging.ERROR, few.get_logger().getEffectiveLevel() == logging.ERROR)
        """,
        FEW_LOG_LEVEL="DEBUG",
    )
    assert out == "True True"


def test_configuration_is_fixed_once_used():
    out = _run(
        """
        import few
        from few.core.globals import FewGlobalsInitializedTwice
        few.get_config()
        try:
            few.get_config_setter()
        except FewGlobalsInitializedTwice:
            few.get_config_setter(reset=True).set_log_level("WARNING")
            print(few.get_config().log_level)
        """
    )
    assert out == "30"


def test_globals_are_read_only():
    out = _run(
        """
        from few.core.globals import Globals, FewGlobalsReadOnly
        try:
            Globals().logger = None
        except FewGlobalsReadOnly:
            print("read-only")
        """
    )
    assert out == "read-only"


def test_invalid_configuration_value_is_rejected():
    result = subprocess.run(
        [sys.executable, "-c", "import few; few.get_config()"],
        capture_output=True,
        text=True,
        env={**os.environ, "FEW_FILE_INTEGRITY_CHECK": "sometimes"},
    )
    assert result.returncode != 0
    assert "FILE_INTEGRITY_CHECK" in result.stderr or "integrity" in result.stderr


# --- file manager -------------------------------------------------------------------------


def test_disabled_file_tags_block_access():
    out = _run(
        """
        import few
        from few.core.exceptions import FileManagerDisabledAccess
        try:
            few.get_file_manager().get_file("LPA.txt")
        except FileManagerDisabledAccess as e:
            print(e.disabled_tag, e.file_name)
        """,
        FEW_DISABLED_TAGS="testfile",
    )
    assert out == "testfile LPA.txt"


def test_unknown_file_is_reported():
    out = _run(
        """
        import few
        from few.core.exceptions import FileNotInRegistry
        try:
            few.get_file_manager().get_file("not_a_few_file.h5")
        except FileNotInRegistry:
            print("not in registry")
        """
    )
    assert out == "not in registry"


# --- backend selection --------------------------------------------------------------------


def test_cpu_backend_is_always_available():
    assert _run("import few; print(few.has_backend('cpu'))") == "True"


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

        pytest.skip(
            "every backend loaded, so there is no unavailable reason to inspect"
        )
    assert out == "True"
