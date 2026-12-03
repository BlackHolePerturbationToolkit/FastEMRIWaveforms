"""Run the test suite of an installed FEW: ``python -m few.tests [--disable TAG] [pytest options]``.

``--disable TAG`` (repeatable) disables the data files with that tag; tests needing them are
skipped.
"""

import argparse
import os
import pathlib
import sys

import pytest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--disable", action="append", default=[])
    options, pytest_args = parser.parse_known_args()
    if options.disable:
        tags = os.environ.get("FEW_DISABLED_TAGS", "").split(";") + options.disable
        os.environ["FEW_DISABLED_TAGS"] = ";".join(tag for tag in tags if tag)
    sys.exit(pytest.main([str(pathlib.Path(__file__).parent), "-ra", *pytest_args]))
