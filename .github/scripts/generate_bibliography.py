#!/usr/bin/env python3
"""Generate PAPERS.bib from CITATION.cff.

CITATION.cff is the authoritative source of FEW citation metadata. PAPERS.bib is a
generated convenience file and must not be edited by hand.

Usage::

    python .github/scripts/generate_bibliography.py          # rewrite PAPERS.bib
    python .github/scripts/generate_bibliography.py --check  # fail if out of date

The script does not require FEW to be built or installed: it loads
``few.core.citations`` directly from ``src/`` without running ``few/__init__.py``
(which would import the compiled backends). Only ``pydantic``, ``jsonschema`` and
``pyyaml`` are needed.
"""

import argparse
import difflib
import importlib
import pathlib
import sys
import types

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src" / "few"
CITATION_FILE = REPOSITORY_ROOT / "CITATION.cff"
OUTPUT_FILE = REPOSITORY_ROOT / "PAPERS.bib"

HEADER = """\
% ---------------------------------------------------------------------------
% The following BibTeX entries are for the software and papers related to the
% development of the FEW project, and are provided for convenience. Please cite
% these works if you use FEW in your work. Alternatively, run
%
%     few_citations <few.module.ClassName>
%
% to obtain the citations related to the elements of FEW you have used.
%
% This file is generated automatically from CITATION.cff. Do not edit it by
% hand: edit CITATION.cff and run
%
%     python .github/scripts/generate_bibliography.py
% ---------------------------------------------------------------------------

"""


def _load_citations_module() -> types.ModuleType:
    """Import few.core.citations from src/ without executing the few package init."""
    for name, path in (("few", SOURCE_ROOT), ("few.core", SOURCE_ROOT / "core")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    return importlib.import_module("few.core.citations")


def render() -> str:
    citations = _load_citations_module()
    citations.Citable.registry = citations.build_citation_registry(CITATION_FILE)
    return HEADER + citations.Citable.all_citations().strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write anything; exit with an error if PAPERS.bib is out of date.",
    )
    args = parser.parse_args()

    expected = render()
    current = OUTPUT_FILE.read_text(encoding="utf-8") if OUTPUT_FILE.exists() else ""

    if not args.check:
        OUTPUT_FILE.write_text(expected, encoding="utf-8")
        print(f"Wrote {OUTPUT_FILE.relative_to(REPOSITORY_ROOT)}")  # noqa: T201
        return 0

    if current == expected:
        print("PAPERS.bib is up to date with CITATION.cff.")  # noqa: T201
        return 0

    sys.stdout.writelines(
        difflib.unified_diff(
            current.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            fromfile="PAPERS.bib (committed)",
            tofile="PAPERS.bib (generated from CITATION.cff)",
        )
    )
    print(  # noqa: T201
        "\nPAPERS.bib is out of date with CITATION.cff. Run\n\n"
        "    python .github/scripts/generate_bibliography.py\n\n"
        "and commit the result."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
