"""Tests for the package layout: `few.utils` stays a leaf, and the deprecated paths still work."""

import ast
import importlib
import pathlib
import sys
import warnings

import pytest

import few

FEW_ROOT = pathlib.Path(few.__file__).parent


def _resolve(node: ast.ImportFrom, module_name: str, is_package: bool) -> str:
    if node.level == 0:
        return node.module or ""
    base = module_name.split(".")
    if not is_package:
        base = base[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def _few_imports(path: pathlib.Path):
    rel = path.relative_to(FEW_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    module_name = ".".join(parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            target = _resolve(node, module_name, is_package)
            yield target
            yield from (f"{target}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_utils_is_a_leaf():
    """Nothing outside few.utils may import from it: it only holds user-facing helpers."""
    offenders = []
    for path in FEW_ROOT.rglob("*.py"):
        # the deprecated shims live in utils/ and files/; few/__init__.py only exposes the namespace
        if {"utils", "tests", "files"} & set(path.relative_to(FEW_ROOT).parts[:1]):
            continue
        if path == FEW_ROOT / "__init__.py":
            continue
        for target in _few_imports(path):
            if target == "few.utils" or target.startswith("few.utils."):
                offenders.append(f"{path.relative_to(FEW_ROOT)} imports {target}")
    assert not offenders, "\n".join(sorted(set(offenders)))


MOVED_MODULES = {
    "few.utils.config": "few.core.config",
    "few.utils.globals": "few.core.globals",
    "few.utils.exceptions": "few.core.exceptions",
    "few.utils.citations": "few.core.citations",
    "few.utils.baseclasses": "few.core.modules",
    "few.utils.numba": "few.core.jit",
    "few.utils.constants": "few.constants",
    "few.utils.elliptic": "few.numerics.elliptic",
    "few.utils.harmonic": "few.numerics.harmonics",
    "few.utils.multispline_wrappers": "few.numerics.splines",
    "few.utils.frame": "few.parameters.frame",
    "few.files": "few.core.files",
    "few.files.manager": "few.core.files.manager",
    "few.files.registry": "few.core.files.registry",
}


def _fresh_import(name: str):
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    # a submodule alias is installed by its parent package shim
    parent = name.rsplit(".", 1)[0]
    if parent in MOVED_MODULES and parent != name:
        sys.modules.pop(parent, None)
    return importlib.import_module(name)


@pytest.mark.parametrize("old, new", MOVED_MODULES.items())
def test_moved_module_alias(old, new):
    """The old import path warns and resolves to the very same module object (shared state)."""
    with pytest.warns(DeprecationWarning, match="deprecated"):
        module = _fresh_import(old)
    assert module is importlib.import_module(new)


@pytest.mark.parametrize(
    "old, name, new",
    [
        ("few.utils.utility", "get_mismatch", "few.utils.analysis"),
        ("few.utils.utility", "get_overlap", "few.utils.analysis"),
        ("few.utils.utility", "parameter_getter", "few.parameters.containers"),
        ("few.utils.utility", "dataclass_to_dict", "few.parameters.containers"),
        ("few.utils.utility", "unique_rows", "few.numerics.arrays"),
        ("few.utils.utility", "_brentq_jit", "few.numerics.roots"),
        ("few.utils.utility", "_solveCubic", "few.numerics.roots"),
        ("few.utils.utility", "pointer_adjust", "few.cutils.wrappers"),
        (
            "few.utils.inputs",
            "populate_dict_with_mass_parameters",
            "few.parameters.masses",
        ),
        ("few.utils.inputs", "to_SSB_frame", "few.parameters.angles"),
        ("few.utils.inputs", "polarisation_angle", "few.parameters.angles"),
    ],
)
def test_split_module_reexports(old, name, new):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        module = _fresh_import(old)
    assert getattr(module, name) is getattr(importlib.import_module(new), name)


def test_few_files_attribute_warns():
    # importing few.files (e.g. in an earlier test) binds the attribute and bypasses __getattr__
    vars(few).pop("files", None)
    with pytest.warns(DeprecationWarning, match="few.files"):
        files = few.files
    assert files is importlib.import_module("few.core.files")


@pytest.mark.parametrize(
    "module, old, new",
    [
        ("few.amplitude.models", "AmpInterpKerrEccEq", "KerrEccentricInterpAmplitude"),
        (
            "few.amplitude.models",
            "AmpInterpKerrSpherical",
            "KerrSphericalInterpAmplitude",
        ),
        (
            "few.amplitude.models",
            "AmpInterpSchwarzEcc",
            "SchwarzEccentricInterpAmplitude",
        ),
        ("few.amplitude.models", "RomanAmplitude", "SchwarzEccentricRomanAmplitude"),
        ("few.trajectory.models", "KerrEccEqFluxPEX", "KerrEccentric0PAFluxPEX"),
        ("few.trajectory.models", "KerrEccEqFluxELQ", "KerrEccentric0PAFluxELQ"),
        ("few.trajectory.models", "SchwarzEccFluxPEX", "SchwarzEccentric0PAFluxPEX"),
        ("few.trajectory.models", "SchwarzEccFluxELQ", "SchwarzEccentric0PAFluxELQ"),
        ("few.trajectory.models", "KerrSphericalFluxPEX", "KerrSpherical0PAFluxPEX"),
        (
            "few.parameters.models",
            "KerrEccEqModelParameters",
            "KerrEccentricModelParameters",
        ),
        (
            "few.parameters.models",
            "SchwarzEccModelParameters",
            "SchwarzEccentricModelParameters",
        ),
        ("few.parameters", "KerrEccEqModelParameters", "KerrEccentricModelParameters"),
    ],
)
def test_renamed_model_class_alias(module, old, new):
    mod = importlib.import_module(module)
    with pytest.warns(DeprecationWarning, match=old):
        cls = getattr(mod, old)
    assert cls is getattr(mod, new)


@pytest.mark.parametrize(
    "registry, old, new",
    [
        (
            "few.amplitude.models.STOCK_AMPLITUDE_OPTIONS",
            "AmpInterpKerrEccEq",
            "KerrEccentricInterpAmplitude",
        ),
        (
            "few.trajectory.models.STOCK_TRAJECTORY_OPTIONS",
            "KerrEccEqFluxPEX",
            "KerrEccentric0PAFluxPEX",
        ),
        ("few.parameters.models.STOCK_MODEL_PARAMETERS", "KerrEccEq", "KerrEccentric"),
        (
            "few.parameters.models.STOCK_MODEL_PARAMETERS",
            "SchwarzEcc",
            "SchwarzEccentric",
        ),
    ],
)
def test_renamed_registry_key(registry, old, new):
    module_name, attr = registry.rsplit(".", 1)
    options = getattr(importlib.import_module(module_name), attr)
    assert old in options and old not in list(options)
    with pytest.warns(DeprecationWarning, match=old):
        value = options[old]
    assert value is options[new]


def test_trajectory_model_lookup_accepts_renamed_key():
    from few.trajectory.interface import digest_model
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    with pytest.warns(DeprecationWarning, match="KerrEccEqFluxPEX"):
        model = digest_model("KerrEccEqFluxPEX")
    assert model is KerrEccentric0PAFluxPEX
