"""Tests for supplementary file registries (merging, runtime registration, configuration)."""

import itertools
import pathlib

import pytest

import few
from few.core import globals as few_globals
from few.core.exceptions import InvalidInputFile
from few.core.files.manager import DEFAULT_REGISTRY_PATH
from few.core.files.registry import FileRegistry

SHA_A = "a" * 64
SHA_B = "b" * 64


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _registry(repos, files) -> str:
    out = "repositories:\n"
    for name, url in repos:
        out += f'  - name: {name}\n    url_pattern: "{url}/%(filename)s"\n'
    out += "files:\n"
    for name, file_repos, sha, tags in files:
        out += (
            f"  - name: {name}\n    repositories: [{', '.join(file_repos)}]\n"
            f'    checksums: [{{algorithm: sha256, value: "{sha}"}}]\n'
            f"    tags: [{', '.join(tags)}]\n"
        )
    return out


@pytest.fixture
def registries(tmp_path):
    reg_a = _write(
        tmp_path / "a" / "registry.yml",
        _registry(
            [("ext_repo", "https://example.org/a")],
            [("model_a.h5", ["ext_repo"], SHA_A, ["tag_a"])],
        ),
    )
    # Same repository URL as in A, under another name
    reg_b = _write(
        tmp_path / "b" / "registry.yml",
        _registry(
            [("other_name", "https://example.org/a")],
            [("model_b.h5", ["other_name"], SHA_B, [])],
        ),
    )
    return reg_a, reg_b


@pytest.fixture
def clean_globals():
    """Reset FEW globals (and runtime registrations) before and after the test."""
    saved = list(few_globals._REGISTERED_FILE_REGISTRIES)
    few_globals._REGISTERED_FILE_REGISTRIES.clear()
    few_globals.reset(quiet=True)
    yield
    few_globals._REGISTERED_FILE_REGISTRIES[:] = saved
    few_globals.reset(quiet=True)


def test_registry_must_define_its_repositories(tmp_path):
    reg = _write(
        tmp_path / "reg.yml",
        "files:\n  - name: f.h5\n    repositories: [ext_repo]\n"
        f'    checksums: [{{algorithm: sha256, value: "{SHA_A}"}}]\n',
    )
    with pytest.raises(InvalidInputFile):
        FileRegistry.load_and_validate(reg)

    reg = _write(
        tmp_path / "reg2.yml",
        _registry([("r", "https://x.org")], [("f.h5", ["ext_repo"], SHA_A, [])]),
    )
    with pytest.raises(InvalidInputFile):
        FileRegistry.load_and_validate(reg)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_merge_is_order_independent(registries, order):
    loaded = [FileRegistry.load_and_validate(p) for p in registries]
    merged = loaded[order[0]].merge(loaded[order[1]])
    assert {f.name for f in merged.files} == {"model_a.h5", "model_b.h5"}
    # Both names point to the same URL, so only one repository is kept
    assert len(merged.repositories) == 1
    for file in merged.files:
        assert file.repositories == [merged.repositories[0].name]


def test_merge_renames_conflicting_repository(tmp_path):
    reg_1 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "1.yml",
            _registry(
                [("zenodo", "https://one.org")], [("f1.h5", ["zenodo"], SHA_A, [])]
            ),
        )
    )
    reg_2 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "2.yml",
            _registry(
                [("zenodo", "https://two.org")], [("f2.h5", ["zenodo"], SHA_B, [])]
            ),
        )
    )
    merged = reg_1.merge(reg_2)
    f1, f2 = merged.get_file("f1.h5"), merged.get_file("f2.h5")
    assert merged.get_repository(f1.repositories[0]).url_pattern.startswith(
        "https://one.org"
    )
    assert merged.get_repository(f2.repositories[0]).url_pattern.startswith(
        "https://two.org"
    )


def test_merge_duplicate_file_takes_union_of_tags_and_repositories(tmp_path):
    reg_1 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "1.yml",
            _registry(
                [("r1", "https://one.org")], [("f.h5", ["r1"], SHA_A, ["t1", "common"])]
            ),
        )
    )
    reg_2 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "2.yml",
            _registry(
                [("r2", "https://two.org")], [("f.h5", ["r2"], SHA_A, ["common", "t2"])]
            ),
        )
    )
    file = reg_1.merge(reg_2).get_file("f.h5")
    assert file.tags == ["t1", "common", "t2"]
    assert file.repositories == ["r1", "r2"]


def test_merge_duplicate_file_with_different_checksum_fails(tmp_path):
    reg_1 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "1.yml",
            _registry([("r", "https://x.org")], [("f.h5", ["r"], SHA_A, [])]),
        )
    )
    reg_2 = FileRegistry.load_and_validate(
        _write(
            tmp_path / "2.yml",
            _registry([("r", "https://x.org")], [("f.h5", ["r"], SHA_B, [])]),
        )
    )
    with pytest.raises(InvalidInputFile):
        reg_1.merge(reg_2)


def test_registries_with_same_file_name_are_both_registered(registries, clean_globals):
    reg_a, reg_b = registries
    assert reg_a.name == reg_b.name
    few.register_file_registry(reg_b, reg_a, reg_a)
    fm = few.get_file_manager()
    assert fm.registry_paths == [
        DEFAULT_REGISTRY_PATH.resolve(),
        reg_b.resolve(),
        reg_a.resolve(),
    ]
    assert fm.registry.get_file("model_a.h5") is not None
    assert fm.registry.get_file("model_b.h5") is not None
    # Default registry is still available
    assert fm.registry.get_file("AmplitudeVectorNorm.dat") is not None


def test_runtime_registration_survives_configuration(registries, clean_globals):
    """An extension registering its registry at import must not prevent nor be lost by later configuration."""
    reg_a, reg_b = registries
    few.register_file_registry(reg_a)
    assert not few_globals.Globals().is_initialized

    # Configure FEW after the registration (without reset)
    few.get_config_setter().add_file_extra_registries(reg_b).finalize()
    assert few.get_file_manager().registry.get_file("model_a.h5") is not None
    assert few.get_file_manager().registry.get_file("model_b.h5") is not None

    # Re-configure FEW after the file manager was built
    few.get_config_setter(reset=True).set_log_level("warning").finalize()
    fm = few.get_file_manager()
    assert fm.registry.get_file("model_a.h5") is not None
    assert (
        fm.registry.get_file("model_b.h5") is None
    )  # was a config option of the reset config


def test_runtime_registration_after_initialization(registries, clean_globals):
    reg_a, _ = registries
    fm = few.get_file_manager()
    few.register_file_registry(reg_a)
    assert fm.registry.get_file("model_a.h5") is not None


def test_setter_add_file_extra_registries_accumulates(registries, clean_globals):
    reg_a, reg_b = registries
    setter = few.get_config_setter()
    setter.add_file_extra_registries(reg_a)
    setter.add_file_extra_registries(reg_b)
    assert setter.get_args()["file_extra_registry_paths"] == [reg_a, reg_b]
    setter.finalize()
    assert few.get_config().file_extra_registry_paths == [reg_a, reg_b]


def test_invalid_registry_rejected_at_registration(tmp_path, clean_globals):
    reg = _write(
        tmp_path / "reg.yml",
        _registry([("r", "https://x.org")], [("f.h5", ["unknown"], SHA_A, [])]),
    )
    with pytest.raises(InvalidInputFile):
        few.register_file_registry(reg)
    assert few_globals._REGISTERED_FILE_REGISTRIES == []
    few.get_file_manager()  # initialization is unaffected


def test_registry_without_repositories(tmp_path):
    """A registry of local-only files may have an empty repository list, but must declare it."""
    file_entry = f'files:\n  - name: f.h5\n    checksums: [{{algorithm: sha256, value: "{SHA_A}"}}]\n'
    reg = FileRegistry.load_and_validate(
        _write(tmp_path / "ok.yml", "repositories: []\n" + file_entry)
    )
    assert reg.repositories == []
    with pytest.raises(InvalidInputFile):
        FileRegistry.load_and_validate(_write(tmp_path / "missing.yml", file_entry))


def test_unregister_before_initialization(registries, clean_globals):
    reg_a, reg_b = registries
    few.register_file_registry(reg_a, reg_b)
    few.unregister_file_registry(reg_a)
    fm = few.get_file_manager()
    assert fm.registry.get_file("model_a.h5") is None
    assert fm.registry.get_file("model_b.h5") is not None


def test_unregister_after_initialization_and_reset(registries, clean_globals):
    reg_a, reg_b = registries
    few.register_file_registry(reg_b, reg_a)
    fm = few.get_file_manager()
    few.unregister_file_registry(reg_b)
    assert fm.registry_paths == [DEFAULT_REGISTRY_PATH.resolve(), reg_a.resolve()]
    assert fm.registry.get_file("model_b.h5") is None
    # The repository shared with B is still known through A
    file_a = fm.registry.get_file("model_a.h5")
    assert fm.registry.get_repository(file_a.repositories[0]) is not None
    assert fm.registry.get_file("AmplitudeVectorNorm.dat") is not None

    few.get_config_setter(reset=True).finalize()
    assert few.get_file_manager().registry.get_file("model_b.h5") is None
    assert few.get_file_manager().registry.get_file("model_a.h5") is not None

    few.unregister_file_registry(reg_b)  # no effect


def test_unregister_keeps_configured_registry(registries, clean_globals):
    reg_a, _ = registries
    few.get_config_setter().add_file_extra_registries(reg_a).finalize()
    few.register_file_registry(reg_a)
    few.unregister_file_registry(reg_a)
    assert few.get_file_manager().registry.get_file("model_a.h5") is not None


def test_main_registry_cannot_be_removed(clean_globals):
    with pytest.raises(ValueError):
        few.get_file_manager().remove_registry(DEFAULT_REGISTRY_PATH)


def test_partial_registration_failure_keeps_added_registries(
    registries, tmp_path, clean_globals
):
    """If a registry fails to merge, those added before it in the same call stay registered."""
    reg_a, _ = registries
    # Valid on its own, but conflicts with reg_a (same file name, other checksum)
    conflicting = _write(
        tmp_path / "conflict.yml",
        _registry([("r", "https://x.org")], [("model_a.h5", ["r"], SHA_B, [])]),
    )
    fm = few.get_file_manager()
    with pytest.raises(InvalidInputFile):
        few.register_file_registry(reg_a, conflicting)
    assert fm.registry.get_file("model_a.h5") is not None
    assert few_globals._REGISTERED_FILE_REGISTRIES == [reg_a.resolve()]

    few.get_config_setter(reset=True).finalize()
    assert few.get_file_manager().registry.get_file("model_a.h5") is not None


def _checksums_registry(path, checksums) -> pathlib.Path:
    entries = ", ".join(f'{{algorithm: {a}, value: "{v}"}}' for a, v in checksums)
    return _write(
        path,
        'repositories:\n  - name: r\n    url_pattern: "https://x.org/%(filename)s"\n'
        f"files:\n  - name: f.h5\n    repositories: [r]\n    checksums: [{entries}]\n",
    )


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_merge_duplicate_file_takes_union_of_checksums(tmp_path, order):
    regs = [
        FileRegistry.load_and_validate(
            _checksums_registry(tmp_path / "1.yml", [("sha256", SHA_A)])
        ),
        FileRegistry.load_and_validate(
            _checksums_registry(
                tmp_path / "2.yml", [("sha256", SHA_A.upper()), ("md5", "c" * 32)]
            )
        ),
    ]
    file = regs[order[0]].merge(regs[order[1]]).get_file("f.h5")
    assert {(c.algorithm.value, c.value.lower()) for c in file.checksums} == {
        ("sha256", SHA_A),
        ("md5", "c" * 32),
    }


def test_merge_duplicate_file_with_conflicting_common_checksum_fails(tmp_path):
    reg_1 = FileRegistry.load_and_validate(
        _checksums_registry(tmp_path / "1.yml", [("sha256", SHA_A), ("md5", "c" * 32)])
    )
    reg_2 = FileRegistry.load_and_validate(
        _checksums_registry(tmp_path / "2.yml", [("sha256", SHA_A), ("md5", "d" * 32)])
    )
    with pytest.raises(InvalidInputFile, match="md5"):
        reg_1.merge(reg_2)


def test_merge_duplicate_file_without_common_algorithm_fails(tmp_path):
    reg_1 = FileRegistry.load_and_validate(
        _checksums_registry(tmp_path / "1.yml", [("sha256", SHA_A)])
    )
    reg_2 = FileRegistry.load_and_validate(
        _checksums_registry(tmp_path / "2.yml", [("md5", "c" * 32)])
    )
    with pytest.raises(InvalidInputFile, match="no checksum algorithm in common"):
        reg_1.merge(reg_2)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_file_manager_requires_pairwise_common_algorithm(
    tmp_path, clean_globals, order
):
    """
    A (sha256) and B (md5) share no algorithm, C has both: A and B are
    incompatible whatever the order, even when C is registered in between.
    """
    paths = [
        _checksums_registry(tmp_path / "a" / "registry.yml", [("sha256", SHA_A)]),
        _checksums_registry(tmp_path / "b" / "registry.yml", [("md5", "c" * 32)]),
        _checksums_registry(
            tmp_path / "c" / "registry.yml", [("sha256", SHA_A), ("md5", "c" * 32)]
        ),
    ]
    a, b, c = (path.resolve() for path in paths)
    fm = few.get_file_manager()
    failed = []
    for index in order:
        try:
            fm.add_registry(paths[index])
        except InvalidInputFile:
            failed.append(paths[index].resolve())

    # The second of A and B to be registered is always the one rejected
    second_of_a_b = a if order.index(0) > order.index(1) else b
    assert failed == [second_of_a_b]
    assert c in fm.registry_paths

    # Removing C cannot break the remaining merge
    fm.remove_registry(c)
    assert fm.registry.get_file("f.h5") is not None


def _shared_file_registry(path, sha, file_name="shared.h5") -> pathlib.Path:
    return _write(
        path,
        _registry(
            [("ext_repo", "https://example.org/ext")],
            [(file_name, ["ext_repo"], sha, [])],
        ),
    )


def _assert_globals_usable():
    few.get_file_manager()
    few.get_config()
    few.get_config_setter(reset=True).finalize()
    few.get_file_manager()


def test_conflicting_registrations_rejected_before_initialization(
    tmp_path, clean_globals
):
    e1 = _shared_file_registry(tmp_path / "e1.yml", SHA_A)
    e2 = _shared_file_registry(tmp_path / "e2.yml", SHA_B)
    few.register_file_registry(e1)
    with pytest.raises(InvalidInputFile):
        few.register_file_registry(e2)
    assert few_globals._REGISTERED_FILE_REGISTRIES == [e1.resolve()]
    assert not few_globals.Globals().is_initialized
    _assert_globals_usable()


def test_registration_conflicting_with_default_registry_rejected(
    tmp_path, clean_globals
):
    reg = _shared_file_registry(
        tmp_path / "reg.yml", SHA_A, file_name="AmplitudeVectorNorm.dat"
    )
    with pytest.raises(InvalidInputFile):
        few.register_file_registry(reg)
    assert few_globals._REGISTERED_FILE_REGISTRIES == []
    _assert_globals_usable()


def test_registration_conflicting_with_config_is_skipped(
    tmp_path, clean_globals, caplog
):
    configured = _shared_file_registry(tmp_path / "configured.yml", SHA_A)
    registered = _shared_file_registry(tmp_path / "registered.yml", SHA_B)
    few.register_file_registry(
        registered
    )  # fine on its own, conflicts with config below
    few.get_config_setter().add_file_extra_registries(configured).finalize()

    fm = few.get_file_manager()
    assert registered.resolve() not in fm.registry_paths
    assert configured.resolve() in fm.registry_paths
    assert few.get_config() is not None

    # Still registered: applied again once the configuration no longer conflicts
    few.get_config_setter(reset=True).finalize()
    assert registered.resolve() in few.get_file_manager().registry_paths
