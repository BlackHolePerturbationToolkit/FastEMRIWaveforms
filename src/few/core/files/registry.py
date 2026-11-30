"""Python representation of the file registry"""

from __future__ import annotations

import enum
import os
import pathlib
from typing import Dict, Iterator, List, Optional

import pydantic

from ..exceptions import ExceptionGroup, FileInvalidChecksum, InvalidInputFile


class Repository(pydantic.BaseModel):
    name: str
    url_pattern: str

    def build_url(self, file_name: str) -> str:
        """Build a url from its pattern"""
        return self.url_pattern % {"filename": file_name, "file_name": file_name}


class ChecksumAlgorithm(enum.Enum):
    SHA256 = "sha256"
    SHA1 = "sha1"
    MD5 = "md5"


class Checksum(pydantic.BaseModel):
    algorithm: ChecksumAlgorithm
    value: str

    @staticmethod
    def of_file(
        filepath: os.PathLike, algo: ChecksumAlgorithm = ChecksumAlgorithm.SHA256
    ) -> Checksum:
        """Compute file checksum"""
        import hashlib

        HASHERS = {
            ChecksumAlgorithm.MD5: hashlib.md5,
            ChecksumAlgorithm.SHA1: hashlib.sha1,
            ChecksumAlgorithm.SHA256: hashlib.sha256,
        }
        BLOCK_SIZE = 2**16  # Read file by blocks of 16kB
        hasher = HASHERS[algo]()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(BLOCK_SIZE), b""):
                hasher.update(byte_block)
        return Checksum(algorithm=algo, value=hasher.hexdigest())


class File(pydantic.BaseModel):
    """Representation of a file entry in the registry."""

    name: str
    repositories: List[str] = []
    checksums: List[Checksum]  # min size is 1 by registry.schema.json
    tags: List[str] = []

    def check_file_matches_checksums(self, filepath: os.PathLike):
        """Check whether a local file matches the entry checksums"""
        errors = []
        for entry_checksum in self.checksums:
            file_checksum = Checksum.of_file(
                filepath=filepath, algo=entry_checksum.algorithm
            )
            if entry_checksum.value != file_checksum.value:
                errors.append(
                    FileInvalidChecksum(
                        "File {} has invalid {} checksum (expected: {}, got {})".format(
                            filepath,
                            entry_checksum.algorithm,
                            entry_checksum.value,
                            file_checksum.value,
                        )
                    )
                )
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise FileInvalidChecksum(
                "File has failed multiple integrity checks"
            ) from ExceptionGroup(errors)


def _check_common_checksum_algorithm(
    name: str, first: List[Checksum], second: List[Checksum]
):
    """Raise InvalidInputFile if two checksum lists have no algorithm in common."""
    if not {c.algorithm for c in first} & {c.algorithm for c in second}:
        raise InvalidInputFile(
            "Cannot merge registries: entries of file '{}' have no checksum "
            "algorithm in common ({} and {}), so they cannot be checked to "
            "describe the same file.".format(
                name,
                sorted(c.algorithm.value for c in first),
                sorted(c.algorithm.value for c in second),
            )
        )


def _merge_checksums(
    name: str, first: List[Checksum], second: List[Checksum]
) -> List[Checksum]:
    """
    Union of two checksum lists, which must have at least one algorithm in
    common and agree on their common algorithms.
    """
    _check_common_checksum_algorithm(name, first, second)
    merged = list(first)
    values = {c.algorithm: c.value.lower() for c in first}
    for checksum in second:
        if (value := values.get(checksum.algorithm)) is None:
            merged.append(checksum)
            values[checksum.algorithm] = checksum.value.lower()
        elif value != checksum.value.lower():
            raise InvalidInputFile(
                "Cannot merge registries: file '{}' is defined with conflicting "
                "{} checksums ('{}' and '{}').".format(
                    name, checksum.algorithm.value, value, checksum.value
                )
            )
    return merged


class FileRegistry(pydantic.BaseModel):
    """Representation of the file registry."""

    repositories: List[Repository]
    files: List[File]

    @pydantic.model_validator(mode="after")
    def check_registry(self):
        self.check_repo_name_unique()
        self.check_file_name_unique()
        self.check_file_repositories_known()
        return self

    def check_repo_name_unique(self):
        if len(self.repositories) > len(set(self.repository_mapping.keys())):
            raise InvalidInputFile(
                "registry.yml is not a valid registry: duplicate {repositories.name} entries"
            )

    def check_file_name_unique(self):
        if len(self.files) > len(set(self.file_mapping.keys())):
            raise InvalidInputFile(
                "registry.yml is not a valid registry: duplicate {files.name} entries"
            )

    def check_file_repositories_known(self):
        known_repos: List[str] = [repo.name for repo in self.repositories]
        for file in self.files:
            for repo in file.repositories:
                if repo not in known_repos:
                    raise InvalidInputFile(
                        "registry.yml is not a valid registry: "
                        "file '{}' refers to undefined repo '{}'.".format(
                            file.name, repo
                        )
                    )

    @property
    def repository_mapping(self) -> Dict[str, Repository]:
        return {repo.name: repo for repo in self.repositories}

    @property
    def file_mapping(self) -> Dict[str, File]:
        return {file.name: file for file in self.files}

    def get_repository(self, name: str) -> Optional[Repository]:
        """Get a repository by its name"""
        for repo in self.repositories:
            if repo.name == name:
                return repo
        return None

    @property
    def repository_names(self) -> Iterator[str]:
        for repository in self.repositories:
            yield repository.name

    def get_file(self, name: str) -> Optional[File]:
        """Get a file by its name"""
        for file in self.files:
            if file.name == name:
                return file
        return None

    def get_files_by_tag(self, tag: str) -> Iterator[File]:
        """Get files of given tag"""
        for file in self.files:
            if tag in file.tags:
                yield file

    def get_tags(self) -> List[str]:
        """Get the list of known file tags"""
        tags = set()
        for file in self.files:
            for tag in file.tags:
                tags.add(tag)
        return sorted(tags)

    def check_checksums_overlap(self, other: FileRegistry):
        """
        Raise InvalidInputFile if a file defined in both registries has entries
        with no checksum algorithm in common.
        """
        file_mapping = self.file_mapping
        for file in other.files:
            if (existing := file_mapping.get(file.name)) is not None:
                _check_common_checksum_algorithm(
                    file.name, existing.checksums, file.checksums
                )

    def merge(self, other: FileRegistry) -> FileRegistry:
        """
        Build a new registry combining the entries of this registry and another one.

        The result does not depend on the merge order:

        - A repository of ``other`` with the same URL pattern as a repository of
          this registry is identified with it, whatever their names.
        - A repository of ``other`` whose name is already used by a repository of
          this registry with a different URL pattern is renamed in the result
          (and so are references to it from the files of ``other``).
        - A file defined in both registries must have at least one checksum
          algorithm in common in both entries, and the same checksum value for
          every algorithm both entries define, otherwise an InvalidInputFile
          exception is raised.
        """
        repositories = [repo.model_copy() for repo in self.repositories]
        name_by_url = {repo.url_pattern: repo.name for repo in repositories}
        used_names = {repo.name for repo in repositories} | {
            repo.name for repo in other.repositories
        }

        # Map repository names of ``other`` to their names in the merged registry
        renamed: Dict[str, str] = {}
        for repo in other.repositories:
            if (existing_name := name_by_url.get(repo.url_pattern)) is not None:
                renamed[repo.name] = existing_name
                continue
            new_name = repo.name
            if new_name in self.repository_mapping:
                index = 1
                while (new_name := "{}_{}".format(repo.name, index)) in used_names:
                    index += 1
                used_names.add(new_name)
            renamed[repo.name] = new_name
            name_by_url[repo.url_pattern] = new_name
            repositories.append(Repository(name=new_name, url_pattern=repo.url_pattern))

        files = [file.model_copy(deep=True) for file in self.files]
        file_mapping = {file.name: file for file in files}
        for file in other.files:
            file_repositories = [renamed[name] for name in file.repositories]
            if (existing := file_mapping.get(file.name)) is None:
                new_file = file.model_copy(deep=True)
                new_file.repositories = file_repositories
                files.append(new_file)
                file_mapping[new_file.name] = new_file
                continue
            existing.checksums = _merge_checksums(
                file.name, existing.checksums, file.checksums
            )
            existing.repositories += [
                name for name in file_repositories if name not in existing.repositories
            ]
            existing.tags += [tag for tag in file.tags if tag not in existing.tags]

        return FileRegistry(repositories=repositories, files=files)

    @staticmethod
    def load_and_validate(registry_path: Optional[os.PathLike] = None) -> FileRegistry:
        """
        Load a registry YAML file and validate it.

        If registry_path is None, the default registry embedded with FEW is loaded.
        """
        import json
        import pathlib

        import jsonschema
        import yaml

        try:
            from yaml import CLoader as Loader
        except ImportError:
            from yaml import Loader

        if registry_path is None:
            registry_path = pathlib.Path(__file__).parent / "registry.yml"

        try:
            with open(registry_path, "r") as f:
                registry = yaml.load(f, Loader=Loader)
        except (OSError, yaml.YAMLError) as e:
            raise InvalidInputFile(
                "{} could not be read as a registry.".format(registry_path)
            ) from e

        with open(pathlib.Path(__file__).parent / "registry.schema.json", "r") as f:
            schema = json.load(f)

        try:
            jsonschema.validate(registry, schema)
        except jsonschema.SchemaError as e:
            raise InvalidInputFile("registry.schema.json is not a valid schema.") from e
        except jsonschema.ValidationError as e:
            raise InvalidInputFile(
                "{} is not a valid registry.".format(registry_path)
            ) from e

        try:
            return FileRegistry.model_validate(registry)
        except (pydantic.ValidationError, InvalidInputFile) as e:
            raise InvalidInputFile(
                "{} is not a valid registry.".format(registry_path)
            ) from e


class RegistryStack:
    """
    Ordered set of registries (main registry first).
    """

    _paths: List[pathlib.Path]
    _loaded: Dict[pathlib.Path, FileRegistry]
    _merged: FileRegistry

    def __init__(self, main_registry_path: os.PathLike):
        path = pathlib.Path(main_registry_path).resolve()
        self._merged = FileRegistry.load_and_validate(path)
        self._paths = [path]
        self._loaded = {path: self._merged}

    @property
    def registry(self) -> FileRegistry:
        """Merge of all the registries of the stack."""
        return self._merged

    @property
    def paths(self) -> List[pathlib.Path]:
        """Resolved paths of the registries (main registry first)."""
        return list(self._paths)

    def add(self, registry_path: os.PathLike) -> bool:
        """
        Add a registry, return False if it was already in the stack.

        Raise InvalidInputFile (leaving the stack unchanged) if the registry is
        invalid or incompatible with the registries of the stack.
        """
        path = pathlib.Path(registry_path).resolve()
        if path in self._loaded:
            return False
        registry = FileRegistry.load_and_validate(path)
        try:
            for loaded in self._loaded.values():
                loaded.check_checksums_overlap(registry)
            merged = self._merged.merge(registry)
        except InvalidInputFile as e:
            raise InvalidInputFile(
                "Registry '{}' is incompatible with already registered "
                "registries.".format(path)
            ) from e
        self._merged = merged
        self._paths.append(path)
        self._loaded[path] = registry
        return True

    def remove(self, registry_path: os.PathLike) -> bool:
        """
        Remove a registry, return False if it was not in the stack.

        Raise ValueError when trying to remove the main registry.
        """
        path = pathlib.Path(registry_path).resolve()
        if path not in self._loaded:
            return False
        if path == self._paths[0]:
            raise ValueError("Cannot remove the main file registry '{}'.".format(path))
        remaining = [p for p in self._paths if p != path]
        merged = self._loaded[remaining[0]]
        for other in remaining[1:]:
            # Cannot fail: these registries were already merged successfully
            merged = merged.merge(self._loaded[other])
        self._merged = merged
        self._paths = remaining
        del self._loaded[path]
        return True
