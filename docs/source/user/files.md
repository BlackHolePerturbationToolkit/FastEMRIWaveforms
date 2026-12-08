# File manager

The `few` package requires external files of pre-computed coefficients which are too large to be bundled with the source code.
These files are accessed through the `FileManager` global entity which takes care of locating these files, checking their integrity,
and downloading missing files on request.

The file manager is accessed through `few.get_file_manager()`

The `FileManager` can be tuned with the following [configuration options](cfg.md#summary-of-configuration-options):

## `file_storage_path`

The storage path is the directory where the `FileManager` will first look for files.

Its default value is built relative to [`platformdirs.user_data_dir()`](https://github.com/tox-dev/platformdirs/)
(e.g. `~/.local/share/few/vX.Y.Z` on Linux systems, where `X.Y.Z` is the version of FEW)

## `file_download_path`

The download path is the directory where the `FileManager` will download missing files.
By default, it is a subdirectory of the storage path named `download`.

## `file_extra_paths`

Extra paths are supplementary read-only directories where the file manager will search for requested files.
They are provided as a ";"-separated list of paths.

## `file_registry_path`

The file registry is a YAML file which lists known files which can be downloaded from FEW data repositories.
It defines these data repositories and then, for each file, lists the repositories they can be found in, their tags and their checksums.

A default `registry.yml` file is embedded with each version of `few` but one can provide a custom registry by setting its path
through the `file_registry_path` option.

## `file_extra_registry_paths`

Supplementary registries can be declared in addition to the main registry, provided as a ";"-separated list of paths.
Files and repositories they define are merged with those of the main registry, so a file is looked up in all registries
before being located or downloaded. The main registry (by default the one embedded with `few`) is always loaded.
All registries share the same storage and download directories.

Every registry must define all the repositories its files refer to. When registries are merged,

- a repository whose name is already used by another registry for a different URL pattern is renamed internally;
- a file declared in several registries must, in each pair of registries declaring it, have at least one checksum
  algorithm in common and the same checksum value for every algorithm in common (otherwise an error is raised);
  the merged entry gets the union of their checksums, of their repositories and of their tags.

Registries are identified by their path: several registries may share a file name (e.g. `registry.yml`) as long
as they are stored in different places, while registering the same path twice has no effect.

Supplementary registries can also be registered at runtime, which lets a model ship its own registry alongside its
code (recommended for ``few`` extensions):

```python
import pathlib
import few

few.register_file_registry(pathlib.Path(__file__).parent / "my_model_registry.yml")

# later, e.g. when the model is built
data_path = few.get_file_manager().get_file("my_model_data.h5")
```

`register_file_registry` does not initialize `few`, so it is safe to call at import time, before the user configures
`few` with `few.get_config_setter()`. Registrations persist across resets of the configuration
(`few.get_config_setter(reset=True)`): they are applied to every file manager, after the registries already given in the
config.

A registry can be unregistered with `few.unregister_file_registry(path)`: it is no longer applied to file managers
built afterwards, and is removed from the current file manager (unless it is also listed in the configuration).
`FileManager.add_registry(path)` and `FileManager.remove_registry(path)` act on an existing file manager only, and
their effect is lost if the configuration is reset.

## `file_integrity_check`

By default, the first time a file is requested to the `FileManager`, its integrity is checked and cached so that future request to that
file are fast.

This behaviour can be tuned to disable entirely integrity checks, or to perform these checks each and every time a given file is requested.

The `file_integrity_check` option can thus take on the following values:

- `always`: perform the integrity check each and every time
- `once` (default): perform the integrity check once for the lifetime of the file manager
- `never`: never check for integrity (even on download)

## `file_allow_download`

If a file is requested but not found locally, the file manager can (and by default will) attempt to download it
from data repositories defined in the file registry.

This behavior can be switched off if FEW needs to run offline (for instance, on compute node with filtered network access).

## `file_disabled_tags`

Each file of the registry is associated with tags (e.g. `testfile` for files only used by the tests, `high_memory`
for large files, or `deprecated`). Access to every file with one of the tags listed in `file_disabled_tags` is
refused by the file manager, which raises a `FileManagerDisabledAccess` exception instead. Tags are provided as a
";"-separated list, e.g. `FEW_DISABLED_TAGS="high_memory;deprecated"`, or with
`few.get_config_setter().disable_file_tags("high_memory", "deprecated")`.
