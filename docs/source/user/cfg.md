# Configuration options

The `few` package can be tuned through the use of optional configuration options which can be defined by either:

- A `few.ini` configuration file
- Environment variables
- Command-line arguments when using a compatible command-line utility
- A Python object named the [`ConfigurationSetter`](few.core.globals.ConfigurationSetter) which can be used right after importing the `few` module for the first time

The `few.ini` file is searched, in priority order:

- In your current working directory
- In your [`platformdirs.user_config_path()`](https://github.com/tox-dev/platformdirs/) (e.g. `~/.config/few.ini`)
- In your [`platformdirs.site_config_path()`](https://github.com/tox-dev/platformdirs/) (e.g. `/etc/xdg/few/vX.Y/few.ini`, where `X.Y` is the major and minor version of FEW)

The path to `few.ini` can be enforced by the `FEW_CONFIG_FILE` environment variable, or in command-line contexts, by the `-C` or `--config-file` argument.

These options act on the logging of FEW, on its handling of unused keyword arguments, on the Numba JIT compilation of its Python kernels, on the selection of its
[backends](backends.md) and on its [file manager](files.md). The options of the backends and of the file manager are
described in their own pages, and all the options are listed in the [summary](#summary-of-configuration-options) below.

## Log level

`few` handles logging of operations using the python `logging` standard module.
Its logger can be accessed either directly through a call to

```py3
import logging
logger = logging.getLogger("few")
```

or by accessing `few` global states with

```py3
import few

logger = few.get_logger()
```

The default log level is `logging.WARNING` but this can be modified through the `log_level` configuration option.

## Unused keyword arguments

Many `few` functions accept keyword arguments that they pass down to lower-level modules. A misspelt
option (e.g. `rel_tool` instead of `rel_tol`) would then be passed along and silently ignored.
Instead, `few` reports keyword arguments that reach the end of such a chain without being used,
according to the `unused_kwargs` option:

- `raise` (default): raise a `TypeError`, as Python does for an unexpected keyword argument
- `warn`: log a warning through the `few` logger, once for each function and set of unused arguments
- `ignore`: do nothing

The same option applies to the names of the input parameters. The stages of a waveform each read
the parameters they need from one dictionary, so a name that none of them understands (a typo, or
a name from an earlier version such as `Phi_phi0` for `Phi_phi`) would also be ignored. With
`raise`, such a name is a `ValueError` whose message suggests the name that replaces it.

## Numba JIT cache

Some Python kernels of FEW are compiled at runtime with [Numba](https://numba.pydata.org/). By default, the compiled
code is cached on disk so that it is not compiled again in later sessions. Set `numba_jit_cache` to False to
disable the cache.

## Summary of configuration options

General configuration options:

| Option name | Config file entry | Environment variable | Command-line option | Authorized values | Comment |
|---|---|---|---|---|---|
| `log_level` | `log-level` | `FEW_LOG_LEVEL` | `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |  |
| `log_format` | `log-format` | `FEW_LOG_FORMAT` | `--log-format` | Any format string supported by [`logging.Formatter`](https://docs.python.org/3/library/logging.html#logging.Formatter) |  |
| `unused_kwargs` | `unused-kwargs` | `FEW_UNUSED_KWARGS` | `--unused-kwargs` | `ignore`, `warn`, `raise` |  |
| `enabled_backends` | `enabled-backends` | `FEW_ENABLED_BACKENDS` | `--enable-backend` | `cpu`, `cuda12x`, `cuda13x`, `metal` | ";"-separated list of values. The CLI parameter can be used multiple time for each enabled backend. |
| `file_registry_path` | `file-registry` | `FEW_FILE_REGISTRY` | `--file-registry` | Path to a `registry.yml` file |  |
| `file_extra_registry_paths` | `file-extra-registries` | `FEW_FILE_EXTRA_REGISTRIES` | `--extra-file-registry` | ";"-separated list of registry files | (1) |
| `file_storage_path` | `file-storage-dir` | `FEW_FILE_STORAGE_DIR` | `--storage-dir` | Absolute path, or relative to current working directory | Directory must already exist |
| `file_download_path` | `file-download-dir` | `FEW_FILE_DOWNLOAD_DIR` | `--download-dir` | Absolute path, or relative to the storage directory |  |
| `file_allow_download` | `file-allow-download` | `FEW_FILE_ALLOW_DOWNLOAD` | `--(no-)file-download` | Truthy (`yes`, `true`, `on`, `1`) or Falsy (`no`, `false`, `off`, `0`) value |  |
| `file_integrity_check` | `file-integrity-check` | `FEW_FILE_INTEGRITY_CHECK` | `--file-integrity-check` | `never`, `once`, `always`  |  |
| `file_extra_paths` | `file-extra-paths` | `FEW_FILE_EXTRA_PATHS` | `--extra-path` | ";"-separated list of directories | (1) |
| `file_disabled_tags` |  | `FEW_DISABLED_TAGS` |  | ";"-separated list of file tags | (1) |
| `numba_jit_cache` | `numba-jit-cache` | `FEW_NUMBA_JIT_CACHE` | `--(no-)numba-jit-cache` | True or False | Default: True |

(1) Values are cumulated between option sources, *i.e.* the final option contains all the values from the config file, the environment variable and the CLI option.

In command line contexts, the help message will usually only contain the options specific to the utility you are currently running.
To check if a utility is compatible with the previous CLI options, use the `-H` or `--config-help` argument to obtain the help message
corresponding to those options.

One may also disable reading options from the config file either by setting the `FEW_IGNORE_CFG_FILE` to a *Truthy* value (yes/on/true/1) or by using the `--ignore-config-file` argument.
Similarly, one may disable options from the environment using the `--ignore-env` CLI option (in command line contexts only).

In your program, you may access the values of these configuration option by accessing the global configuration:

```{eval-rst}
>>> import few
>>> cfg = few.get_config()
>>> cfg.log_level
30
>>> cfg.file_integrity_check
'once'
```

Unless stated otherwise, command-line arguments take precedence over environment variable which in turn take precedence over configuration file entries.

## Configuration setter

If you need to update configuration settings in a given script, or in an interactive Python context (terminal, notebook),
this can be done using the [*configuration setter*](few.core.globals.ConfigurationSetter).

```{important}
The Configuration Setter can only be used right after importing `few`.
As soon as any `few` entity makes use of a configuration option (for instance, when initializing
the first backend-accelerated object), the setter cannot be used anymore to change an option.
```

The *configuration setter* is accessed by `few.get_config_setter`and offers multiple methods to
customize configuration options. Note that these methods can be chained directly:

```{eval-rst}
.. testcode:: cfg-setter

    # import few
    # Access the setter
    setter = few.get_config_setter()

    # Use a single method
    setter.disable_file_download()

    # Chain methods
    setter.set_log_level(
        "debug"
    ).add_file_extra_paths("/tmp/few_data")
```

Options defined in the [*configuration setter*](few.core.globals.ConfigurationSetter) can be applied
immediately by calling the `finalize()` method like:

```{eval-rst}
.. testcode:: cfg-explicit-finalize

    import few
    # Access the setter, set an option and finalize options
    few.get_config_setter().set_log_level("info").finalize()
```

But if `finalize()` is not explicitly called, the options set will still be taken into account
automatically at a latter stage:

```{eval-rst}
.. testcode:: cfg-implicit-finalized

    import few
    # Set the log level
    few.get_config_setter().set_log_level("debug")

    # Build a FEW object
    amp = few.amplitude.models.SchwarzEccentricRomanAmplitude()

.. testoutput:: cfg-implicit-finalized

    ...
    ConfigInitialization: final configuration entries are
    ...
     log_level=10 (from: ConfigSource.SETTER)
    ...

```
