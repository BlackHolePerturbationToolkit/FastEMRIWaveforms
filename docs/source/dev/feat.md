# Adding features

## Add a new module to CPU and CUDA backends

The CPU and CUDA backends share the same set of compiled modules, each built from a Cython wrapper in `src/few/cutils/`:

| Module | Cython wrapper | Source | Content |
|---|---|---|---|
| `pyAAK` | `gpuAAKWrap.pyx` | `gpuAAK.cu` | AAK waveform summation |
| `pyAmpInterp` | `pyampinterp.pyx` | `AmpInterpKernels.cu`, `AmpInterpWrappers.cu` | Amplitude interpolation |
| `pyinterp` | `pyinterp.pyx` | `interpolate.cu` | Spline construction and interpolated mode summation |
| `pymatmul` | `pymatmul.pyx` | `matmul.cu` | ROMAN network amplitude evaluation |

The `metal` backend has a single compiled module of its own, `pyinterp` built from `pymetal.pyx` and `metal_sum.mm`
(see [below](#add-a-kernel-to-the-metal-backend)).

To add a new module to these backends, first define the core code of that module in a CUDA source file in `src/few/cutils/newmodule.cu` by making sure that
the file can be compiled in both C++ and CUDA modes, and define a Cython file wrapping the main functions of that module `module.pyx`.
Actual file naming is not important here.

The compiled module will have to be declared in `src/few/cutils/CMakeLists.txt` by adding a new section similar to those that start with the headers of the form

```
# ----------------
# --- pymatmul ---
# ----------------
```

See [here](deploy.md#understanding-the-cmake-compilation-mechanism) for details about the compilations detailed in those sections.

Finally, expose the functions of the new module through the backends in `src/few/cutils/__init__.py`: declare them
as fields of the `BackendMethods` class, and import them in `CpuBackend.cpu_methods_loader` and
`_CudaMajorBackend.module_loader`.

## Add a kernel to the Metal backend

The `metal` backend (`few.cutils.MetalBackend`) is a hybrid backend for Apple Silicon: it uses NumPy arrays and the
compiled modules of the CPU backend, and replaces only some of their methods with GPU kernels running through Metal. Built on macOS only, and never selected automatically.

To add a kernel:

1. Add the kernel to `metal_source` in a `.mm` file, and its host function to the C interface;
2. Wrap it in `pymetal.pyx`, matching the signature of the CPU method it replaces;
3. Declare any new source file in `src/few/cutils/CMakeLists.txt`, in the
   `if(FEW_WITH_METAL)` block;
4. In `MetalBackend.__init__` (`src/few/cutils/__init__.py`), replace the corresponding entry of the CPU `methods`
   with the Metal one, falling back to the CPU method for the cases the kernel does not support;
5. Add tests comparing the kernel with the CPU method to `tests/framework/test_metal_backend.py`.

Metal has no double-precision arithmetic: kernels need a single-precision version, and a double-single (pairs of
floats) version if double precision is required.

## Add a *Citable* class

The FastEMRIWaveforms package offers a *citation* framework so that you can specify which articles should
be cited by a user of a class you implemented.

The first step is to declare your article in [CITATION.cff](../CITATION) in the `references:` section.
You can then implement your class as deriving from [Citable](few.core.citations.Citable) and implement the
class method `module_references()`. To handle the case where one parent class also derivates from
[Citable](few.core.citations.Citable), it is best practice to always add your references to the parent classes
references:

```py3
from few.core.citations import Citable, REFERENCE

class MyOwnClass(Citable):

    @classmethod
    def module_references(cls):
        return ["my_ref_abbreviation"] + super().module_references()
```

You may also add your reference abbreviation in the [REFERENCE](few.core.citations.REFERENCE) enum and then
return `[REFERENCE.REF_NAME] + super().module_references()` to alias your article with shortcut easier to remember
than the abbreviation used in the [CITATION.cff](../CITATION) file.

The citations related to your class can then be queried by running in a terminal:

```bash
$ few_citations few.amplitude.models.KerrEccentricInterpAmplitude  # replace by your class module and name
@article{Chapman-Bird:2025xtd,
  author        = "Chapman-Bird, Christian E. A. and Speri, Lorenzo and Nasipak, Zachary and Burke, Ollie and Katz, Michael L. and Santini, Alessandro and Kejriwal, Shubham and Lynch, Philip and Mathews, Josh and Khalvati, Hassan and Thompson, Jonathan E. and Isoyama, Soichiro and Hughes, Scott A. and Warburton, Niels and Chua, Alvin J. K. and Pigou, Maxime",
  title         = "{The Fast and the Frame-Dragging: Efficient waveforms for asymmetric-mass eccentric equatorial inspirals into rapidly-spinning black holes}",
  year          = "2025",
  month         = "6",
  doi           = "10.48550/arXiv.2506.09470",
  archivePrefix = "arXiv",
  eprint        = "2506.09470",
  primaryClass  = "gr-qc"
}

@article{Chua:2020stf,
  author        = "Chua, Alvin J. K. and Katz, Michael L. and Warburton, Niels and Hughes, Scott A.",
  title         = "{Rapid Generation of Fully Relativistic Extreme-Mass-Ratio-Inspiral Waveform Templates for LISA Data Analysis}",
  journal       = "Physical Review Letters",
  volume        = "126",
  year          = "2021",
  month         = "2",
  number        = "5",
  publisher     = "American Physical Society",
  pages         = "051102",
  issn          = "1079-7114",
  doi           = "10.1103/PhysRevLett.126.051102",
  archivePrefix = "arXiv",
  eprint        = "2008.06071",
  primaryClass  = "gr-qc"
}

@article{Katz:2021yft,
  author        = "Katz, Michael L. and Chua, Alvin J. K. and Speri, Lorenzo and Warburton, Niels and Hughes, Scott A.",
  title         = "{Fast extreme-mass-ratio-inspiral waveforms: New tools for millihertz gravitational-wave data analysis}",
  journal       = "Physical Review D",
  volume        = "104",
  year          = "2021",
  month         = "9",
  number        = "6",
  publisher     = "American Physical Society",
  pages         = "064047",
  issn          = "2470-0029",
  doi           = "10.1103/physrevd.104.064047",
  archivePrefix = "arXiv",
  eprint        = "2104.04582",
  primaryClass  = "gr-qc"
}

@software{FastEMRIWaveforms,
  author     = "Akcay, Sarp and Burke, Ollie and Chapman-Bird, Christian and Chua, Alvin J. K. and Cui, Yaxin and Depoorter, Bert and Fujita, Ryuichi and Gamboa, Aldo and Honet, Loïc and Hughes, Scott and Isoyama, Soichiro and Katz, Michael and Keijzer, Robrecht and Kejriwal, Shubham and Leather, Benjamin and Lynch, Philip and Mathews, Josh and Meus, Maurice and Nasipak, Zachary and Pigou, Maxime and Pound, Adam and Raha, Rohan and Rizzo, Monica and Speri, Lorenzo and Thompson, Jonathan and Tiwari, Abhishek and Trestini, David and Warburton, Niels and Wardell, Barry and Whittall, Christopher",
  title      = "{FastEMRIWaveforms}",
  license    = "MIT",
  url        = "https://fastemriwaveforms.readthedocs.io/",
  repository = "https://zenodo.org/records/3969004",
  doi        = "10.5281/zenodo.3969004"
}
```

You may also query the citations directly on an instance of your class:

```py3
>>> foo = MyOwnClass()
>>> print(foo.citation())
...
@software{FastEMRIWaveforms,
  author     = "Akcay, Sarp and Burke, Ollie and Chapman-Bird, Christian and Chua, Alvin J. K. and Cui, Yaxin and Depoorter, Bert and Fujita, Ryuichi and Gamboa, Aldo and Honet, Loïc and Hughes, Scott and Isoyama, Soichiro and Katz, Michael and Keijzer, Robrecht and Kejriwal, Shubham and Leather, Benjamin and Lynch, Philip and Mathews, Josh and Meus, Maurice and Nasipak, Zachary and Pigou, Maxime and Pound, Adam and Raha, Rohan and Rizzo, Monica and Speri, Lorenzo and Thompson, Jonathan and Tiwari, Abhishek and Trestini, David and Warburton, Niels and Wardell, Barry and Whittall, Christopher",
  title      = "{FastEMRIWaveforms}",
  license    = "MIT",
  url        = "https://fastemriwaveforms.readthedocs.io/",
  repository = "https://zenodo.org/records/3969004",
  doi        = "10.5281/zenodo.3969004"
}
```

## Implement access to a file

The FastEMRIWaveforms contain a [File Manager](few.core.files.FileManager) utility to simplify access to
files in a way configurable through [configuration options](../user/files.md).

This file manager should be used to:

- Read a downloadable file
- Obtain the path to a write-only file (which should be located in the [storage directory](../user/files.md#file_storage_path))

### Declare a new downloadable file

If you implement a class which requires access to a large file, the recommended approach is to

1. Upload that file to a publicly available storage repository
2. Declare the file in the [FileRegistry](few.core.files.FileRegistry) by editing `src/few/core/files/registry.yml`
  - If the public repository you are using is not declared yet, add it to the `repositories` section
  - Declare your file in the `files` section by defining:
    - its name (will be used to build the file URL from the `url_pattern` declared with the repository, and to access the file from the file manager)
    - its repository(-ies)
    - its SHA256 checksum (use the command `sha256sum /path/to/file` to generate its checksum)

Once this is done, the file can be accessed automatically using its path:

```py3
from few import get_file_manager
file_path = get_file_manager().get_file("filename")

with open(file_path, "r") as fp:
    ...  # Do anything with the file
```

or directly open it through the FileManager open method:

```py3
from few import get_file_manager

with get_file_manager().open("filename", "r") as fp:
    ...  # Do anything with the file
```

The approach to use depends on whether you need the file path itself (to open it through `h5py` for example), or if you'll directly open it.

If the file is not locally present in one of the file manager search paths, it will be first downloaded automatically.

### Obtain path to an output file

If you need to write a result file, multiple options are possible:

- Use an absolute path:

```py3
with open("/my/absolute/path/filename", "w") as fp:
  ...
```

- Use a path relative to current working directory (not advised):

```py3
with open("relative_path/filename", "w") as fp:
  ...
```

- Use a relative path, or only filename, relative to the file manager storage path:

```py3
import few

with few.get_file_manager().open("filename", "w") as fp:
  ...
```

## Add a configuration option

FEW offers a [centralized configuration management](../user/cfg.md#configuration-options) which is meant to be highly customizable.

To add a new configuration option, one simply needs to declare it by adding
a new [Entry](few.core.config.ConfigEntry) in the [`config_entries`](few.core.config.Configuration.config_entries) method of the [Configuration](few.core.config.Configuration) class in `src/few/core/config.py`.

Each configuration entry is defined by:

- `label`: attribute name of that entry associated to the configuration (final value will be accessible as `few.get_config().label`)
- `description`: short description, can be used in CLI help message for example
- `type`: python datatype of this entry
- `default`: default value, must be of the type defined in `type`
- `cfg_entry` (optional): name of the configuration entry in the FEW config file, if not provided, this entry is not affected by the configuration file
- `env_var` (optional): environment variable whose value, if defined, will affect this configuration entry. Note that the variable name will be automatically prefixed with `FEW_`, so set `MYCFG` to have the variable `FEW_MYCFG` affect your entry.
- `cli_flags` (optional): list of command-line parameter flags (e.g. `-x`, `--my-option`, ...) associated to the configuration entry
- `cli_kwargs` (optional, ignored if `cli_flags` not set): dict of keyword arguments accepted by [argparse.ArgumentParser.add_argument](argparse.ArgumentParser.add_argument) to customize the way CLI parameters are parsed for this entry
- `convert` (optional): function that can take a [str](str) (and optionally other types) as input, and convert it to a value of type given by the `type`
- `validate` (optional): function that can take a value of type `type` and return `True` if the value if a valid one for this entry, and `False` otherwise

It is also strongly advised to declare the entry as a class attribute
in the header of the [Configuration](few.core.config.Configuration) class.

Finally, configuration options can be modified via the [ConfigurationSetter](few.core.globals.ConfigurationSetter) as [detailed here](../user/cfg.md#configuration-setter).
It is therefore advised to also add a new method to that class (defined in `src/few/core/globals.py`) to make your configuration option
tunable via this method.

The list of action to take to add a new configuration option is thus:

- [ ] Add the new entry to the [`config_entries`](few.core.config.Configuration.config_entries) method of the [Configuration](few.core.config.Configuration) class in `src/few/core/config.py`.
- [ ] Add the new option as a class attribute in the header of the [Configuration](few.core.config.Configuration) class
- [ ] Add a method to tune the option to the [ConfigurationSetter](few.core.globals.ConfigurationSetter)
- [ ] Add documentation for that option in `docs/source/user/cfg.md`


## Adding log messages

The recommended way to print messages in FEW is to use the package [logger](logging.Logger).
[pre-commit](../CONTRIBUTING.md#install-the-pre-commit-hooks) will, by default, complain about the use of {py:func}`print` statements which should be replaced by calls to the logger methods:

- `few_logger.debug(message)`: should contain detailed information about the inner workings of a piece of code to guide a user or developer during debugging phases
- `few_logger.info(message)`: should replace most print statements directed to the user
- `few_logger.warning(message)`: should warn the user about unexpected states which are recoverable
- `few_logger.error(message)`: should warn the user about unexpected state which are unrecoverable

The FEW logger is accessible by:

```py3
import few

few_logger = few.get_logger()

def myfunction():
  few_logger.debug("Now executing myfunction()")
```

The logger is defined to output `debug` and `info` messages to the standard output `stdout`, while `warning` and `error` messages are sent to the standard error `stderr`.
You may customize this behavior by clearing the logger `handlers` and adding your own. See the [logging](logging) package documentation for references.
