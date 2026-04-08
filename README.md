# few: FastEMRIWaveforms

[![Documentation Status](https://app.readthedocs.org/projects/fastemriwaveforms/badge/?version=latest)](https://fastemriwaveforms.readthedocs.io/en/latest/)
[![DOI](https://zenodo.org/badge/223486766.svg)](https://doi.org/10.5281/zenodo.3969004)

This package contains a highly modular framework for the rapid generation of accurate extreme-mass-ratio inspiral (EMRI) waveforms. FEW combines a variety of separately accessible modules to construct EMRI waveform models for both CPUs and GPUs.

* Generally, the modules fall into four categories: trajectory, amplitudes, summation, and utilities. Please see the [documentation](https://fastemriwaveforms.readthedocs.io/en/latest) for further information on these modules.
* The code can be found on Github [here](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms).
* The data necessary for various modules in this package will automatically download the first time it is needed. If you would like to view the data, it can be found on [Zenodo](https://zenodo.org/records/3981654).
* The current and all past code release zip files can also be found on Zenodo [here](https://zenodo.org/records/3969004).

**Please see the [citation](#citation) section below for information on citing FEW.** This package is part of the [Black Hole Perturbation Toolkit](https://bhptoolkit.org/).

## Getting started

Detailed installation instructions can be found in the [documentation](https://fastemriwaveforms.readthedocs.io/en/latest/user/install.html).
Below is a quick set of instructions to install the FastEMRIWaveform package on CPUs and GPUs.

To install the latest version of `fastemriwaveforms` using `pip`, simply run:

```sh
# For CPU-only version
pip install fastemriwaveforms

# For GPU-enabled versions with CUDA 11.Y.Z
pip install fastemriwaveforms-cuda11x

# For GPU-enabled versions with CUDA 12.Y.Z
pip install fastemriwaveforms-cuda12x
```

To know your CUDA version, run the tool `nvidia-smi` in a terminal a check the CUDA version reported in the table header:

```sh
$ nvidia-smi
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
...
```

Alternatively, you may install `fastemriwaveforms` using conda (supported on Windows, macOS, and Linux), including its CUDA 12.x plugin (Linux only). The following practices are strongly recommended:

1. Ensure that your conda environment makes sole use of the `conda-forge` channel
2. Install `fastemriwaveforms` directly when building your conda environment, not afterwards

```sh
# For CPU-only version, on either Linux, macOS or Windows:
conda create --name few_cpu -c conda-forge --override-channels python=3.12 fastemriwaveforms
conda activate few_cpu

# For CUDA 12.x version, only on Linux
conda create --name few_cuda -c conda-forge --override-channels python=3.12 fastemriwaveforms-cuda12x
conda activate few_cuda
```

In a Python file or Jupyter notebook, import the package as follows:

```py3
import few
```

To verify the available backends, execute:

```py3
>>> for backend in ["cpu", "cuda11x", "cuda12x", "cuda", "gpu"]:
...     print(f" - Backend '{backend}': {"available" if few.has_backend(backend) else "unavailable"}")
 - Backend 'cpu': available
 - Backend 'cuda11x': unavailable
 - Backend 'cuda12x': unavailable
 - Backend 'cuda': unavailable
 - Backend 'gpu': unavailable
```

Note that the `cuda` backend is an alias for either `cuda11x` or `cuda12x`. If any is available, then the `cuda` backend is available.
Similarly, the `gpu` backend is (for now) an alias for `cuda`.

If you expected a backend to be available but it is not, run the following command to obtain an error
message which can guide you to fix this issue:

```py3
>>> import few
>>> few.get_backend("cuda12x")
ModuleNotFoundError: No module named 'few_backend_cuda12x'

The above exception was the direct cause of the following exception:
...

few.cutils.BackendNotInstalled: The 'cuda12x' backend is not installed.

The above exception was the direct cause of the following exception:
...

few.cutils.MissingDependencies: FastEMRIWaveforms CUDA plugin is missing.
    If you are using few in an environment managed using pip, run:
        $ pip install fastemriwaveforms-cuda12x

The above exception was the direct cause of the following exception:
...

few.cutils.BackendAccessException: Backend 'cuda12x' is unavailable. See previous error messages.
```

Once FEW is properly configured and the required backends are available, consult the [example notebooks](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/tree/master/examples/) to begin using the software.

## Installing from sources

### Prerequisites

To install this software from source, you will need:

- A C++ compiler (g++, clang++, ...)
- A Python version supported by [scikit-build-core](https://github.com/scikit-build/scikit-build-core) (>=3.7 as of Jan. 2025)

Certain installation steps require the external `LAPACK` library and its C bindings (provided by `LAPACKE`).
If these libraries and their header files (particularly `lapacke.h`) are present on your system, they will be detected and used automatically. For non-standard installation locations, refer to the options below.
By default, if `LAPACKE` is unavailable, the installation process will automatically download its sources and incorporate them into the compilation. While this extends installation time, it ensures successful compilation.

To enable GPU support, the NVIDIA CUDA Compiler (`nvcc`) must be available in your system PATH, along with the
[CUDA toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) (including the
`CUDA Runtime Library`, `cuBLAS`, and `cuSPARSE` libraries).

A set of supporting data files is required for complete functionality. These files are automatically downloaded upon first use. Most files are under 10 MB; however, a 100 MB file is required for slow-motion waveforms and bicubic amplitude interpolation. This file is downloaded only when these specific modules are executed. All files are hosted on the [Black Hole Perturbation Toolkit Download Server](https://download.bhptoolkit.org/few/data).

### Installation instructions using conda

We recommend installing FEW via conda to ensure all compilers are contained within a single environment.
First, clone the repository:

```
git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
cd FastEMRIWaveforms
```

Create an environment (these instructions are platform-agnostic; however, platform-specific adjustments may be required—refer to the
[detailed installation documentation](https://fastemriwaveforms.readthedocs.io/en/latest/user/install.html) for more information):

```
conda create -n few_env -y -c conda-forge --override-channels |
    cxx-compiler pkgconfig conda-forge/label/lapack_rc::liblapacke
```

Activate the environment:

```
conda activate few_env
```

Then install the package locally for development:
```
pip install -e '.[dev, testing]'
```

### Installation instructions on GPU systems (Linux)

The following instructions describe the installation of FastEMRIWaveforms on GPU systems with Linux:

```sh
conda create -n few_env -c conda-forge fastemriwaveforms-cuda12x python=3.12
conda activate few_env
```

Verify the installation by executing Python:
```python
import few
few.get_backend("cuda12x")
```

### Executing the installation

To initiate a from-source installation, verify that all prerequisites are met, clone the repository, and execute the `pip install` command:

```sh
# Clone the repository
git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
cd FastEMRIWaveforms

# Run the install
pip install .
```

If installation fails, consult the [detailed installation documentation](https://fastemriwaveforms.readthedocs.io/en/latest/user/install.html). Should the issue persist, open a GitHub issue in the [repository](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/issues) or contact the development team.



### Running Tests

The test suite requires additional dependencies not installed by default. To enable testing, add the `[testing]` label when installing FEW. For example:

```sh
# For CPU-only version with testing enabled
pip install fastemriwaveforms[testing]

# For GPU version with CUDA 12.Y and testing enabled
pip install fastemriwaveforms-cuda12x[testing]

# For from-source install with testing enabled
git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
cd FastEMRIWaveforms
pip install '.[testing]'
```

To execute the tests, navigate to the FEW source directory in a terminal and run the `unittest` module in discovery mode:

```sh
$ git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
$ cd FastEMRIWaveforms
$ python -m few.tests  # or "python -m unittest discover"
...
----------------------------------------------------------------------
Ran 20 tests in 71.514s
OK
```

### Installation on ARM64 Architecture

Installation failures on ARM64-based systems may result from the build system failing to automatically detect the compiler.

```
Building wheels for collected packages: fastemriwaveforms
  Building editable for fastemriwaveforms (pyproject.toml) ... error
  error: subprocess-exited-with-error
  
  × Building editable for fastemriwaveforms (pyproject.toml) did not run successfully.
  │ exit code: 1
  ╰─> [19 lines of output]
      *** scikit-build-core 0.12.2 using CMake 4.3.1 (editable)
      *** Configuring CMake...
      2026-04-08 16:53:42,315 - scikit_build_core - WARNING - Unsupported CMAKE_ARGS ignored: -DCMAKE_BUILD_TYPE=Release
      fatal error: lipo: can't open input file: ninja (No such file or directory)
      2026-04-08 16:53:43,449 - scikit_build_core - WARNING - Unsupported CMAKE_ARGS ignored: -DCMAKE_BUILD_TYPE=Release
      loading initial cache file /var/folders/78/stbtx34d7vj939lq8bmh39wrx379gb/T/tmpmu9ql0ir/build/CMakeInit.txt
      CMake Error at /private/var/folders/78/stbtx34d7vj939lq8bmh39wrx379gb/T/pip-build-env-zkr3orcy/normal/lib/python3.12/site-packages/cmake/data/share/cmake-4.3/Modules/CMakeDetermineCXXCompiler.cmake:47 (message):
        Could not find the compiler specified in the environment variable CXX:
      
        x86_64-apple-darwin13.4.0-clang++.
      
      Call Stack (most recent call first):
        CMakeLists.txt:9 (project)
      
      
      CMake Error: CMAKE_CXX_COMPILER not set, after EnableLanguage
      -- Configuring incomplete, errors occurred!
      
      *** CMake configuration failed
      [end of output]
  
  note: This error originates from a subprocess, and is likely not a problem with pip.
  ERROR: Failed building editable for fastemriwaveforms
Failed to build fastemriwaveforms
error: failed-wheel-build-for-install

× Failed to build installable wheels for some pyproject.toml based projects
╰─> fastemriwaveforms
```

A recommended solution is to install the appropriate compilers via conda and configure the environment variables as follows:
```
conda install conda-forge::clang_osx-arm64 conda-forge::clangxx_osx-arm64 -y
export CC=$(which clang)
export CXX=$(which clang++)
export CFLAGS="-march=native"
export CXXFLAGS="-march=native"
```
Then retry the installation.


## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct, and the process for submitting pull requests to us.

To develop FEW and generate documentation, install the package from source in editable mode with the `[dev]` label:

```
$ git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
$ cd FastEMRIWaveforms
pip install -e '.[dev, testing]'
```

This command installs the requisite packages for documentation generation (`sphinx`, `pypandoc`, `sphinx_rtd_theme`, `nbsphinx`) and test execution.

Documentation source files are located in `docs/source`. To compile the documentation locally, navigate to the `docs` directory and execute `make html`.

## Versioning

The project adheres to [Semantic Versioning](http://semver.org/). All available versions are listed in the [repository tags](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/tags).

## Contributors

A (non-exhaustive) list of contributors to the FEW code can be found in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

When using FEW, cite both the associated publications and the software itself on [Zenodo](https://zenodo.org/records/3969004).
Prepared references are provided in [PAPERS.bib](PAPERS.bib). Additional papers may require citation depending on specific classes employed. For such instances, consult the `citation` attribute of the relevant class. A comprehensive list of all citations is maintained in the [CITATION.cff](CITATION.cff) file.

## Acknowledgments

* This research resulting in this code was supported by National Science Foundation under grant DGE-0948017 and the Chateaubriand Fellowship from the Office for Science \& Technology of the Embassy of France in the United States.
* It was also supported in part through the computational resources and staff contributions provided for the Quest/Grail high performance computing facility at Northwestern University.
