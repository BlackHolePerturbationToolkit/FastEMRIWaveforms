# Contributing to FastEMRIWaveforms

Thank you for your interest in contributing to FastEMRIWaveforms! This guide explains how to set up a development environment, check your changes, build the documentation and submit a pull request.

## Community and responsibility

We request that contributors adhere to the following guidelines:

- All interactions in this project are covered by the [Contributor Covenant, version 1.4](https://www.contributor-covenant.org/version/1/4/code-of-conduct/).
- FEW is distributed under the MIT licence. By contributing, you agree that your contribution is distributed under the same licence, and you are responsible for making sure you have the right to submit it.
- Contributions made with the help of generative AI tools are welcome, and are governed by our [AI policy](AI_POLICY.md). In short: you remain responsible for, and must be able to explain, everything you submit.
- If you contribute code or data, add yourself to [CONTRIBUTORS.md](CONTRIBUTORS.md) and to the `authors` list of [CITATION.cff](CITATION.cff).

## Scope of contributions

- Before starting work on a substantial change (a new model, a new dependency, or a change to the public API or to numerical results), please open an [issue](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/issues) to discuss it with the maintainers.
- Keep each pull request focused on one problem. Smaller pull requests are reviewed and merged much faster.
- Bug fixes should come with a test that fails without the fix.

## Development setup

To begin, fork the repository on GitHub, then clone your fork and add the main repository as the `upstream` remote:
  ```sh
  git clone https://github.com/<your-username>/FastEMRIWaveforms.git
  cd FastEMRIWaveforms
  git remote add upstream https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
  ```

Then, create a branch for your work from an up-to-date `master`:

```sh
git checkout master
git pull upstream master
git checkout -b my-feature
```

### Create a development environment

Developing FEW requires Python 3.12 or newer and a C++ compiler. To also develop the GPU backend, you need an NVIDIA GPU
with CUDA drivers (`nvidia-smi` should report CUDA 12 or newer) and the CUDA compiler `nvcc`.

We suggest using `conda`, which also provides the necessary compilers:

```sh
conda create -n few_dev -c conda-forge --override-channels python=3.12 cxx-compiler
conda activate few_dev
```

To build the GPU backend as well, see the from-source section of the [installation guide](https://fastemriwaveforms.readthedocs.io/en/latest/user/install.html#from-source). If the build fails, rerun it with `pip install -e '.[testing, doc]' -v -Cbuild.verbose=true -Clogging.level=INFO` to see the compiler output.

Install FEW from your clone in editable mode, together with the dependencies needed to run the tests and build the documentation:

```sh
pip install -e '.[testing, doc]'
```

Changes to the Python code in `src/` are picked up the next time `few` is imported, but changes to the C++/CUDA code are only picked up after reinstalling, unless you use the *rebuild editable* mode below.

#### Recompiling the backends automatically

If you work on the C++/CUDA code, the experimental [*rebuild* editable mode](https://scikit-build-core.readthedocs.io/en/latest/configuration/index.html#editable-installs) of scikit-build-core recompiles the backends when `few` loads them after a change. It needs the build dependencies to be installed beforehand:

```sh
pip install cython numpy scikit-build-core ninja cmake setuptools_scm
pip install --no-build-isolation -Ceditable.mode=redirect -Ceditable.rebuild=true \
    -Cbuild-dir=./build/editable -v -e '.[testing, doc]'
```

The build files are kept in `./build/editable`: do not delete that directory. Recompilation is silent by default, and only shows as a longer delay the first time a backend is loaded; set `SKBUILD_EDITABLE_VERBOSE=1` to see its output.

#### Using a devcontainer

If you use [VSCode](https://code.visualstudio.com/) with [Docker](https://www.docker.com/), the [Dev Containers](https://code.visualstudio.com/docs/devcontainers/containers) extension can set up a ready-made environment: run the `Dev Containers: Clone Repository in Container Volume` action on this repository. The container is based on Ubuntu 24.04 with GCC 14, and comes with a Python 3.12 virtualenv and pre-commit already set up. To build the CUDA backends in it, install the CUDA Toolkit with `CUDA_VERSION=<version> ./.devcontainer/install_cuda_toolkit.sh` (run the script without `CUDA_VERSION` to list the available versions). GPU support in the devcontainer has not been tested yet: please open an issue if you try it.

### Install the pre-commit hooks

FEW uses [pre-commit](https://pre-commit.com/) to check every commit (formatting and linting with [Ruff](https://docs.astral.sh/ruff/), YAML, CMake and `pyproject.toml` formatting, and more). Install it once in your environment:

```sh
pip install pre-commit
pre-commit install
```

The hooks then run on the staged files at each commit. When a hook fails, the commit is cancelled, and the hook has usually fixed the file for you: review the change, `git add` it and commit again. You can run the hooks without committing with `pre-commit run` (staged files) or `pre-commit run --all-files`. To commit work in progress without running them, use `git commit --no-verify`.

## Code style

- Python code is formatted and linted with Ruff through pre-commit.
- Do not use `print`; use the FEW logger (`few.get_logger()`) instead. Ruff will flag `print` calls.
- Document public classes and functions with docstrings: they are rendered in the API reference.
- Classes implementing published results should derive from `Citable` and declare their references, so that users know what to cite. See [Adding features](https://fastemriwaveforms.readthedocs.io/en/latest/dev/feat.html) for this and for adding compiled modules, data files and configuration options.

## Running the tests

Run the test suite from the root of the repository:

```sh
pytest                     # the default test selection
pytest tests/framework     # only the framework tests
pytest -n 4                # in parallel, with pytest-xdist installed
```

Tests marked `heavy` are skipped unless `--run-heavy` is given. If your change modifies the output of a model on purpose, the regression tests will fail; regenerate their reference data and explain the change in your commit message. The [testing guide](https://fastemriwaveforms.readthedocs.io/en/latest/dev/tests.html) describes how the suite is organised, how to run subsets of it (e.g. a single model), and how to add tests.

## Building the documentation

The documentation sources are in `docs/source`, written in Markdown (MyST) or reStructuredText. New pages must be added to a table of contents in `docs/source/index.rst`.

Building the documentation requires `pandoc` in addition to the `doc` dependencies installed above (with `conda`: `conda install -c conda-forge pandoc`). Then, from the root of the repository:

```sh
sphinx-build -b html docs/source docs/build
python -m http.server -d docs/build
```

and open <http://localhost:8000> in your browser.

The example notebooks in `examples/` are included as tutorials, and the documentation shows the outputs stored in them. As the notebooks are quite heavy, ReadTheDocs does not execute them. If you change a notebook, run it in full and commit it with its outputs.

The code examples embedded in the documentation are tested with:

```sh
sphinx-build -M doctest docs/source docs/build
```

When you open a pull request, a preview of the documentation is built on ReadTheDocs and linked in the pull request. See [Writing documentation](https://fastemriwaveforms.readthedocs.io/en/latest/dev/doc.html) for more details.

## Pull requests and review

1. Before opening a pull request, make sure that the pre-commit hooks and the tests pass, and that the documentation builds if you changed it.
2. Push your branch to your fork and open a pull request against `BlackHolePerturbationToolkit/FastEMRIWaveforms:master`. Describe what the change does and why, and link the related issue. Open a draft pull request if the work is not ready for review yet.
3. Continuous integration runs the tests on every pull request. Please address any failures, and reply to the reviewers' comments.
4. The maintainers will merge the pull request once it is approved and CI passes.
