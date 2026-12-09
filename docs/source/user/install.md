# Installation guide

## Install released version

FEW is distributed on PyPI:

```sh
# For CPU-only version
pip install fastemriwaveforms

# For GPU-enabled versions with CUDA 12.Y.Z
pip install fastemriwaveforms-cuda12x

# For GPU-enabled versions with CUDA 13.Y.Z
pip install fastemriwaveforms-cuda13x
```

Choose the GPU package matching the CUDA version reported by `nvidia-smi`. Nothing will happen if
you install the wrong one, but you will not be able to use the GPU backend.

FEW is also distributed on conda-forge, and `conda` installs the GPU backend matching your
environment and hardware if one is available:

```sh
conda create -n few_env -c conda-forge --override-channels python=3.12 fastemriwaveforms
```

:::{note}
No Windows wheels are published on PyPI: on Windows, install FEW with `conda` (CPU backend only),
or [from source](#install-from-source) in a `conda` environment.
:::

## Install from source

To install FEW from source, follow these steps:

1. **Clone the repository:**
  ```sh
  git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
  cd FastEMRIWaveforms
  ```

2. **(Optional) Checkout a specific release:**
  ```sh
  git checkout v{{ few_short_version }}
  ```

3. **Create and activate a specific environment:**
  - If you use `conda`, create a new environment named `few_env` with the required
    compilers and libraries:
    ```sh
    conda create -n few_env python=3.12 cxx-compiler
    conda activate few_env
    ```
  - If you prefer `virtualenv`, create a virtual environment; your environment will
    need a C++ compiler:
    ```sh
    python3 -m venv few_env
    source few_env/bin/activate
    ```

4. **Install FEW in editable mode:**
  ```sh
  pip install -e '.[testing]'
  ```

  - To enable GPU support (if available), add the CMake option and install manually
    the required GPU dependencies:
    ```sh
    pip install -e '.[testing]' --config-settings=cmake.define.FEW_WITH_GPU=ON
    pip install cupy-cuda12x 'nvidia-cuda-runtime-cu12==12.4.*' # Replace 12.4 by the CUDA driver version returned by nvidia-smi, keep the '.*' at the end
    # With a CUDA 13 driver, use instead (NVIDIA dropped the '-cuXX' suffix in CUDA 13):
    pip install cupy-cuda13x 'nvidia-cuda-runtime==13.*'
    ```

  - Many options can be passed to the `pip install` command, see [below](#advanced-installation-options)
    for more details.

5. **(Optional) For advanced debugging, in case of compilation errors, add:**
  ```sh
  pip install -e . -v -Cbuild.verbose=true -Clogging.level=INFO
  ```

This will build and install FEW from source, allowing you to modify the code and
have changes reflected immediately in your environment.

### On macOS

On Apple Silicon, a from-source build also includes the `metal` backend, which
runs the time-domain mode summation on the GPU (see the
[backends documentation](backends.md#apple-metal-backend)). It needs no extra
dependency, and can be left out with
`--config-settings=cmake.define.FEW_WITH_METAL=OFF`. To check that it works:

```sh
python -m few.tests -k metal
```

## Configure file storage

To configure where FEW stores its required data files, you need to create a
configuration file specifying the storage directory. The location and content of
this file depend on your operating system:

- **Linux:** `~/.config/few.ini`
- **Mac OS:** `~/Library/Application Support/few.ini`
- **Windows:** `%APPDATA%\few.ini`

For example, on Linux, the following stores the files in `~/few_files` (the storage directory
must already exist, and environment variables such as `${USER}` are not expanded in `few.ini`,
so the heredoc below lets the shell substitute `${HOME}` when writing the file):

```sh
mkdir -p ${HOME}/few_files
cat << EOC > ~/.config/few.ini
[few]
file-storage-dir=${HOME}/few_files
EOC
```

Missing files are downloaded into the `download` subdirectory of the storage directory, and both
directories are searched for files, so they do not need to be listed in `file-extra-paths`.

:::{seealso}
Available options and their descriptions can be found [here](cfg.md#summary-of-configuration-options).
:::

After creating the configuration file, you can pre-download all the files needed
by the tests with:

```sh
few_files fetch --tag testfile
```

This includes the Kerr amplitude data, which takes several GB of disk space.

## Test FEW is working correctly

To verify your installation, run the test suite shipped with FEW (with the `testing` extra installed) in the
environment where FEW is installed:

```sh
python -m few.tests
```

See the [testing guide](../dev/tests.md) for the available options, e.g. to choose the backends that are tested.

## Cluster-specific installation instructions

### On CNES cluster, with GPU and jupyter hub supports

To install FEW on the CNES cluster, you need to use a GPU node in an interactive
session. Following instructions assume you have access to the `lisa` project but
can be easily adapted to any other project you have access to.


First, log into the TREX cluster and request an interactive session on a GPU node:

```sh
# Here with the "lisa" project and a session of 1h
$ sinter -A lisa -p gpu_std -q gpu_all --gpus 1 --time=01:00:00 --pty bash
```

On the GPU node, load the `conda` module and create a new conda environment named `few_env`,
then activate it:

```sh
$ module load conda/24.3.0
$ conda create -n few_env -c conda-forge --override-channels python=3.12
$ conda activate few_env
```

Load the `nvhpc` module to access the CUDA compiler, as well as the `cuda` module:
```sh
(few_env) $ module load cuda/12.4.1
(few_env) $ module load nvhpc/22.9
```

Then follow the instructions for from-source installation as [described above](#install-from-source)
but replace the `pip install` command with:

```sh
(few_env) $ CXX=g++ CC=gcc pip install -e '.[testing]' --config-settings=cmake.define.FEW_WITH_GPU=ON
```

#### Configure file storage

As [explained previously](#configure-file-storage), it is advised
to create a configuration file to specify where the files should be downloaded.
Use a high-volumetry storage space for that purpose,
like [project shared-spaces on `/work/`](https://hpc.pages.cnes.fr/wiki-hpc-sphinx/page-stockage-work.html)
If you have access to the LISA project, you can for example use the following:

```sh
$ mkdir -p /work/LISA/${USER}/few_files
# Write FEW configuration into ~/.config/few.ini
$ cat << EOC > ~/.config/few.ini
[few]
file-storage-dir=/work/LISA/${USER}/few_files
EOC
```

#### Make the conda environment available as a Jupyter Hub kernel

After ensuring that `few` is working as expected, enable support for Jupyter Hub.
First install `ipykernel` and declare a new kernel named `few_env`:

```sh
(few_env) $ conda install ipykernel
(few_env) $ python -m ipykernel install --user --name few_env
Installed kernelspec few_env in ~/.local/share/jupyter/kernels/few_env
```

Next, create a python wrapper to preload the modules in the Python context:

```sh
(few_env) $ python_wrapper_path=$(dirname $(which python))/wpython
(few_env)$ cat << EOC > ${python_wrapper_path}
#!/bin/bash

# Load the necessary modules
module load cuda/12.4.1
module load nvhpc/22.9

# Run the python command
$(which python) \$@
EOC

$ chmod +x ${python_wrapper_path}
```

And change the kernel start command to use this wrapper: edit the file `~/.local/share/jupyter/kernels/few_env/kernel.json` and
replace the first item in the `argv` field by replacing `.../bin/python` with `.../bin/wpython`.

Now, when connected to the CNES Jupyter Hub, you
should have access to the `few_env` kernel and FEW should work correctly in it.

### On the CC-IN2P3 cluster with GPU support

First log into the CC-IN2P3 cluster and request an interactive session on a GPU node:

```sh
# Here a 2h session with 64GB of RAM
$ srun -p gpu_interactive -t 0-02:00 --mem 64G --gres=gpu:v100:1 --pty bash -i
```

All installation methods described [above](#install-released-version)
are available on the CC-IN2P3 cluster but need little adjustments.

- For a **conda installation**, you can use the `anaconda` module available on the cluster.
  Load it and create a new environment named `few_env` with `fastemriwaveforms`:

  ```sh
  $ module load Programming_Languages/anaconda/3.11
  $ conda create -n few_env -c conda-forge --override-channels \
      python=3.13 fastemriwaveforms
  $ conda activate few_env
  ```

- From a **pip installation**, you can use the `Programming_Languages/python/3.12.2` module
  available on the cluster. Load it and create a new virtual environment named `few_env`:

  ```sh
  $ module load Programming_Languages/python/3.12.2
  $ python -m venv few_env
  $ source ./few_env/bin/activate
  $ pip install fastemriwaveforms-cuda12x
  ```

- For a **from-source installation**, follow the instructions from [above](#install-from-source)
  but first load the `nvhpc` module to get access to the CUDA compilers and use
  the following `pip install` command:

  ```sh
  # Create and activate a conda or venv environment named `few_env`
  (few_env) $ module load HPC_GPU/nvhpc/24.5  # Load the NVHPC module
  # ... Clone sources
  (few_env) $ CXX=g++ CC=gcc pip install -e '.[testing]' \
                  --config-settings=cmake.define.FEW_WITH_GPU=ON
  ```

On this cluster, it is recommended to configure the file storage directory
to a large storage volume you have access to, such as `/sps/lisaf/${USER}/few_files`.
(you may use any large storage volume
[you have access to](https://doc.cc.in2p3.fr/fr/Data-storage/storage-areas.html)).

You can do this by creating a configuration file in `~/.config/few.ini`
[as explained before](#configure-file-storage):

```sh
(few_env) $ cat << EOC > ~/.config/few.ini
[few]
file-storage-dir=/sps/lisaf/${USER}/few_files
file-download-dir=/sps/lisaf/${USER}/few_files
EOC
(few_env) $ mkdir /sps/lisaf/${USER}/few_files
```

#### Enable the Jupyter Hub kernel

If you installed FEW in a conda environment, you may enable support for
[Jupyter Hub](https://notebook.cc.in2p3.fr/) by first adding the `ipykernel` package
and then declaring a new kernel named `few_env`:

```sh
(few_env) $ conda install -c conda-forge --override-channels ipykernel
(few_env) $ python -m ipykernel install --user --name few_env
Installed kernelspec few_env in ~/.local/share/jupyter/kernels/few_env
```

Next, create a python wrapper to preload the modules in the Python context:

```sh
(few_env) $ python_wrapper_path=$(dirname $(which python))/wpython
(few_env) $ cat << EOC > ${python_wrapper_path}
#!/bin/bash
# Load the necessary modules
source /usr/share/Modules/init/bash
module load Programming_Languages/anaconda/3.11

conda activate few_env

unset PYTHONPATH

# Run the python command
exec $(which python) \$@
EOC
$ chmod +x ${python_wrapper_path}
```

And change the kernel start command to use this wrapper: edit the file
`~/.local/share/jupyter/kernels/few_env/kernel.json` and replace the first item
in the `argv` field by replacing `.../bin/python` with `.../bin/wpython`.

The kernel should be available in the Jupyter Hub interface and FEW should
work correctly in this environment.

## Advanced installation options

Many options are available to change the installation behaviour. These can be set by adding `--config-settings=cmake.define.OPTION_NAME=OPTION_VALUE` to the `pip` command. Available options are:

- `FEW_WITH_GPU=ON|OFF|[AUTO]`: Whether GPU-support must be enabled
  - `ON`: Forcefully enable GPU support (install will fail if GPU prerequisites are not met)
  - `OFF`: Disable GPU support
  - `AUTO` (default): Check whether `nvcc` and the `CUDA Toolkit` are available in environment and enable/disable GPU support accordingly.
- `FEW_WITH_METAL=ON|OFF`: Whether to build the Apple Metal backend. Defaults to `ON` on Apple Silicon Macs and `OFF`
  elsewhere.
- `FEW_CUDA_ARCH`: List of CUDA architectures that will be targeted by the CUDA compiler using [CMake CUDA_ARCHITECTURES](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html) syntax. (Default = `all`).
- `FEW_WARNINGS_AS_ERRORS=ON|[OFF]`: Compile the hand-written sources of the CPU, GPU and Metal backends with `-Wall`
  and make their warnings fail the build: those of GCC or Clang, and those of `nvcc` and its host compiler. Code generated
  by Cython is left out, as are `nvcc`'s warnings about deprecated GPU architectures, which `FEW_CUDA_ARCH=all` can
  select. With another C++ compiler, its warnings stay warnings. The CI jobs turn it on to keep the build free of
  warnings. (Default = `OFF`).

Example of custom install with specific options to forcefully enable GPU support with support for the host's GPU only (`native` architecture):

```sh
pip install . \
  --config-settings=cmake.define.FEW_WITH_GPU=ON \
  --config-settings=cmake.define.FEW_CUDA_ARCH="native"
```

If GPU support is enabled (explicitly or by the `AUTO` mode), also install CuPy and the CUDA runtime as explained in the
[from-source instructions](#install-from-source).
