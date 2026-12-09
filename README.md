# few: FastEMRIWaveforms

[![Documentation Status](https://app.readthedocs.org/projects/fastemriwaveforms/badge/?version=latest)](https://fastemriwaveforms.readthedocs.io/en/latest/) [![DOI](https://zenodo.org/badge/223486766.svg)](https://doi.org/10.5281/zenodo.3969004) [![BHPToolkit](.github/badges/bhptoolkit.svg)](https://bhptoolkit.org/modules/FastEMRIWaveforms/) [![GitHub](https://img.shields.io/badge/GitHub-FastEMRIWaveforms-181717?logo=github)](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms)

``few`` is a modular framework for hardware-accelerated waveform generation for asymmetric-mass binaries, building upon numerical results from gravitational self-force theory.

**Documentation:** <https://fastemriwaveforms.readthedocs.io/en/latest/>

To reference FEW in your work, cite both the relevant publications in [this BibTeX file](PAPERS.bib) and the software's [Zenodo](https://zenodo.org/records/3969004) deposit. Thanks!
* Additional citations may be required depending on the specific functionality used; consult the `citation` attribute of the relevant class.  A comprehensive list of all citations is maintained in the [CITATION.cff](CITATION.cff) file.
* Required data products for waveform models will automatically download when required, and can be accessed directly on [Zenodo](https://zenodo.org/records/3981654).

## Installation

To install the latest release of `fastemriwaveforms` (add `--pre` for pre-releases):

```sh
# For CPU-only version
pip install fastemriwaveforms

# For GPU-enabled versions with CUDA 12.Y.Z
pip install fastemriwaveforms-cuda12x

# For GPU-enabled versions with CUDA 13.Y.Z
pip install fastemriwaveforms-cuda13x
```

Installation with `conda` is also supported:
```
conda install -c conda-forge fastemriwaveforms
```
which will detect the relevant CUDA version for your environment / hardware.

To build from source, e.g. for development, see the [installation guide](https://fastemriwaveforms.readthedocs.io/en/latest/user/install.html#install-from-source). On Apple Silicon, builds from source also include a `metal` backend that runs the time-domain mode summation on the GPU. It is never selected automatically: request it with `force_backend="metal"` (see the [Metal backend documentation](https://fastemriwaveforms.readthedocs.io/en/latest/user/backends.html#apple-metal-backend)).

## Quickstart

```py
  import numpy as np
  from few.waveform import GSFEccentricWaveform

  # Instantiate the model (once)
  waveform_model = GSFEccentricWaveform()

  # Build the waveform generator
  generator = waveform_model(
      dict(m1=1e6, m2=10.0, chi1=0.9, p=12.0, e=0.3, x=1.0,
            distance=1.0, theta=np.pi / 3),
      output_domain="td",
      trajectory_kwargs=dict(duration=1e6),  # seconds
  )

  # Generate time-domain waveform
  h = generator.get_polarisations(dt=10.0)  # h_plus - i h_cross
```

Upgrading from FEW v2? See the [migration guide](https://fastemriwaveforms.readthedocs.io/en/latest/user/migration.html).

Consult the [example notebooks](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/tree/master/examples/) for more detailed information on using FEW.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up a development environment, run the tests, build the documentation and submit a pull request.

## Contributors and Acknowledgements

* A (non-exhaustive) list of contributors to the `FEW` codebase can be found in [CONTRIBUTORS.md](CONTRIBUTORS.md).
* The initial research resulting in this code was supported by National Science Foundation under grant DGE-0948017 and the Chateaubriand Fellowship from the Office for Science \& Technology of the Embassy of France in the United States.
* It was also supported in part through the computational resources and staff contributions provided for the Quest/Grail high performance computing facility at Northwestern University.
