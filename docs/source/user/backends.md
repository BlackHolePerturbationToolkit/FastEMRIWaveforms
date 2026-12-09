# Backends

Backends are plugin-like entities which can be used to delegate heavy computations to specific hardware like GPUs.
By default, FEW will try to use the best available backend for each class that the user instantiates. It is however
possible to enforce or prevent the use of specific backends through the `enabled_backends`
[configuration option](cfg.md#summary-of-configuration-options).

The list of available backends is:

- `cpu`: Use the CPU itself for accelerated computations
- `cuda12x`: Use a NVIDIA GPU with CUDA 12.x drivers
- `cuda13x`: Use a NVIDIA GPU with CUDA 13.x drivers
- `metal`: Use the GPU of an Apple Silicon Mac

By default, all these backends can be used provided they are installed and have required software and hardware available.
A class that supports only CPU will only attempt to use the `cpu` backend, whilst a class with hybrid GPU/CPU support will
(usually) first attempt to use a CUDA backend (`cuda13x`, then `cuda12x`), in case of failure it will fallback to
the `cpu` one.

When setting the `enabled_backends` option, all items present in that list will be loaded (and FEW will fail initializing
if any in not loadable) while other items will be strictly disabled.

Example:

- On a computer with only a CPU, setting `enabled_backends = ['cpu']` will speed-up FEW loading process by disabling
  the `cuda12x` and `cuda13x` backends and not even try loading them
- On a computer with a NVIDIA GPU and CUDA 12.x drivers, setting `enabled_backends = ['cuda12x', 'cpu']` ensures that
  the CUDA 12.x backend will be loaded and that CPU only classes are still supported. If for any reason, the CUDA 12.x backend
  cannot be loaded, FEW will fail to run (and the message error should explain the failure and suggest mitigation strategies).

## Apple Metal backend

On Apple Silicon Macs, the `metal` backend currently runs the interpolated time-domain mode summation (usually the most
expensive step of generating a long waveform) on the GPU through [Metal](https://developer.apple.com/metal/). Everything
else (trajectories, amplitudes, frequency-domain summation, ...) runs exactly as with the `cpu` backend, on NumPy arrays.

Unlike the CUDA backends, `metal` is never selected automatically. Request it with `force_backend`:

```python
from few.waveform.models import GSFEccentricWaveform

waveform = GSFEccentricWaveform(force_backend="metal")
```

Metal has no double-precision arithmetic, so the two `precision` settings of the summation are implemented as follows:

- `precision="single"` (the default) works as on the other backends: the orbital phases are evaluated and reduced
  modulo 2π in double precision on the CPU, and the rest of the sum is done in single precision on the GPU, with relative
  errors of ~1e-6 against `"double"`.
- `precision="double"` uses double-single arithmetic on the GPU (each value is held as the sum of two single-precision
  numbers, giving about 48 significant bits). It agrees with the `cpu` backend to ~1e-12 or better, and takes several
  times longer than `"single"`.

`precision="half"` is specific to CUDA. Summations with mode grouping (`group_modes_by`) are not implemented on Metal
and silently use the CPU kernel instead.
