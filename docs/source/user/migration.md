# Migrating from FEW v2

FEW v3 reorganises the package around a common interface for trajectories, amplitudes and waveforms.
This page summarises the changes most likely to affect existing scripts; it is not exhaustive.
Where a deprecated alias is kept (noted below), the old name still works in v3 but emits a
`DeprecationWarning` naming its replacement, and will be removed in a future release.

## Generating a waveform

In v2, a waveform model was called with positional parameters and returned the waveform directly.
In v3, the model is called with a dictionary of parameters and returns a
{class}`~few.waveform.base.WaveformGenerator`, from which the waveform is computed:

```python
import numpy as np

# v2
from few.waveform import FastKerrEccentricEquatorialFlux

model = FastKerrEccentricEquatorialFlux()
h = model(1e6, 10.0, 0.9, 12.0, 0.3, 1.0, np.pi / 3, 0.0, dt=10.0, T=1.0)

# v3
from few.waveform import GSFEccentricWaveform

model = GSFEccentricWaveform()
generator = model(
    dict(m1=1e6, m2=10.0, chi1=0.9, p=12.0, e=0.3, x=1.0, distance=1.0, theta=np.pi / 3),
    trajectory_kwargs=dict(duration=1e6),  # seconds, replaces T (years)
)
h = generator.get_polarisations(dt=10.0)
```

The generator holds the trajectory and the mode amplitudes, so several outputs (e.g.
`get_polarisations`, `get_modes`, `get_multipoles`) can be computed from it without repeating them.
The time or frequency domain is chosen with `output_domain="td"` or `"fd"` when calling the model,
and the source or detector frame with `output_frame`. `GenerateEMRIWaveform` is replaced by calling
the model directly, with the observer-frame angles in the parameter dictionary.

```{important}
v3 adopts a new polarisation convention, under which the self-force waveform models
({class}`~few.waveform.models.GSFEccentricWaveform`, {class}`~few.waveform.models.GSFCircular1PAT1RWaveform`
and the Schwarzschild eccentric models) produce waveforms with the **opposite overall sign** to v2:
for the same parameters, `h_v3 = -h_v2`. Comparisons against v2 outputs, or against stored injections
made with v2, need to account for this flip.
```

## Renamed models

Only the amplitude models and `TrajectoryCirc1PAT1R` keep a deprecated alias under their v2 name.

| v2 | v3 |
|---|---|
| `FastKerrEccentricEquatorialFlux` | {class}`~few.waveform.models.GSFEccentricWaveform` |
| `FastSchwarzschildEccentricFlux` | Build it with {func}`~few.waveform.models.construct_model` from the models below |
| `Circ1PAT1R` | {class}`~few.waveform.models.GSFCircular1PAT1RWaveform` |
| `KerrEccEqFlux` | {class}`~few.trajectory.models.KerrEccentric0PAFluxPEX` |
| `SchwarzEccFlux` | {class}`~few.trajectory.models.SchwarzEccentric0PAFluxPEX` |
| `AmpInterpKerrEccEq` | {class}`~few.amplitude.models.KerrEccentricInterpAmplitude` |
| `AmpInterpSchwarzEcc` | {class}`~few.amplitude.models.SchwarzEccentricInterpAmplitude` |
| `RomanAmplitude` | {class}`~few.amplitude.models.SchwarzEccentricRomanAmplitude` |
| `TrajectoryCirc1PAT1R` | {class}`~few.trajectory.models.Circular1PAT1R` |
| `AmplitudeCirc1PAT1R` | {class}`~few.amplitude.models.Circular1PAT1RInterpAmplitude` |
| `EMRIInspiral` | {class}`~few.trajectory.interface.EvolveTrajectory` |

The trajectory model is passed to {class}`~few.trajectory.interface.EvolveTrajectory` by class or by
name (e.g. `model="KerrEccentric0PAFluxPEX"`), and the trajectory is returned as a
{class}`~few.trajectory.result.TrajectoryResult` rather than a tuple of arrays. See the
[trajectory tutorial](../tutorial/Basic/Trajectories/generating_emri_trajectories) for its use.

## Renamed parameters

Parameters are passed by name, in a dictionary:

| v2 | v3 |
|---|---|
| `a` | `chi1` |
| `p0`, `e0`, `x0` / `xI` / `Y0` | `p`, `e`, `x` (or `Y` for {class}`~few.waveform.models.Pn5AAKWaveform`) |
| `dist` | `distance` (Gpc) |
| `qS`, `phiS`, `qK`, `phiK` | `delta = pi/2 - qS`, `alpha = phiS`, `thetazS = qK`, `phizS = phiK` |
| `Phi_phi0`, `Phi_theta0`, `Phi_r0` | `Phi_phi`, `Phi_theta`, `Phi_r` |
| `T` (years) | `duration` (seconds), in `trajectory_kwargs` |

The viewing angles are given either in the source frame (`theta`) or in the observer frame
(`alpha`, `delta`, `thetazS`, `phizS`), but not both. The parameters a model accepts, and its domain
of validity, are described by the [parameters package](params.rst).

## Moved modules

The contents of `few.utils` have moved to dedicated packages, and the old modules are kept as
deprecated aliases unless noted. `few.utils.analysis` and `few.utils.fdutils` are unchanged.

| v2 | v3 |
|---|---|
| `few.utils.constants` | {mod}`few.constants` |
| `few.utils.citations`, `config`, `exceptions`, `globals`, `baseclasses` | `few.core.citations`, `config`, `exceptions`, `globals`, `modules` |
| `few.utils.elliptic` | {mod}`few.numerics.elliptic` |
| `few.utils.geodesic` | {mod}`few.trajectory.geodesic` (no deprecated alias) |
| `few.utils.modeselector` | {mod}`few.amplitude.selector` (no deprecated alias) |
| `few.utils.ylm` | {mod}`few.amplitude.ylm` (no deprecated alias) |
| `few.utils.utility` | Split up: see the docstring of the deprecated module |
| `few.files` | `few.core.files` |
