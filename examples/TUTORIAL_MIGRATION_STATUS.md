# Tutorial migration status

The tutorials are being reorganized for the refactored local FEW API. The new
`Basic/`, `Advanced/`, and `Tools/` layout is in place, and the documentation
index and Pages workflow have been updated.

## Completed and executed on CPU (`few_cpu`)

- `Basic/Trajectories/generating_emri_trajectories.ipynb` — migrated to current
  parameter, bounds, and fallback APIs.
- `Basic/Amplitudes/computing_mode_amplitudes.ipynb` — migrated and adjusted to
  keep its Schwarzschild trajectory within the amplitude model's domain.
- `Basic/Waveforms/generating_a_waveform.ipynb` — new quickstart using the
  current waveform-model interface.
- `Basic/Waveforms/time_vs_frequency_domain.ipynb` — new TD/FD comparison.
- `Tools/mode_selection.ipynb`, `Tools/mode_summation.ipynb`,
  `Tools/spin_weighted_spherical_harmonics.ipynb`, and `Tools/splines.ipynb` —
  rewritten for current interfaces.
- `Tools/geodesic_utilities.ipynb` — moved and verified.

All the notebooks above were executed with no notebook errors. Kerr waveform
execution requires downloading a multi-gigabyte amplitude dataset.

## Remaining work

- The notebooks in `Advanced/` have been moved but still need API migration and
  execution checks: custom amplitude models, custom trajectory models, event
  handling, orbital resonances, and custom waveform construction. Resonances
  also require the currently absent `Res_jump_23_peY_2PNe6.dat` file.
- Root-level `Amplitude_tutorial.ipynb`, `FastEMRIWaveforms_tutorial.ipynb`,
  `Tutorial_FD_construction_single_mode.ipynb`,
  `Tutorial_FrequencyDomain_Waveforms.ipynb`, and `waveform.ipynb` remain to be
  merged, migrated, or removed.
- `orbital_resonances.ipynb` and `custom_waveform_construction.ipynb` currently
  have unstaged worktree changes in addition to their staged moves; review those
  diffs before committing.
- GPU execution has not been validated. Notebook CI paths were updated, but CI
  itself has not been run.

## Suggested commit message

`Reorganize tutorials for the refactored FEW API`
