.. _overview-label:

Overview
--------

FEW computes the gravitational waves emitted by a compact object inspiralling into a massive black hole, as a sum
over the harmonic modes of the orbital motion:

.. math:: h_+ - i h_\times = \frac{\mu}{d_L} \sum_{lmkn} A_{lmkn}(t)\, {}_{-2}Y_{lm}(\theta, \phi)\, e^{-i \Phi_{mkn}(t)},

where :math:`\mu` is the reduced mass, :math:`d_L` the luminosity distance, :math:`A_{lmkn}` the mode amplitudes
projected onto the spin-weighted spherical harmonic basis, :math:`{}_{-2}Y_{lm}` the spin-weighted spherical
harmonics evaluated at the viewing angles, and
:math:`\Phi_{mkn} = m \Phi_\phi + k \Phi_\theta + n \Phi_r` the mode phases built from the orbital phases.

Each term of this sum is computed by a separate module:

1. A trajectory model (:ref:`trajectory-label`) integrates the slow evolution of the orbit (e.g. the semi-latus
   rectum :math:`p`, eccentricity :math:`e` and inclination :math:`x`) and of the orbital phases
   :math:`\Phi_{\phi,\theta,r}`, driven by the gravitational-wave fluxes. As these quantities vary slowly, the
   trajectory is evaluated on a sparse set of points.
2. An amplitude model (:ref:`amplitude-label`) evaluates the mode amplitudes :math:`A_{lmkn}` along that sparse
   trajectory. A mode selector can keep only the modes that contribute significantly to the waveform.
3. A summation module (:ref:`summation-label`) interpolates the amplitudes and phases between the trajectory
   points, multiplies them by the spin-weighted harmonics, and sums the modes in the time domain or in the frequency
   domain.

A waveform model (:ref:`waveform-label`) combines these three modules: it is built once, and then called with the
source parameters to generate waveforms. Each module also works on its own, for instance to compute only a
trajectory. The parameters of each model, and their domain of validity, are described by the
:ref:`parameters package <parameters-label>`. Some modules can run on GPUs through the backends described in
:doc:`backends`.

Available models
~~~~~~~~~~~~~~~~

Waveform models (:mod:`few.waveform`):

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Model
     - Source
     - Components
   * - :class:`~few.waveform.models.GSFEccentricWaveform`
     - Eccentric, equatorial orbits in Kerr spacetime; adiabatic (0PA) self-force
     - :class:`~few.trajectory.models.KerrEccentric0PAFluxPEX`,
       :class:`~few.amplitude.models.KerrEccentricInterpAmplitude`; time or frequency domain
   * - :class:`~few.waveform.models.GSFCircular1PAT1RWaveform`
     - Quasi-circular, equatorial orbits around a slowly spinning primary, with a spinning
       secondary; first post-adiabatic (1PA) self-force
     - :class:`~few.trajectory.models.Circular1PAT1R`,
       :class:`~few.amplitude.models.Circular1PAT1RInterpAmplitude`; time or frequency domain
   * - :class:`~few.waveform.models.Pn5AAKWaveform`
     - Generic (eccentric, inclined) orbits in Kerr spacetime; 5PN fluxes
     - :class:`~few.trajectory.models.PN5`, Augmented Analytic Kludge summation; time domain

Other waveform models can be assembled from the trajectory and amplitude models below with
:func:`~few.waveform.models.construct_model`.

Trajectory models (:mod:`few.trajectory.models`):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Model
     - Description
   * - :class:`~few.trajectory.models.KerrEccentric0PAFluxPEX`
     - Kerr eccentric equatorial orbits, 0PA fluxes, evolving :math:`(p, e, x)`
   * - :class:`~few.trajectory.models.KerrEccentric0PAFluxELQ`
     - Same as above, evolving the orbital energy and angular momentum :math:`(E, L)`
   * - :class:`~few.trajectory.models.SchwarzEccentric0PAFluxPEX`
     - Schwarzschild eccentric orbits, 0PA fluxes, evolving :math:`(p, e, x)`
   * - :class:`~few.trajectory.models.SchwarzEccentric0PAFluxELQ`
     - Same as above, evolving :math:`(E, L)`
   * - :class:`~few.trajectory.models.Circular1PAT1R`
     - Quasi-circular orbits, 1PA fluxes, slowly spinning primary and spinning secondary,
       including the evolution of the primary's mass and spin
   * - :class:`~few.trajectory.models.PN5`
     - Generic Kerr orbits, 5PN fluxes

Amplitude models (:mod:`few.amplitude.models`):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Model
     - Description
   * - :class:`~few.amplitude.models.KerrEccentricInterpAmplitude`
     - Kerr eccentric equatorial Teukolsky amplitudes, interpolated
   * - :class:`~few.amplitude.models.SchwarzEccentricInterpAmplitude`
     - Schwarzschild eccentric Teukolsky amplitudes, interpolated
   * - :class:`~few.amplitude.models.Circular1PAT1RInterpAmplitude`
     - Quasi-circular 1PA amplitudes (modes :math:`2 \le l \le 5`, :math:`k = n = 0`), interpolated
   * - :class:`~few.amplitude.models.SchwarzEccentricRomanAmplitude`
     - Schwarzschild eccentric Teukolsky amplitudes, from a reduced-order model with artificial neurons (ROMAN)
