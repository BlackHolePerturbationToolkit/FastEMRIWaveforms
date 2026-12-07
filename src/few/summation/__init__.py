r"""
The summation package houses codes used for combining amplitude and phase
information over the course of an inspiral. GPU acceleration is supported
throughout. Mode summation computes the waveform as the sum over modes

.. math:: h_+ - i h_\times = \frac{\mu}{d_L} \sum_{lmkn} A_{lmkn}(t)\, S_{lmkn}(\theta, \phi)\, e^{-i \Phi_{mkn}(t)},

where :math:`\mu` is the reduced mass, :math:`d_L` the luminosity distance, :math:`A_{lmkn}` the mode amplitudes, :math:`S_{lmkn}` the spin-weighted
harmonics evaluated at the viewing angles, and :math:`\Phi_{mkn} = m \Phi_\phi + k \Phi_\theta
+ n \Phi_r` the mode phases built from the orbital phases of the trajectory.

"""
