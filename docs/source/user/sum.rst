
.. _summation-label:

Summation Package
------------------

.. automodule:: few.summation

.. autoclass:: few.summation.base.SummationBase
    :members:
    :show-inheritance:

Interpolated Mode Summation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Mode amplitudes indexed by :math:`(l, m, k, n)` are interpolated in time with cubic splines,
and the orbital phases :math:`\Phi_\phi, \Phi_\theta, \Phi_r` are taken from the trajectory's
8-coefficient dense-output splines. Both summation domains share this set-up, the mode-grouping
options (``"mode"``, ``"l"``, ``"m"``, ``"multipole"``) and the output layout: a single row, or
plus-:math:`m` rows followed by their conjugate (:math:`-m`) rows when grouping.

.. autoclass:: few.summation.lmkn.LMKNInterpolatedModeSumBase
    :members:
    :show-inheritance:

Time domain
^^^^^^^^^^^^^

.. autoclass:: few.summation.lmkn.LMKNInterpolatedTDModeSum
    :members:
    :show-inheritance:

Frequency domain
^^^^^^^^^^^^^^^^^^

:class:`~few.summation.lmkn.LMKNInterpolatedFDModeSum` returns the Fourier transform
:math:`\tilde h(f) = \int h(t)\, e^{-2\pi i f t}\, dt` of the complex strain
:math:`h = h_+ - i h_\times` produced by the time-domain sum, using the stationary-phase
approximation (SPA) with the uniform correction near frequency turnovers. For a default grid
(``dt`` given, no ``f_out``) the output matches ``dt * fftshift(fft(h_td))`` on the signed,
ascending frequency grid ``arange(-(N//2), (N-1)//2 + 1) / (N dt)``; custom ``f_out`` values of
any spacing and order are also supported.

For each mode and knot segment, the mode frequency is modelled by a cubic Hermite polynomial
built from the phase spline, stationary times are found with a closed-form cubic solve, and
``polish_steps`` Newton steps (default 1) refine them on the exact phase-spline frequency.
The kernel runs on CPU and GPU backends.

``t0`` and ``duration`` select the time window being transformed, as they do for the
time-domain sum: only stationary points with :math:`t_0 \le t_* \le \min(\text{duration},
t_\text{end})` contribute, so frequencies the source sweeps through outside the window are
absent. Times stay on the trajectory's clock, so for :math:`t_0 \ne 0` the output equals
``dt * fftshift(fft(h_td))`` times :math:`e^{-2\pi i f t_0}`. The stationary-phase sum adds no
edge terms where the window cuts the signal abruptly, so bins swept close to the window edges
(as at the start of the trajectory and at plunge) differ from an FFT of the truncated signal.

.. autoclass:: few.summation.lmkn.LMKNInterpolatedFDModeSum
    :members:
    :show-inheritance:

.. autoclass:: few.summation.base.InterpolatedFDSummationBase
    :members:
    :show-inheritance:

.. autoclass:: few.summation.base.FrequencyGrid
    :members:

.. Direct Summation
.. ~~~~~~~~~~~~~~~~~~

.. .. automodule:: few.summation.directmodesum
..     :members:
..     :show-inheritance:
..     :inherited-members:

.. AAK Summation / Waveform Generator
.. ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. .. automodule:: few.summation.aakwave
..     :members:
..     :show-inheritance:
..     :inherited-members:
