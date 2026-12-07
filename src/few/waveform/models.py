from ..amplitude.models import (
    Circular1PAT1RInterpAmplitude,
    KerrEccentricInterpAmplitude,
    KerrSphericalInterpAmplitude,
)
from ..summation.aakwave import AAKSummation
from ..trajectory.models import (
    PN5,
    Circular1PAT1R,
    KerrEccentric0PAFluxPEX,
    KerrSpherical0PAFluxPEX,
)
from .base import WaveformModelBase


def construct_model(traj, amp):
    """
    Build a waveform model class from the given trajectory and amplitude models.

    The returned class derives from :class:`~few.waveform.base.WaveformModelBase` and uses the
    default mode generation and summation of that base class, so it is used in the same way as
    the prebuilt models:

    .. code-block:: python

        from few.amplitude.models import KerrEccentricInterpAmplitude
        from few.trajectory.models import KerrEccentric0PAFluxPEX
        from few.waveform.models import construct_model

        MyWaveform = construct_model(KerrEccentric0PAFluxPEX, KerrEccentricInterpAmplitude)
        waveform_model = MyWaveform()

    To customise other parts of the model (e.g. the summation or the mode generator), subclass
    :class:`~few.waveform.base.WaveformModelBase` directly instead.

    Args:
        traj: The trajectory model class (from :mod:`few.trajectory.models`).
        amp: The amplitude model class (from :mod:`few.amplitude.models`).

    Returns:
        A waveform model class, to be instantiated before use.
    """

    class WaveformModel(WaveformModelBase):
        @property
        def trajectory_model(self):
            return traj

        @property
        def amplitude_model(self):
            return amp

    return WaveformModel


def construct_aak_model(traj):
    """
    Build an Augmented Analytic Kludge waveform model class from the given trajectory model.

    The returned model computes the waveform directly from the
    trajectory by :class:`~few.summation.aakwave.AAKSummation`, in the time domain only. See
    :class:`Pn5AAKWaveform` for the prebuilt AAK model.

    Args:
        traj: The trajectory model class (from :mod:`few.trajectory.models`).

    Returns:
        A waveform model class, to be instantiated before use.
    """

    class AAKWaveformModel(WaveformModelBase):
        @property
        def trajectory_model(self):
            return traj

        @property
        def amplitude_model(self):
            return None

        @property
        def summation_options(self) -> dict:
            return {"td": AAKSummation}

    return AAKWaveformModel


DEFAULT_MODEL_SPECIFICATION = {
    "eccentric": {
        "precessing": {
            "no_spin_spin": None,
            "spin_spin": None,
        },
        "non_precessing": {
            "no_spin_spin": construct_model(
                KerrEccentric0PAFluxPEX, KerrEccentricInterpAmplitude
            ),
            "spin_spin": None,
        },
    },
    "non_eccentric": {
        "precessing": {
            # Kerr spherical model (KerrSpherical0PAFluxPEX + KerrSphericalInterpAmplitude) is not
            # released yet, so no model is available for this specification.
            "no_spin_spin": None,
            "spin_spin": None,
        },
        "non_precessing": {"no_spin_spin": None, "spin_spin": None},
    },
}


def get_model(specification: dict):
    """Return the waveform model matching the requested specification.

    The specification may contain ``eccentric``, ``precessing``, and
    ``spin_spin`` boolean keys; omitted keys default to ``False``. Available
    combinations are defined by :data:`DEFAULT_MODEL_SPECIFICATION`.

    Example:
        >>> from few.waveform.models import get_model
        >>> get_model({"eccentric": True})
        <class '...WaveformModel'>

    Args:
        specification: Model options, with optional ``eccentric``,
            ``precessing``, and ``spin_spin`` flags.

    Returns:
        The waveform model class registered for the requested options.

    Raises:
        ValueError: If no model is available for the requested combination.
    """
    eccentric = specification.get("eccentric", False)
    precessing = specification.get("precessing", False)
    spin_spin = specification.get("spin_spin", False)

    key1 = "eccentric" if eccentric else "non_eccentric"
    key2 = "precessing" if precessing else "non_precessing"
    key3 = "spin_spin" if spin_spin else "no_spin_spin"

    model = DEFAULT_MODEL_SPECIFICATION[key1][key2][key3]
    if model is None:
        raise ValueError(f"No model available for specification: {specification}")
    return model


class GSFEccentricWaveform(WaveformModelBase):
    """
    Waveform model for eccentric, equatorial inspirals into a Kerr black hole, built from
    gravitational self-force results at adiabatic (0PA) order. Known as
    ``FastKerrEccentricEquatorialFlux`` in previous FEW versions.

    It combines:

    - the trajectory model :class:`~few.trajectory.models.KerrEccentric0PAFluxPEX`, which
      evolves :math:`(p, e, x)` with interpolated Teukolsky fluxes;
    - the amplitude model :class:`~few.amplitude.models.KerrEccentricInterpAmplitude`, which
      interpolates the Teukolsky mode amplitudes along the trajectory;
    - the interpolated mode summations of :mod:`few.summation.lmkn`, in the time domain
      (``output_domain="td"``, the default) or the frequency domain (``output_domain="fd"``).

    The input parameters are the masses ``m1`` and ``m2`` (solar masses), the spin of the
    primary ``chi1``, the initial semi-latus rectum ``p`` and eccentricity ``e``, the orbital
    orientation ``x`` (``1`` for prograde, ``-1`` for retrograde orbits), the luminosity
    distance ``distance`` (Gpc), and the viewing angles, given either in the source frame
    (the polar angle ``theta``; the azimuthal angle ``phi`` is fixed by convention) or in the
    observer frame (``alpha``, ``delta``, ``thetazS``, ``phizS``). The parameters declared by the model, and its domain of validity, are given by
    the ``model_parameters`` attribute of its trajectory and amplitude generators.

    .. code-block:: python

        import numpy as np
        from few.waveform import GSFEccentricWaveform

        waveform_model = GSFEccentricWaveform()
        generator = waveform_model(
            dict(m1=1e6, m2=10.0, chi1=0.9, p=12.0, e=0.3, x=1.0,
                 distance=1.0, theta=np.pi / 3),
            trajectory_kwargs=dict(duration=1e6),  # seconds
        )
        h = generator.get_polarisations(dt=10.0)  # h_plus - i h_cross
    """

    @property
    def trajectory_model(self):
        return KerrEccentric0PAFluxPEX

    @property
    def amplitude_model(self):
        return KerrEccentricInterpAmplitude


class GSFCircular1PAT1RWaveform(WaveformModelBase):
    """
    Waveform model for quasi-circular, non-precessing inspirals at first post-adiabatic order:
    the 1PAT1R model of `arXiv:2510.16113 <https://arxiv.org/abs/2510.16113>`_, with a slowly
    spinning primary (to linear order in its spin ``chi1``) and a spinning secondary (``chi2``).

    The trajectory is :class:`few.trajectory.models.Circular1PAT1R` and the amplitudes are
    :class:`few.amplitude.models.Circular1PAT1RInterpAmplitude`, with the modes ``(l, m, 0, 0)``
    for ``2 <= l <= 5``. The input parameters are ``m1``, ``m2``, ``chi1``, ``chi2``, ``p``
    (with ``p = Omega_phi^(-2/3)``, in units of the total mass), ``Phi_phi`` and the extrinsic
    parameters.

    The evolution of the primary's mass and spin can be switched off with
    ``trajectory_model_kwargs=dict(evolve_primary=False)``, and the 1PA corrections to the
    amplitudes with ``amplitude_model_kwargs=dict(zero_PA_amps_only=True)``.
    """

    @property
    def trajectory_model(self):
        return Circular1PAT1R

    @property
    def amplitude_model(self):
        return Circular1PAT1RInterpAmplitude


class GSFSphericalWaveform(WaveformModelBase):
    """
    Waveform model for inclined (spherical) inspirals into a Kerr black hole.

    .. warning::
        This model is not available yet. The Kerr spherical trajectory and amplitude data are
        not distributed with FEW, so constructing it raises :class:`NotImplementedError`.
    """

    def __init__(self, *args, **kwargs):
        # The Kerr spherical model is not released yet; see KerrSpherical0PAFluxPEX and
        # KerrSphericalInterpAmplitude. Remove this guard to enable the waveform.
        raise NotImplementedError(
            "GSFSphericalWaveform is not available yet: the Kerr spherical model has not "
            "been released and its data is not distributed with FEW."
        )

    @property
    def trajectory_model(self):
        return KerrSpherical0PAFluxPEX

    @property
    def amplitude_model(self):
        return KerrSphericalInterpAmplitude


class Pn5AAKWaveform(WaveformModelBase):
    r"""
    Waveform model built on the Augmented Analytic Kludge (AAK).

    This class generates waveforms based on the Augmented Analytic Kludge
    given in the
    `EMRI Kludge Suite <https://github.com/alvincjk/EMRI_Kludge_Suite/>`_,
    driven by the 5PN trajectory model :class:`~few.trajectory.models.PN5`.
    It has no amplitude model: the waveform is computed directly from the
    trajectory by :class:`~few.summation.aakwave.AAKSummation`, in the time
    domain and the detector frame only.

    The trajectory is calculated until the orbit reaches
    within 0.1 of the separatrix, determined from
    `arXiv:1912.07609 <https://arxiv.org/abs/1912.07609/>`_. The
    fundamental frequencies along the trajectory at each point are then
    calculated from the orbital parameters and the spin value given by (`Schmidt 2002 <https://arxiv.org/abs/gr-qc/0202090>`_).

    These frequencies along the trajectory are then used to map to the
    frequency basis of the `Analytic Kludge <https://arxiv.org/abs/gr-qc/0310125>`_. This mapping
    takes the form of time evolving large mass and spin parameters, as
    well as the use of phases and frequencies in
    :math:`(\alpha, \Phi, \gamma)`:

    .. math:: \Phi = \Phi_\phi,

    .. math:: \gamma = \Phi_\phi + \Phi_\Theta,

    .. math:: \alpha = \Phi_\phi + \Phi_\Theta + \Phi_r.

    The frequencies in that basis are found by taking the time derivatives
    of each equation above.

    This class has GPU capabilities and works from the sparse trajectory
    methodology with cubic spline interpolation of the smoothly varying
    waveform quantities.

    The input parameters are the masses ``m1`` and ``m2`` (solar masses), the
    spin of the primary ``chi1``, the initial semi-latus rectum ``p``,
    eccentricity ``e`` and inclination ``Y``, the luminosity distance
    ``distance`` (Gpc), and the observer-frame angles ``alpha``, ``delta``,
    ``thetazS`` and ``phizS``.
    """

    @property
    def trajectory_model(self):
        return PN5

    @property
    def amplitude_model(self):
        return None

    @property
    def summation_options(self) -> dict:
        return {"td": AAKSummation}
