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
            "no_spin_spin": construct_model(KerrEccentric0PAFluxPEX, KerrEccentricInterpAmplitude),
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
        >>> DEFAULT_MODEL_SPECIFICATION["eccentric"]["non_precessing"]["no_spin_spin"]
        <class ...>
        >>> model = get_model({"eccentric": True})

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
    `EMRI Kludge Suite <https://github.com/alvincjk/EMRI_Kludge_Suite/>`_.
    The trajectory is chosen by user or by default in child classes.

    The trajectory is calculated until the orbit reaches
    within 0.1 of the separatrix, determined from
    `arXiv:1912.07609 <https://arxiv.org/abs/1912.07609/>`_. The
    fundamental frequencies along the trajectory at each point are then
    calculated from the orbital parameters and the spin value given by (`Schmidt 2002 <https://arxiv.org/abs/gr-qc/0202090>`_).

    These frequencies along the trajectory are then used to map to the
    frequency basis of the `Analytic Kludge <https://arxiv.org/abs/gr-qc/0310125>`_. This mapping
    takes the form of time evolving large mass and spin parameters, as
    well as the use of phases and frequencies in
    :math:`(alpha, \Phi, \gamma)`:

    .. math:: \Phi = \Phi_\phi,

    .. math:: \gamma = \Phi_\phi + \Phi_\Theta,

    .. math:: alpha = \Phi_\phi + \Phi_\Theta + \Phi_r.

    The frequencies in that basis are found by taking the time derivatives
    of each equation above.

    This class has GPU capabilities and works from the sparse trajectory
    methodoligy with cubic spine interpolation of the smoothly varying
    waveform quantities.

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
