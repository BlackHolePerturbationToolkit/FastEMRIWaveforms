"""
Angle parameters: the source-frame and observer-frame viewing angles used by the amplitude
/ waveform modules to fix a line of sight, plus the logic that extracts whichever frame the
user supplied.
"""

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from ..core.globals import get_logger
from .base import Parameter
from .containers import parameter_getter

if TYPE_CHECKING:
    from ..core.modules import xp_ndarray

_MISSING = object()
"""Sentinel for absent parameter keys (distinguishes missing from a real None / 0.0)."""


class Frame(Enum):
    SOURCE = "source"
    OBSERVER = "observer"


# Canonical `Parameter` declarations for the viewing angles. Descriptions are pulled from
# `few.parameters.definitions.COMMON_DEFINITIONS` automatically (see `Parameter.__post_init__`).
THETA = Parameter("theta")
PHI = Parameter("phi")
ALPHA = Parameter("alpha")
DELTA = Parameter("delta")
THETAZS = Parameter("thetazS")
PHIZS = Parameter("phizS")

SOURCE_ANGLES = (THETA, PHI)
OBSERVER_ANGLES = (ALPHA, DELTA, THETAZS, PHIZS)


class AngleParameters:
    def __init__(
        self,
        source_angles=tuple(p.name for p in SOURCE_ANGLES),
        observer_angles=tuple(p.name for p in OBSERVER_ANGLES),
        defaults=None,  # {key: value} used when key absent
        locked=None,  # {key: convention_value} error if user supplies
    ):
        self.source_angles = tuple(source_angles)
        self.observer_angles = tuple(observer_angles)
        self.defaults = dict(defaults or {})
        self.locked = dict(locked or {})
        # locked keys imply a default too
        self.defaults.update(
            {k: v for k, v in self.locked.items() if k not in self.defaults}
        )

    def extract(self, params, override_angle_conventions=False):
        get = parameter_getter(params)

        def present(names):
            return {n for n in names if get(n, _MISSING) is not _MISSING}

        src = present(self.source_angles)
        obs = present(self.observer_angles)

        supplied_locked = (src | obs) & self.locked.keys()
        # a supplied locked key that already equals the convention value is harmless;
        # only a *differing* value conflicts with the fixed convention.
        conflicting_locked = {
            k for k in supplied_locked if get(k, _MISSING) != self.locked[k]
        }

        # locked keys carry no frame signal (they would just be filled from the default)
        # unless a differing value was explicitly supplied, which still counts toward its
        # frame so a cross-frame conflict is caught.
        ignore = self.locked.keys() - conflicting_locked
        src_real = src - ignore
        obs_real = obs - ignore
        if src_real and obs_real:
            raise ValueError(
                f"Both frames: source={sorted(src_real)}, observer={sorted(obs_real)}"
            )
        if not src_real and not obs_real:
            raise ValueError("No angle keys given")

        frame, names = (
            (Frame.SOURCE, self.source_angles)
            if src_real
            else (Frame.OBSERVER, self.observer_angles)
        )

        # enforce locked convention
        if conflicting_locked and not override_angle_conventions:
            raise ValueError(
                f"{sorted(conflicting_locked)} are convention-fixed "
                f"(={ {k: self.locked[k] for k in conflicting_locked} }); "
                "pass override_angle_conventions=True to set them."
            )
        if conflicting_locked:
            get_logger().warning(
                f"Overriding fixed angle convention for {sorted(conflicting_locked)}."
            )

        out = {}
        missing = []
        for n in names:
            v = get(n, _MISSING)
            if v is _MISSING:
                if n in self.defaults:
                    v = self.defaults[n]
                else:
                    missing.append(n)
                    continue
            out[n] = v
        if missing:
            raise ValueError(f"{frame.value} frame missing key(s): {missing}")
        return frame, out


STOCK_ANGLE_PARAMETERS = AngleParameters(locked={"phi": -np.pi / 2})


# ---------------------------------------------------------------------------------------------
# DEPRECATED: SSB sky-location + spin-orientation angles (qS, phiS, qK, phiK).
#
# These are an alternative parameterisation of the same geometry as the canonical observer
# angles (alpha, delta, thetazS, phizS), related by ``delta = pi/2 - qS``, ``alpha = phiS`` and
# ``(thetazS, phizS) = (qK, phiK)``. They (and the polarisation / source-frame-angle formulas
# built on them) are slated for removal: the amplitude and waveform modules should take the
# canonical observer angles and use the frame functions in :mod:`few.parameters.frame`
# (``_observer_angles_to_source_angles_kernel`` /
# ``_polarization_angle_between_source_and_observer_frames_kernel``) instead. They are collected
# here, unchanged, so they are easy to delete together once every caller has migrated.
# ---------------------------------------------------------------------------------------------


def polarisation_angle(
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> float:
    """Calculate the polarisation angle for a source given its position and the black hole spin orientation.

    .. deprecated::
        Uses the deprecated SSB angles ``(qS, phiS, qK, phiK)``; use the canonical observer
        angles and :func:`few.parameters.frame._polarization_angle_between_source_and_observer_frames_kernel`.

    For the FEW conventions, the polarisation angle is defined as `-atan2(up, down)`, where
    `up = cos(qS) * sin(qK) * cos(phiS - phiK) - cos(qK) * sin(qS)` and `down = sin(qK) * sin(phiS - phiK)`.


    Parameters
    ----------
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.

    Returns
    -------
    float
        The polarisation angle in radians.
    """
    cqS = np.cos(qS)
    sqS = np.sin(qS)

    cqK = np.cos(qK)
    sqK = np.sin(qK)

    up_ldc = cqS * sqK * np.cos(phiS - phiK) - cqK * sqS
    dw_ldc = sqK * np.sin(phiS - phiK)
    return -np.arctan2(up_ldc, dw_ldc)


def get_source_frame_viewing_angles(
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> tuple[float, float]:
    """
    Calculate the viewing angles (theta, phi) in the source frame given the sky location and black hole spin orientation.

    .. deprecated::
        Uses the deprecated SSB angles ``(qS, phiS, qK, phiK)``; use the canonical observer
        angles and :func:`few.parameters.frame._observer_angles_to_source_angles_kernel`.

    Parameters
    ----------
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.

    Returns
    -------
    tuple[float, float]
        The viewing angles (theta, phi) in the source frame, where theta is the polar angle and phi is the azimuthal angle.
        Note that by convention, the source frame is defined such that the azimuthal angle phi is `-pi/2`.
    """

    cqS = np.cos(qS)
    sqS = np.sin(qS)

    cphiS = np.cos(phiS)
    sphiS = np.sin(phiS)

    cqK = np.cos(qK)
    sqK = np.sin(qK)

    cphiK = np.cos(phiK)
    sphiK = np.sin(phiK)

    # sky location vector
    R = np.array([sqS * cphiS, sqS * sphiS, cqS])

    # spin vector
    S = np.array([sqK * cphiK, sqK * sphiK, cqK])

    # get viewing angles
    phi = -np.pi / 2.0  # by definition of source frame

    theta = np.arccos(-np.dot(R, S))  # normalized vector

    return (theta, phi)


def populate_dict_with_angular_parameters(params: dict) -> None:
    """
    Given a dictionary of angular parameters, populate the dictionary with all other angular parameters that can be derived from the provided ones.

    .. deprecated::
        Derives ``theta``/``phi``/``psi`` from the deprecated SSB angles ``(qS, phiS, qK,
        phiK)``; migrating callers to the canonical observer angles ``(alpha, delta, thetazS,
        phizS)`` will remove the need for this helper.

    Parameters
    ----------
    params : dict
        A dictionary containing at least one of the angular parameters {theta, phi}.
    """
    if (
        "qS" not in params
        or "phiS" not in params
        or "qK" not in params
        or "phiK" not in params
    ):
        if "theta" not in params:
            raise ValueError(
                "Insufficient parameters provided to specify source frame viewing angles. Please provide either the sky location "
                "and black hole spin orientation (qS, phiS, qK, phiK) or the source frame viewing angle theta."
            )
        get_logger().debug(
            "Not all necessary parameters for calculating polarisation angle and source frame viewing angles are provided. These will not be populated."
        )
    else:
        params["psi"] = polarisation_angle(
            params["qS"], params["phiS"], params["qK"], params["phiK"]
        )
        params["theta"], params["phi"] = get_source_frame_viewing_angles(
            params["qS"], params["phiS"], params["qK"], params["phiK"]
        )

    # TODO: take a combination of psi and an inclination parameter?


def to_SSB_frame(
    complex_strain: "xp_ndarray",
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> None:
    """Transform strain information from the source frame to the SSB frame.

       The strain information is assumed to be complex, of form `h = h_plus + i * h_cross`,
       and can be in either time or frequency domain. It can be in the form of mode amplitudes,
       modes / multipoles or the full (i.e., mode-summed) strain.
       Returns `h_SSB = h * exp(-2j * psi)`, where `psi` is the polarisation angle calculated
       from the source location and black hole spin orientation as in the `polarisation_angle` utility.

    Parameters:

    complex_strain: xp_ndarray
        The complex strain information in the source frame, of the form `h = h_plus + i * h_cross`.
        This can be in either time or frequency domain, and can be in the form of mode amplitudes,
        modes / multipoles or the full (i.e., mode-summed) strain. Will be modified in place
        to produce the complex strain in the SSB frame.
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.
    """
    psi = polarisation_angle(qS, phiS, qK, phiK)
    complex_strain *= np.exp(-2j * psi)
