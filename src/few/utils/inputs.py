from typing import TYPE_CHECKING

import numpy as np

from ..parameters.mappings.common import m1m2_to_muM, muM_to_m1m2
from ..parameters.angles import (  # re-exported; defined in few.parameters.angles (deprecated SSB angle helpers)
    polarisation_angle,
    get_source_frame_viewing_angles,
    populate_dict_with_angular_parameters,
)
from .globals import get_logger

if TYPE_CHECKING:
    from ..utils.baseclasses import xp_ndarray

MASS_RATIO_LABELS = ("q", "nu", "epsilon")
MASS_PARAMETERS_LABELS = ("m1", "m2", "mu", "M", "Mc")


def populate_dict_with_mass_parameters(params: dict) -> dict:
    """
    Given a dictionary of mass parameters, populate the dictionary with all other mass parameters that can be derived from the provided ones.

    Parameters
    ----------
    params : dict
        A dictionary containing at least one of the mass ratio parameters {q, nu, epsilon} and at least two of the unit-ful mass parameters {m1, m2, mu, M, Mc}.

    Returns
    -------
    dict
        The input dictionary with all mass parameters populated.
    """
    mr_label_matches = np.asarray(
        [key in params for key in MASS_RATIO_LABELS], dtype=bool
    )
    mp_label_matches = np.asarray(
        [key in params for key in MASS_PARAMETERS_LABELS], dtype=bool
    )

    # Ensure at least two necessary mass parameters are provided
    if not np.any(mr_label_matches):
        num_mass_parameters = 0
        assert np.sum(mp_label_matches) > 1, (
            f"At least two unit-ful mass parameters {MASS_PARAMETERS_LABELS} must be provided."
        )
        assert np.sum(mp_label_matches) < 3, (
            f"Providing more than two of {MASS_PARAMETERS_LABELS} may be ambiguous."
        )

    elif np.sum(mr_label_matches) == 1:
        num_mass_parameters = 1
        assert np.any([key in params for key in MASS_PARAMETERS_LABELS]), (
            f"At least one unit-ful mass parameter {MASS_PARAMETERS_LABELS} must be provided."
        )
    else:
        num_mass_parameters = 2

    # ensure all mass ratio parameters are present if any are provided
    if "q" in params:
        params["epsilon"] = 1.0 / params["q"]
        params["nu"] = params["q"] / ((1.0 + params["q"]) ** 2)
    elif "epsilon" in params:
        params["q"] = 1.0 / params["epsilon"]
        params["nu"] = params["epsilon"] / ((1.0 + params["epsilon"]) ** 2)
    elif "nu" in params:
        params["q"] = (1.0 + np.sqrt(1.0 - 4.0 * params["nu"])) / (
            2.0 * params["nu"]
        ) - 1.0
        params["epsilon"] = 1.0 / params["q"]

    if num_mass_parameters == 1:
        if "m1" in params:
            params["m2"] = params["m1"] / params["q"]
            params["mu"], params["M"] = m1m2_to_muM(params["m1"], params["m2"])
            params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (params["M"] ** (2.0 / 5.0))
        elif "m2" in params:
            params["m1"] = params["m2"] * params["q"]
            params["mu"], params["M"] = m1m2_to_muM(params["m1"], params["m2"])
            params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (params["M"] ** (2.0 / 5.0))
        elif "mu" in params:
            params["M"] = params["mu"] * (1.0 + params["q"]) ** 2 / params["q"]
            params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])
            params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (params["M"] ** (2.0 / 5.0))
        elif "M" in params:
            params["mu"] = params["M"] * params["q"] / (1.0 + params["q"]) ** 2
            params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])
            params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (params["M"] ** (2.0 / 5.0))
        elif "Mc" in params:
            params["M"] = params["Mc"] / params["nu"] ** (3.0 / 5.0)
            params["mu"] = params["M"] * params["q"] / (1.0 + params["q"]) ** 2
            params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])

    else:
        if "m1" in params:
            if "m2" in params:
                if params["m1"] < params["m2"]:
                    raise ValueError("m2 should not be the larger of the two masses.")
                params["mu"], params["M"] = m1m2_to_muM(params["m1"], params["m2"])
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "mu" in params:
                params["m2"] = (params["mu"] * params["m1"]) / (
                    params["m1"] - params["mu"]
                )
                params["M"] = params["m1"] + params["m2"]
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "M" in params:
                params["m2"] = params["M"] - params["m1"]
                params["mu"], params["M"] = m1m2_to_muM(params["m1"], params["m2"])
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "Mc" in params:
                # params["m2"] = (params["Mc"] ** (5.0 / 3.0)) / (params["m1"] ** (2.0 / 3.0) * (params["m1"] - (params["Mc"] ** (5.0 / 3.0)) / (params["m1"] ** (2.0 / 3.0))))
                raise NotImplementedError(
                    "This case is not implemented due to numerical instability. Please provide a different combination of mass parameters."
                )
        elif "m2" in params:
            if "mu" in params:
                params["m1"] = (params["mu"] * params["m2"]) / (
                    params["m2"] - params["mu"]
                )
                params["M"] = params["m1"] + params["m2"]
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "M" in params:
                params["m1"] = params["M"] - params["m2"]
                params["mu"], params["M"] = m1m2_to_muM(params["m1"], params["m2"])
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "Mc" in params:
                raise NotImplementedError(
                    "This case is not implemented due to numerical instability. Please provide a different combination of mass parameters."
                )
        elif "mu" in params:
            if "M" in params:
                params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])
                params["Mc"] = (params["mu"] ** (3.0 / 5.0)) * (
                    params["M"] ** (2.0 / 5.0)
                )
            elif "Mc" in params:
                params["M"] = (params["Mc"] ** (5.0 / 2.0)) / (
                    params["mu"] ** (3.0 / 2.0)
                )
                params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])
        elif "M" in params:
            if "Mc" in params:
                params["mu"] = (params["Mc"] ** (5.0 / 3.0)) / (
                    params["M"] ** (2.0 / 3.0)
                )
                params["m1"], params["m2"] = muM_to_m1m2(params["mu"], params["M"])

        # add mass ratio parameters as they were not provided
        params["q"] = params["m1"] / params["m2"]
        params["epsilon"] = 1.0 / params["q"]
        params["nu"] = params["q"] / ((1.0 + params["q"]) ** 2)

    return params


def to_SSB_frame(
    complex_strain: "xp_ndarray",
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> None:
    # TODO this probably shouldn't be in "utils/inputs.py"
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


    # TODO: take a combination of psi and an inclination parameter?
