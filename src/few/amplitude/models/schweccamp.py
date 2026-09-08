import h5py
from typing import Optional, Union
from scipy.interpolate import RectBivariateSpline
import numpy as np
from copy import deepcopy

from ..base import AmplitudeLMKNAPEXBase
from ...parameters.mappings.schwarzecc import schwarzecc_p_to_y
from ...parameters.specifications import SchwarzEccSpecification
from ...interpolate.bsplines import (
    StackedBicubicBSplineEvaluator,
)
from ...utils.baseclasses import (
    BackendLike,
    xp_ndarray,
)
from ...utils.globals import get_file_manager
from .common import ModeBuilder

class AmpInterpSchwarzEcc(AmplitudeLMKNAPEXBase):
    """Calculate waveform mode amplitudes in the Schwarzschild eccentric regime with a bicubic spline interpolation.

    When called with arguments :math:`(a, p, e, x)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This class is retained for legacy compatibility with the original Schwarzschild eccentric models. It is
    recommended to use `AmpInterpKerrEccEq` instead of this class.

    This module is available for GPU and CPU.

    args:
        filename: The coefficients filename.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.SchwarzschildEccentric`.
    """

    filename: str
    """Coefficient filename."""

    interp: StackedBicubicBSplineEvaluator

    def __init__(
        self,
        filename: Optional[str] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        mode_builder = ModeBuilder(force_backend=force_backend)
        mode_numbers = mode_builder(lmax=10, nmax=30)
        AmplitudeLMKNAPEXBase.__init__(self, 
            mode_numbers=mode_numbers, 
            specification=SchwarzEccSpecification(kind="amplitude"),
            force_backend=force_backend,
            **kwargs
        )
        if filename is None:
            self.filename = "Teuk_amps_a0.0_lmax_10_nmax_30_new.h5"
        else:
            self.filename = filename

        self.l_arr = self.mode_library.mode_arr[:, 0]
        self.m_arr = self.mode_library.mode_arr[:, 1]
        self.n_arr = self.mode_library.mode_arr[:, 3]

        # check if user has the necessary data
        # if not, the data will automatically download

        file_path = get_file_manager().get_file(self.filename)

        data = {}
        with h5py.File(file_path, "r") as f:
            # load attributes in the right order for correct mode sorting later
            format_string1 = "l{}m{}"
            format_string2 = "n{}k0"
            savestring = "l{}m{}k0n{}"
            grid = f["grid"][:]
            for l, m, n in zip(self.l_arr, self.m_arr, self.n_arr):
                if m >= 0:
                    key1 = format_string1.format(l, m)
                    key2 = format_string2.format(n)
                    tmp = f[key1 + "/" + key2][:]
                    tmp2 = tmp[:, 0] + 1j * tmp[:, 1]
                    data[savestring.format(l, m, n)] = tmp2.T

            # create the coefficients file

            # adjust the grid
            p = grid.T[1].copy()
            e = grid.T[2].copy()
            u = np.round(schwarzecc_p_to_y(p, e, use_gpu=False), 8)
            w = e.copy()

            grid_size = p.shape[0]

            unique_u = np.unique(u)
            unique_w = np.unique(w)
            num_u = len(unique_u)
            num_w = len(unique_w)

            data_copy = deepcopy(data)
            for mode, vals in data.items():
                data_copy[mode] = data_copy[mode].reshape(num_w, num_u)

            data = deepcopy(data_copy)

            data = {name: val[:, ::-1] for name, val in data.items()}

            spl2D = {
                name: [
                    RectBivariateSpline(unique_w, unique_u, val.real, kx=3, ky=3),
                    RectBivariateSpline(unique_w, unique_u, val.imag, kx=3, ky=3),
                ]
                for name, val in data.items()
            }

            mode_keys = list(data.keys())

            first_key = list(spl2D.keys())[0]
            example_spl = spl2D[first_key][0]
            tck_last_entry = np.zeros((len(data), 2, grid_size))
            for i, mode in enumerate(mode_keys):
                tck_last_entry[i, 0] = spl2D[mode][0].tck[2]
                tck_last_entry[i, 1] = spl2D[mode][1].tck[2]

        self.interp = self.build_with_same_backend(
                StackedBicubicBSplineEvaluator,
                args=[
                    example_spl.tck[0],
                    example_spl.tck[1],
                    tck_last_entry.copy(),
                ],
            )

        assert self.num_stored_modes == self.interp.num_grids

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D

    @property
    def output_frame(self) -> str:
        """Output frame of the waveform; currently, either 'source' or 'detector'."""
        return "source"
    
    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[xp_ndarray] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating waveform mode amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        assert self.xp.all(a == 0.0)
        assert self.xp.all(x == 1.0)

        u = self.xp.asarray(schwarzecc_p_to_y(p, e, use_gpu=self.backend.uses_gpu))
        w = e.copy()

        # standard Numpy broadcasting
        if w.shape != u.shape:
            w, u = np.broadcast_arrays(w, u)

        shape = w.shape
        w = w.ravel()
        u = u.ravel()

        if w.size == 0 or u.size == 0:
            return np.zeros(shape, dtype=self.interp.coeff.dtype)

        z = self.interp(w, u, grid_indices=mode_indices)

        return z
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive x, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                be a 1D array of mode indices or a 2D array of (l, m, k, n) values. Defaults to None.

        Returns:
            Transformed a, p, e, x, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_x(a, p, e, x, specific_modes_arr)

    def __reduce__(self):
        return (self.__class__, (self.filename,))