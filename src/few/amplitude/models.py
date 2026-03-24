
import h5py
import numpy as np
from copy import deepcopy
from typing import Optional, Union, List
from scipy.interpolate import RectBivariateSpline

from ..utils.baseclasses import (
    BackendLike,
    KerrEccentricEquatorial,
    SchwarzschildEccentric,
    KerrGeneric,
    xp_ndarray,
)
from ..trajectory.geodesic import get_separatrix
from ..utils.mappings.kerrecceq import kerrecceq_forward_map
from ..utils.mappings.schwarzecc import schwarzecc_p_to_y
from .base import AmplitudeLMKNAPEXBase
from .ampinterp import (
    StackedBicubicInterpolator,
    StackedBicubicLinearInterpolator,
    StackedBicubicLinearInterpolatorInKernel,
)

def build_lmkn_mode_box(lmax = 2, kmax = 0, nmax = 0, xp = np):
    """Builds the box of (l, m, k, n) mode indices for given lmax, kmax, and nmax. 
    The modes are ordered in the same way as the original data files for correct mode sorting."""
    md = []
    for l in range(2, lmax + 1):
        for m in range(0, l + 1):
            for k in range(-kmax, kmax + 1):
                for n in range(-nmax, nmax + 1):
                    md.append((l, m, k, n))

    md = xp.asarray(md)

    # mask for m == 0
    m0mask = xp.array(
        [
            m == 0
            for l, m, k, n in md
        ]
    )

    # sorts so that order is m=0, m<0, m>0
    m0sort = xp.concatenate(
        [
            xp.arange(md.shape[0])[m0mask],
            xp.arange(md.shape[0])[~m0mask],
        ]
    )

    # sorts the mode indexes
    md = xp.asarray(md).T[:, m0sort].astype(xp.int32)
    return md.T

class AmpInterpKerrEccEq(KerrEccentricEquatorial, AmplitudeLMKNAPEXBase):
    """Calculate Teukolsky amplitudes in the Kerr eccentric equatorial regime with a bicubic spline + linear
    interpolation scheme.

    When called with arguments :math:`(a, p, e, xI)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients. To interpolate in the :math"`a` direction, the bicubic spline is evaluated at
    the adjacent grid points and a linear interpolation is performed.

    This module is available for GPU and CPU.

    args:
        fp: The coefficients file name in `file_directory`.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.KerrEccentricEquatorial`.
    """

    filename: str

    interp_A: StackedBicubicLinearInterpolatorInKernel
    interp_B: StackedBicubicLinearInterpolatorInKernel

    z_values: xp_ndarray

    def __init__(
        self,
        filename: Optional[str] = None,
        downsample_Z: int = 1,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        KerrEccentricEquatorial.__init__(self, force_backend=force_backend, **kwargs)
        mode_indices = build_lmkn_mode_box(lmax=10, nmax=55, xp=self.xp)
        AmplitudeLMKNAPEXBase.__init__(self, mode_indices=mode_indices, force_backend=force_backend)

        self.filename = (
            "ZNAmps_l10_m10_n55_DS2Outer.h5" if filename is None else filename
        )

        from few import get_file_manager

        file_path = get_file_manager().get_file(self.filename)

        with h5py.File(file_path, "r") as f:
            regionA = f["regionA"]
            coeffsA = regionA["CoeffsRegionA"][()]

            w_knots = regionA["w_knots"][()]
            u_knots = regionA["u_knots"][()]
            z_knots = regionA["z_knots"][()]

            z_knots = z_knots[::downsample_Z]
            coeffsA = coeffsA[::downsample_Z]

            num_modes_A = coeffsA.shape[1]

            self.interp_A = self.build_with_same_backend(
                    StackedBicubicLinearInterpolatorInKernel,
                    args=[
                        w_knots,
                        u_knots,
                        z_knots,
                        coeffsA,
                    ],
                )

            try:
                regionB = f["regionB"]
                coeffsB = regionB["CoeffsRegionB"][()]

                w_knots = regionB["w_knots"][()]
                u_knots = regionB["u_knots"][()]
                z_knots = regionB["z_knots"][()]

                z_knots = z_knots[::downsample_Z]

                coeffsB = coeffsB[::downsample_Z]

                num_modes_B = coeffsB.shape[1]

                self.interp_B = self.build_with_same_backend(
                    StackedBicubicLinearInterpolatorInKernel,
                    args=[
                        w_knots,
                        u_knots,
                        z_knots,
                        coeffsB,
                    ],
                )
            except KeyError:
                pass

        assert num_modes_A == num_modes_B if hasattr(self, "interp_B") else True, "Number of modes in region A and region B must be the same."
        assert num_modes_A == self.num_modes, "Number of modes in region A must match the number of modes specified by the mode indices."
        self.z_values = self.xp.asarray(z_knots)

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        assert self.xp.all(xI == 1.0)  # all equatorial orbits with xI = 1
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        try:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a.get(),
                p.get(),
                e.get(),
                xI.get(),
                return_mask=True,
                kind="amplitude",
            )

        except AttributeError:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a,
                p,
                e,
                xI,
                return_mask=True,
                kind="amplitude",
            )
        z_check = z[0].item()

        region_mask = self.xp.asarray(region_mask)
        u = self.xp.asarray(u)
        w = self.xp.asarray(w)
        z = self.xp.asarray(z)

        for elem in [u, w, z]:
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError("Amplitude interpolant accessed out-of-bounds.")
            
        if mode_indices is not None:
            num_modes_eval = len(mode_indices)
        else:
            num_modes_eval = self.num_modes
        
        amps = self.xp.zeros(
            (region_mask.size, num_modes_eval), dtype=self.xp.complex128
        )
        if self.xp.any(region_mask):
            amps[region_mask, :] = self.interp_A(
                w[region_mask], u[region_mask], z_check, grid_indices=mode_indices
            )

        if self.xp.any(~region_mask):
            amps[~region_mask, :] = self.interp_B(
                w[~region_mask], u[~region_mask], z_check, grid_indices=mode_indices
            )

        return amps

    def _adjust_parameters_and_mode_indices(
        self,
        a: Union[float, xp_ndarray],
        p: Union[float, xp_ndarray],
        e: Union[float, xp_ndarray],
        xI: Union[float, xp_ndarray],
        specific_modes_arr: Optional[xp_ndarray] = None
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_xI(a, p, e, xI, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        a = parameters.get("a")
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            xI = parameters.get("xI")
        except KeyError:
            xI = self.xp.ones_like(p)

        return (a, p, e, xI)

class AmpInterpSchwarzEcc(SchwarzschildEccentric, AmplitudeLMKNAPEXBase):
    """Calculate Teukolsky amplitudes in the Schwarzschild eccentric regime with a bicubic spline interpolation.

    When called with arguments :math:`(a, p, e, xI)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This class is retained for legacy compatibility with the original Schwarzschild eccentric models. It is
    recommended to use `AmpInterpKerrEccEq` instead of this class.

    This module is available for GPU and CPU.

    args:
        filenames: The coefficients file names.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.SchwarzschildEccentric`.
    """

    filename: str
    """Coefficient file name."""

    interp_A: StackedBicubicInterpolator

    num_teuk_modes: int
    """Total number of mode amplitude grids this interpolant stores."""

    def __init__(
        self,
        filenames: Optional[List[str]] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        SchwarzschildEccentric.__init__(self, force_backend=force_backend, **kwargs)
        mode_indices = build_lmkn_mode_box(lmax=10, nmax=30, xp=self.xp)
        AmplitudeLMKNAPEXBase.__init__(self, mode_indices=mode_indices, force_backend=force_backend)

        if filenames is None:
            self.filename = "Teuk_amps_a0.0_lmax_10_nmax_30_new.h5"
        else:
            if isinstance(filenames, list):
                assert len(filenames) == 1
            self.filename = filenames[0]

        # check if user has the necessary data
        # if not, the data will automatically download
        from few import get_file_manager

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

        self.interp_A = self.build_with_same_backend(
                StackedBicubicInterpolator,
                args=[
                    example_spl.tck[0],
                    example_spl.tck[1],
                    tck_last_entry.copy(),
                ],
            )

        self.num_teuk_modes = self.interp_A.num_grids

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D
    
    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        assert a == 0.0
        assert self.xp.all(xI == 1.0)

        u = self.xp.asarray(schwarzecc_p_to_y(p, e, use_gpu=self.backend.uses_gpu))
        w = e.copy()

        # standard Numpy broadcasting
        if w.shape != u.shape:
            w, u = np.broadcast_arrays(w, u)

        shape = w.shape
        w = w.ravel()
        u = u.ravel()

        if w.size == 0 or u.size == 0:
            return np.zeros(shape, dtype=self.interp_A.coeff.dtype)

        z = self.interp_A(w, u, grid_indices=mode_indices)

        return z
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_xI(a, p, e, xI, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            a = parameters.get("a")
        except KeyError:
            a = self.xp.zeros_like(p)

        try:
            xI = parameters.get("xI")
        except KeyError:
            xI = self.xp.ones_like(p)

        return (a, p, e, xI)

    def __reduce__(self):
        return (self.__class__, (self.filename,))


class AmpInterpKerrGeneric(KerrGeneric, AmplitudeLMKNAPEXBase):
    def __init__(
        self,
        force_backend = None,
        **kwargs,
    ):
        KerrGeneric.__init__(self, force_backend=force_backend, **kwargs)
        mode_indices = build_lmkn_mode_box(lmax=6, kmax=6, nmax=30, xp=self.xp)
        AmplitudeLMKNAPEXBase.__init__(self, mode_indices=mode_indices, force_backend=force_backend)

        self.filename = (
            "ScottGenericAmps_1.h5"
        )

        # from few import get_file_manager

        # file_path = get_file_manager().get_file(self.filename)

        # with h5py.File(file_path, "r") as f:
        with h5py.File('./ScottGenericAmps_1.h5') as f:
            coeffsA = f["CoeffsRegionA"][()]
            w_knots = f["w_knots"][()]
            u_knots = f["u_knots"][()]
            x_knots = f["x_knots"][()]

            self.interp_A = self.build_with_same_backend(
                StackedBicubicLinearInterpolator,
                args=[
                    w_knots,
                    u_knots,
                    x_knots,
                    coeffsA,
                ],
            )

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        assert self.xp.all(a * xI <= 0.0) or self.xp.all(
            a * xI >= 0.0
        )  # either all prograde or all retrograde
        assert self.xp.all(a == 0.7)

        pLSO = self.xp.asarray(get_separatrix(a.item(), e, xI))
        u = self.xp.log2((p - pLSO + 8.999)/9)**0.25
        w = (e / (0.25 + 0.25 * u**2))**0.5

        u = self.xp.asarray(u)
        w = self.xp.asarray(w)
        xI = self.xp.asarray(xI)

        for elem in [u, w, xI]:
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError("Amplitude interpolant accessed out-of-bounds.")
        
        amps = self.interp_A(
            w, u, xI[:,None], grid_indices=mode_indices
        )

        return amps
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        # perform identity transformation because I do not know the data set (ZN)
        mode_indices = self.get_mode_indices(specific_modes_arr)
        return a, p, e, xI, self.xp.ones_like(mode_indices), mode_indices
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")
        xI = parameters.get("xI")

        try:
            a = parameters.get("a")
        except KeyError:
            a = self.xp.ones_like(p) * 0.7

        return (a, p, e, xI)