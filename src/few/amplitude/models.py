
import h5py
import numpy as np
from copy import deepcopy
from typing import Optional, Union, List
from scipy.interpolate import RectBivariateSpline
from few.utils.globals import get_logger
from ..utils.globals import get_file_manager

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
from ..utils.citations import REFERENCE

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

    When called with arguments :math:`(a, p, e, x)`, these parameters are transformed into a set of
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
    downsample_Z: int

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
        self.downsample_Z = downsample_Z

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

    def __reduce__(self):
        return (self.__class__, (self.filename, self.downsample_Z))

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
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
        assert self.xp.all(x == 1.0)  # all equatorial orbits with x = 1
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        try:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a.get(),
                p.get(),
                e.get(),
                x.get(),
                return_mask=True,
                kind="amplitude",
            )

        except AttributeError:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a,
                p,
                e,
                x,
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
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_x(a, p, e, x, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, x) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, x) arrays.
        """
        a = parameters.get("a")
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            x = parameters.get("x")
        except KeyError:
            x = self.xp.ones_like(p)

        return (a, p, e, x)

class AmpInterpSchwarzEcc(SchwarzschildEccentric, AmplitudeLMKNAPEXBase):
    """Calculate Teukolsky amplitudes in the Schwarzschild eccentric regime with a bicubic spline interpolation.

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

    interp_A: StackedBicubicInterpolator

    def __init__(
        self,
        filename: Optional[str] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        SchwarzschildEccentric.__init__(self, force_backend=force_backend, **kwargs)
        mode_indices = build_lmkn_mode_box(lmax=10, nmax=30, xp=self.xp)
        AmplitudeLMKNAPEXBase.__init__(self, mode_indices=mode_indices, force_backend=force_backend)

        if filename is None:
            self.filename = "Teuk_amps_a0.0_lmax_10_nmax_30_new.h5"
        else:
            self.filename = filename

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

        self.interp_A = self.build_with_same_backend(
                StackedBicubicInterpolator,
                args=[
                    example_spl.tck[0],
                    example_spl.tck[1],
                    tck_last_entry.copy(),
                ],
            )

        assert self.num_stored_modes == self.interp_A.num_grids

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D
    
    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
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
            return np.zeros(shape, dtype=self.interp_A.coeff.dtype)

        z = self.interp_A(w, u, grid_indices=mode_indices)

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
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_x(a, p, e, x, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, x) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, x) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            a = parameters.get("a")
        except KeyError:
            a = None
        
        if a is None:
            a = self.xp.zeros_like(p)

        try:
            x = parameters.get("x")
        except KeyError:
            x = None

        if x is None:
            x = self.xp.ones_like(p)

        return (a, p, e, x)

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
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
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
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        assert self.xp.all(a * x <= 0.0) or self.xp.all(
            a * x >= 0.0
        )  # either all prograde or all retrograde
        assert self.xp.all(a == 0.7)

        pLSO = self.xp.asarray(get_separatrix(a.item(), e, x))
        u = self.xp.log2((p - pLSO + 8.999)/9)**0.25
        w = (e / (0.25 + 0.25 * u**2))**0.5

        u = self.xp.asarray(u)
        w = self.xp.asarray(w)
        x = self.xp.asarray(x)

        for elem in [u, w, x]:
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError("Amplitude interpolant accessed out-of-bounds.")
        
        amps = self.interp_A(
            w, u, x[:,None], grid_indices=mode_indices
        )

        return amps
    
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
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, transformation prefactors, and relevant mode indices.
        """
        # perform identity transformation because I do not know the data set (ZN)
        mode_indices = self.get_mode_indices(specific_modes_arr)
        return a, p, e, x, self.xp.ones_like(mode_indices), mode_indices
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, x) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, x) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")
        x = parameters.get("x")

        try:
            a = parameters.get("a")
        except KeyError:
            a = self.xp.ones_like(p) * 0.7

        return (a, p, e, x)
    
class RomanAmplitude(SchwarzschildEccentric, AmplitudeLMKNAPEXBase):
    """Calculate Teukolsky amplitudes with a ROMAN.

    ROMAN stands for reduced-order models with artificial neurons. Please see
    the documentations for
    :class:`few.utils.baseclasses.SchwarzschildEccentric`
    for overall aspects of these models.

    A reduced order model is computed for :math:`A_{lmn}`. The data sets that
    are provided over a grid of :math:`(p,e)` were provided by Scott Hughes.

    A feed-foward neural network is then trained on the ROM. Its weights are
    used in this module.

    When the user inputs :math:`(p,e)`, the neural network determines
    coefficients for the modes in the reduced basic and transforms it back to
    amplitude space.

    This module is available for GPU and CPU.


    args:
        buffer_length (int, optional): Number of points to initialize for
            buffers. This allows the user to limit memory usage. However, if the
            user requests more length, a warning will be thrown and the
            buffer_length will be increased accordingly and arrays reallocated.
            Default is 1000.
        **kwargs (dict, optional): Keyword arguments for the base classes:
            :class:`few.utils.baseclasses.SchwarzschildEccentric`,
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.ParallelModuleBase`.
            Default is {}.

    """

    def attributes_RomanAmplitude(self):
        """
        attributes:
            few_dir (str): absolute path to the FastEMRIWaveforms directory
            break_index (int): length of output vector from network divded by 2.
                It is really the number of pairs of real and imaginary numbers.
            neural_layer (obj): C++ class for computing neural network operations
            transform_output(obj): C++ class for transforming output from
                neural network in the reduced basis to the full amplitude basis.
            num_stored_modes (int): number of stored complex waveform modes in the data file.
            transform_factor_inv (double): Inverse of the scalar transform factor.
                For this model, that is 1000.0.
            buffer_length (int): This class uses buffers. This is the maximum length
                the user expects for the input arrays.
            weights (list of xp.ndarrays): List of the weight matrices for each
                layer of the neural network. They are flattened for entry into
                C++ in column-major order. They have shape (dim1, dim2).
            bias (list of xp.ndarrays): List of the bias arrays for each layer
                of the neural network. They have shape (dim2,).
            dim1 (list of int): List of 1st dimension length in each layer.
            dim2 (list of int): List of 2nd dimension length in each layer.
            num_layers (int): Number of layers in the neural network.
            transform_matrix (2D complex128 xp.ndarray): Matrix for tranforming
                output of neural network onto original amplitude basis.
            max_num (int): Figures out the maximum dimension of all weight matrices
                for buffers.
            temp_mats (len-2 list of double xp.ndarrays): List that holds
                temporary matrices for neural network evaluation. Each layer switches
                between which is the input and output to properly interface with
                cBLAS/cuBLAS.
            run_relu_arr  (1D int xp.ndarray): Array holding information about
                whether each layer will run the relu activation. All layers have
                value 1, except for the last layer with value 0.

        """
        pass

    def __init__(self, buffer_length=1000, force_backend: BackendLike = None, **kwargs):
        SchwarzschildEccentric.__init__(self, force_backend=force_backend, **kwargs)
        mode_indices = build_lmkn_mode_box(lmax=10, nmax=30, xp=self.xp)
        AmplitudeLMKNAPEXBase.__init__(self, mode_indices=mode_indices, force_backend=force_backend)

        # check if user has the necessary data
        # if not, the data will automatically download
        self.data_file = "SchwarzschildEccentricInput.hdf5"

        from few import get_file_manager

        # get information about this specific model from the file
        with h5py.File(get_file_manager().get_file(self.data_file), "r") as fp:
            num_teuk_modes = fp.attrs["num_teuk_modes"]
            transform_factor = fp.attrs["transform_factor"]
            self.break_index = fp.attrs["break_index"]

        assert self.num_stored_modes == num_teuk_modes
        self.transform_factor_inv = 1 / transform_factor

        self.buffer_length = buffer_length

        self._initialize_weights()

        # setup amplitude normalization
        y_in, e_in, norm = np.genfromtxt(
            get_file_manager().get_file("AmplitudeVectorNorm.dat")
        ).T

        num_y = len(np.unique(y_in))
        num_e = len(np.unique(e_in))

        self.amp_norm_spline = RectBivariateSpline(
            np.unique(y_in), np.unique(e_in), norm.reshape(num_e, num_y).T
        )

    @property
    def neural_layer(self):
        return self.backend.neural_layer_wrap

    @property
    def transform_output(self):
        return self.backend.transform_output_wrap

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.ROMANNET] + super().module_references()

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _initialize_weights(self):
        # initalize weights/bias/dimensions for the neural network

        self.weights = []
        self.bias = []
        self.dim1 = []
        self.dim2 = []

        # get highest layer number
        self.num_layers = 0

        # extract all necessary information from the file
        with h5py.File(get_file_manager().get_file(self.data_file), "r") as fp:
            for key, value in fp.items():
                if key == "reduced_basis":
                    continue

                layer_num = int(key[1:])

                if layer_num > self.num_layers:
                    self.num_layers = layer_num

            for i in range(1, self.num_layers + 1):
                temp = {}
                for let in ["w", "b"]:
                    mat = fp.get(let + str(i))[:]
                    temp[let] = self.xp.asarray(mat)

                self.weights.append(temp["w"])
                self.bias.append(temp["b"])
                self.dim1.append(temp["w"].shape[0])
                self.dim2.append(temp["w"].shape[1])

            # get the post network transform matrix
            self.transform_matrix = self.xp.asarray(fp["reduced_basis"])

        # longest length in any dimension for buffers
        self.max_num = np.max([self.dim1, self.dim2])

        # declare buffers
        # each layer will alternate between these arrays as the input and output
        # of the layer. The input is multiplied by the layer weight.
        self.temp_mats = [
            self.xp.zeros((self.max_num * self.buffer_length,), dtype=self.xp.float64),
            self.xp.zeros((self.max_num * self.buffer_length,), dtype=self.xp.float64),
        ]

        # array for letting C++ know if the layer is activated
        self.run_relu_arr = np.ones(self.num_layers, dtype=int)
        self.run_relu_arr[-1] = 0

    def _evaluate_amplitudes(
            self, 
            a: Union[float, xp_ndarray], 
            p: Union[float, xp_ndarray], 
            e: Union[float, xp_ndarray], 
            x: Union[float, xp_ndarray], 
            *args, 
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
            renormalize_amps: Optional[bool] =True, 
            **kwargs
        ) -> xp_ndarray:
        """Calculate Teukolsky amplitudes for Schwarzschild eccentric.

        This function takes the inputs the trajectory in :math:`(p,e)` as arrays
        and returns the complex amplitude of all modes to adiabatic order at
        each step of the trajectory.

        args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
            renormalize_amps (bool, optional): If True, the amplitudes are
                renormalized with respect to the flux interpolated by a
                bicubic spline. This should slightly improve the accuracy
                of the mode amplitudes. Default is True.
            **kwargs (dict, placeholder): Added to create flexibility when calling different
                amplitude modules. It is not used.

        returns:
            An array of complex mode amplitudes.
        """
        input_len = len(p)

        # check ifn input_len is greater than the buffer_length attribute
        # if so reset the buffers and update the attribute
        if input_len > self.buffer_length:
            get_logger().warning(
                "Input length %u is larger than initial buffer_length (%u). Reallocating preallocated arrays for this size.",
                input_len,
                self.buffer_length,
            )
            self.buffer_length = input_len

            self.temp_mats = [
                self.xp.zeros(
                    (self.max_num * self.buffer_length,), dtype=self.xp.float64
                ),
                self.xp.zeros(
                    (self.max_num * self.buffer_length,), dtype=self.xp.float64
                ),
            ]

        # the input is (y, e)
        y = schwarzecc_p_to_y(p, e, use_gpu=self.backend.uses_cupy)

        # column-major single dimensional array input
        input = self.xp.concatenate([y, e])

        # fill first temporary matrix
        self.temp_mats[0][: 2 * input_len] = input

        # setup arrays
        # teukolsky mode (final output)
        teuk_modes = self.xp.zeros(
            (input_len * self.num_stored_modes,), dtype=self.xp.complex128
        )

        # neural network output
        nn_out_mat = self.xp.zeros(
            (input_len * self.break_index,), dtype=self.xp.complex128
        )

        # run the neural network
        for i, (weight, bias, run_relu) in enumerate(
            zip(self.weights, self.bias, self.run_relu_arr)
        ):
            # set temporary input and output matrix
            mat_in = self.temp_mats[i % 2]
            mat_out = self.temp_mats[(i + 1) % 2]

            # get shape information
            m = len(p)
            k, n = weight.shape

            # run the C++ neural net layer
            self.neural_layer(
                mat_out, mat_in, weight.T.flatten(), bias, m, k, n, run_relu
            )

        # transform the neural net ouput back to the amplitude space
        self.transform_output(
            teuk_modes,
            self.transform_matrix.T.flatten(),
            nn_out_mat,
            mat_out,
            input_len,
            self.break_index,
            self.transform_factor_inv,
            self.num_stored_modes,
        )

        # reshape the teukolsky modes
        teuk_modes = teuk_modes.reshape(self.num_stored_modes, input_len).T

        # norm with respect to the flux interpolated by the bicubic spline
        if renormalize_amps:
            amp_norm = self.amp_norm_spline.ev(y, e)
            amp_for_norm = self.xp.sum(
                self.xp.abs(
                    self.xp.concatenate(
                        [teuk_modes, self.xp.conj(teuk_modes[:, self.m0mask])],
                        axis=1,
                    )
                )
                ** 2,
                axis=1,
            ) ** (1 / 2)

            # normalize
            factor = amp_norm / amp_for_norm
            teuk_modes = teuk_modes * factor[:, None]

        if mode_indices is not None:
            return teuk_modes[:, mode_indices]
        else:
            return teuk_modes
        
STOCK_AMPLITUDE_OPTIONS = {
    "AmpInterpKerrEccEq": AmpInterpKerrEccEq,
    "AmpInterpSchwarzEcc": AmpInterpSchwarzEcc,
    "RomanAmplitude": RomanAmplitude,
}
