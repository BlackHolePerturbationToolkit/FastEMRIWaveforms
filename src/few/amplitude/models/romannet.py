from typing import Optional, Union

import h5py
import numpy as np
from scipy.interpolate import RectBivariateSpline

from ...core.citations import REFERENCE
from ...core.globals import get_file_manager, get_logger
from ...core.modules import (
    BackendLike,
    xp_ndarray,
)
from ...parameters.mappings.schwarzeccentric import schwarzecc_p_to_y
from ...parameters.models import SchwarzEccentricModelParameters
from ..base import AmplitudeLMKNPEXBase
from ..library import ModeBuilder


class SchwarzEccentricRomanAmplitude(AmplitudeLMKNPEXBase):
    """Calculate waveform mode amplitudes with a ROMAN.

    ROMAN stands for reduced-order models with artificial neurons. Please see
    the documentations for
    :class:`few.amplitude.base.AmplitudeLMKNPEXBase`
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
            :class:`few.amplitude.base.AmplitudeLMKNPEXBase`,
            :class:`few.core.modules.ParallelModuleBase`.
            Default is {}.

    """

    shareable = False  # resizes its work buffers (temp_mats, buffer_length) while evaluating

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
        mode_builder = ModeBuilder()
        mode_numbers = mode_builder(lmax=10, nmax=30)
        AmplitudeLMKNPEXBase.__init__(
            self,
            mode_numbers=mode_numbers,
            model_parameters=SchwarzEccentricModelParameters(kind="amplitude"),
            force_backend=force_backend,
        )
        # check if user has the necessary data
        # if not, the data will automatically download
        self.data_file = "SchwarzschildEccentricInput.hdf5"

        from few import get_file_manager

        # get information about this specific model from the file
        with h5py.File(get_file_manager().get_file(self.data_file), "r") as fp:
            num_mode_amps = fp.attrs["num_teuk_modes"]
            transform_factor = fp.attrs["transform_factor"]
            self.break_index = fp.attrs["break_index"]

        assert self.num_stored_modes == num_mode_amps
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
            # FEW v3 adopts a new polarisation convention under which these self-force amplitudes
            # carry the opposite overall sign to the stored data, so flip the sign after loading.
            # The amplitudes are linear in this reduced basis, so negating it negates them.
            self.transform_matrix *= -1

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
        mode_indices: Optional[xp_ndarray] = None,
        renormalize_amps: Optional[bool] = True,
        **kwargs,
    ) -> xp_ndarray:
        """Calculate waveform mode amplitudes for Schwarzschild eccentric.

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
        # waveform mode amplitudes (final output)
        mode_amps = self.xp.zeros(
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
            mode_amps,
            self.transform_matrix.T.flatten(),
            nn_out_mat,
            mat_out,
            input_len,
            self.break_index,
            self.transform_factor_inv,
            self.num_stored_modes,
        )

        # reshape the waveform mode amplitudes
        mode_amps = mode_amps.reshape(self.num_stored_modes, input_len).T

        # norm with respect to the flux interpolated by the bicubic spline
        if renormalize_amps:
            amp_norm = self.amp_norm_spline.ev(y, e)
            amp_for_norm = self.xp.sum(
                self.xp.abs(
                    self.xp.concatenate(
                        [mode_amps, self.xp.conj(mode_amps[:, ~self.m0mask])],
                        axis=1,
                    )
                )
                ** 2,
                axis=1,
            ) ** (1 / 2)

            # normalize
            factor = amp_norm / amp_for_norm
            mode_amps = mode_amps * factor[:, None]

        if mode_indices is not None:
            return mode_amps[:, mode_indices]
        else:
            return mode_amps
