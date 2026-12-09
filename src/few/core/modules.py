# Collection of base classes for FastEMRIWaveforms Packages

"""
The :code:`few.core.modules` module contains abstract base classes for the
various modules. When creating new modules, these classes should be used to maintain
a common interface and pass information related to each model.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Optional, Sequence, TypeVar, Union

import numpy as np

# Python imports
from ..cutils import CUDA_BACKENDS, Backend
from .citations import Citable
from .globals import get_backend, get_first_backend

xp_ndarray = TypeVar("xp_ndarray")
"""Generic alias for backend ndarray"""

BackendLike = Union[str, Backend, None]
"""Type hint to declare a backend in constructor."""


@dataclass
class ParallelResultBase:
    backend: Backend
    """Base class for results produced by parallel modules."""


def _reconstruct(cls, args, kwargs):
    """Unpickle an instance of ``cls`` by constructing it again from its recorded arguments."""
    return cls(*args, **kwargs)


class PicklesByReconstruction:
    """
    Mixin pickling an object by reconstruction: its constructor arguments are recorded at
    creation, and unpickling calls the constructor again with them.

    For objects whose state cannot be pickled (compiled splines, backend modules) but can be
    rebuilt from their arguments, e.g. by reloading a data file. Backends among the arguments
    are recorded by name, as :class:`~few.cutils.Backend` objects cannot be pickled.
    """

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance._init_args = (args, kwargs)
        return instance

    def __reduce__(self):
        args, kwargs = self._init_args

        def by_name(value):
            return value.name if isinstance(value, Backend) else value

        args = tuple(by_name(value) for value in args)
        kwargs = {key: by_name(value) for key, value in kwargs.items()}
        return (_reconstruct, (type(self), args, kwargs))


class ParallelModuleBase(Citable):
    """
    Base class for modules that can use a GPU (or revert back to CPU).

    This class mainly handles backend selection. Each backend offers accelerated
    computations on a specific device (cpu, CUDA 11.x enabled GPU, CUDA 12.x enabled GPU).

    args:
        force_backend (str, optional): Name of the backend to use
    """

    _backend_name: str

    def __init__(self, /, force_backend: BackendLike = None):
        if force_backend is not None:
            if isinstance(force_backend, Backend):
                force_backend = force_backend.name
            self._backend_name = get_backend(force_backend).name
        else:
            self._backend_name = get_first_backend(self.supported_backends()).name

    # The backend and its array module are looked up once and kept on the instance (`xp` is read
    # on nearly every array operation). They cannot be pickled, so they are dropped from the
    # pickled state and looked up again on first use after unpickling.
    _UNPICKLED_CACHES = ("_backend_cache", "_xp_cache")

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in self._UNPICKLED_CACHES:
            state.pop(key, None)
        return state

    @property
    def backend(self) -> Backend:
        """Access the underlying backend."""
        backend = self.__dict__.get("_backend_cache")
        if backend is None:
            backend = self.__dict__["_backend_cache"] = get_backend(self._backend_name)
        return backend

    @classmethod
    def supported_backends(cls) -> Sequence[str]:
        """List of backends supported by a parallel module by order of preference."""
        raise NotImplementedError(
            "Class {} does not implement the supported_backends method.".format(cls)
        )

    @staticmethod
    def CPU_ONLY() -> list[str]:
        """List of supported backend for CPU only class"""
        return ["cpu"]

    @staticmethod
    def GPU_RECOMMENDED() -> list[str]:
        """List of supported backends for GPU-recommended class with CPU support"""
        return [*CUDA_BACKENDS, "cpu"]

    @staticmethod
    def CPU_RECOMMENDED_WITH_GPU_SUPPORT() -> list[str]:
        """List of supported backends for CPU-recommended class with GPU support"""
        return ["cpu", *CUDA_BACKENDS]

    @staticmethod
    def GPU_ONLY() -> list[str]:
        """List of supported backends for GPU-only class"""
        return [*CUDA_BACKENDS]

    @property
    def xp(self) -> types.ModuleType:
        """Return the module providing ndarray capabilities"""
        xp = self.__dict__.get("_xp_cache")
        if xp is None:
            xp = self.__dict__["_xp_cache"] = self.backend.xp
        return xp

    @property
    def backend_name(self) -> str:
        """Return the name of current backend"""
        return self.backend.name

    ParallelModuleDerivate = TypeVar(
        "ParallelModuleDerivate", bound="ParallelModuleBase"
    )

    def build_with_same_backend(
        self,
        module_class: type[ParallelModuleDerivate],
        args: Optional[list] = None,
        kwargs: Optional[dict] = None,
    ) -> ParallelModuleDerivate:
        """
        Build an instance of `module_class` with same backend as current object.

        args:
          module_class: class of the object to be built, must derive from ParallelModuleBase
          args (list, optional): positional arguments for module_class constructor
          kwargs (dict, optional): keyword arguments for module_class constructor
                                   (the 'force_backend' argument will be ignored and replaced)
        """
        args = [] if args is None else args
        return module_class(*args, **self.adapt_backend_kwargs(kwargs=kwargs))

    def adapt_backend_kwargs(self, kwargs: Optional[dict] = None) -> dict:
        """Adapt a set of keyword arguments to add/set 'force_backend' to current backend"""
        if kwargs is None:
            kwargs = {}
        kwargs["force_backend"] = self.backend_name
        return kwargs


class ParametrizationAPEXBase(ParallelModuleBase):
    """
    Base class for APEX parametrization modules.

    This class creates shared traits between different implementations that rely on
    the (a,p,e,xI) parametrization. Particularly, this class includes descriptive traits as well as
    the sanity check class method that should be used in all implementations of
    this model. This method can be overwritten if necessary.
    """

    def __init__(self, force_backend: Optional[BackendLike] = None, *args):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

    def sanity_check_parameters(
        self,
        a: Union[float, xp_ndarray],
        p: Union[np.ndarray, xp_ndarray],
        e: Union[np.ndarray, xp_ndarray],
        xI: Union[np.ndarray, xp_ndarray],
    ):
        """Sanity check on parameters output from the trajectory module.

        Make sure parameters are within allowable ranges.

        args:
            a: Dimensionless spin of massive black hole.
            p: Array of semi-latus rectum values produced by
                the trajectory module.
            e: Array of eccentricity values produced by
                the trajectory module.
            xI: Array of cosine(inclination) values produced by the trajectory module.

        Raises:
            ValueError: If any of the trajectory points are not allowed.
            warn: If any points in the trajectory are allowable,
                but outside calibration region.

        """

        if np.any(e < 0.0):
            raise ValueError("Members of e array are less than zero.")

        if np.any(p < 0.0):
            raise ValueError("Members of p array are less than zero.")

        if np.any(abs(a) > 1.0):
            raise ValueError("Members of a array have a magnitude greater than one.")

        if np.any(abs(xI) > 1.0):
            raise ValueError("Members of xI array have a magnitude greater than one.")
