"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Union

import numpy as np

from ...core.exceptions import (
    InterpolantOutOfBoundsException,
    InterpolantOutOfBoundsNoFallbackException,
)
from ...core.modules import PicklesByReconstruction
from ...odeint.base import ODEBase
from ...parameters.base import ModelParameters
from ...parameters.masses import populate_dict_with_mass_parameters
from ..geodesic import get_separatrix


class MultiscaleBinaryODEBase(ODEBase):
    """
    A baseclass for handling the evaluation of ODE derivatives in the trajectory module.

    To define a new trajectory function, subclass this function and define `evaluate_rhs`.
    Typically an inspiral class is desired; in this case, subclass `InspiralPEXBase` instead.
    Make sure to update the relevant class attributes as well.
    See the documentation for examples on how to do this.
    """

    def set_parameters(self, parameters: dict):
        """
        This function sets the parameters of the model, and populates the parameters with
        common variations on mass parameter inputs (e.g. total mass, symmetric mass ratio).

        Arguments:
            parameters: A dictionary of parameters.
        """
        super().set_parameters(parameters)
        self.parameters = populate_dict_with_mass_parameters(self.parameters)

    @abstractmethod
    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        """
        This function returns the distance to the boundary of the model domain in the direction of
        forwards-in-time integration. This is used to terminate trajectories integrating forwards in
        time when they reach the leading edge of the model's domain of validity.

        Subclasses must implement this. Inspiral models (`InspiralPEXBase`) stop at the inner
        edge of their domain (the separatrix side). Note that the returned value must be
        positive within the domain of validity and cross zero at the boundary.
        """
        raise NotImplementedError(
            "distance_to_forward_boundary must be implemented when subclassing MultiscaleBinaryODEBase."
        )

    @abstractmethod
    def distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        """
        This function returns the distance to the boundary of the model domain in the direction of
        backwards-in-time integration (i.e. the outer grid boundary for numerical models). This can be
        used to terminate trajectories integrating backwards in time when they reach the outer boundary
        of the grid.

        Subclasses must implement this. Inspiral models (`InspiralPEXBase`) stop at the outer
        edge of their domain unless a fallback extends them beyond it. Note that the returned
        value must be positive within the domain of validity and cross zero at the boundary.
        """
        raise NotImplementedError(
            "distance_to_backward_boundary must be implemented when subclassing MultiscaleBinaryODEBase."
        )


class InspiralPEXBase(MultiscaleBinaryODEBase):
    """
    A further-specialized baseclass for inspiral trajectories, which includes some additional attributes and methods
    relevant for inspirals under the quasi-Keplerian parameterisation (or one connected to it by a transformation).
    """

    p_sep_cache: Optional[float] = None
    """
    Cached value of the separatrix, for the state in `_p_sep_cache_key`. Read it through
    `get_separatrix_cache`, which recomputes it whenever the state differs.
    """

    _p_sep_cache_key: Optional[tuple] = None
    """
    The state vector (as a tuple) for which `p_sep_cache` is valid. Reset whenever the
    parameters are set, as the separatrix also depends on the spin.
    """

    _p_sep_cache_ex: Optional[tuple] = None
    """The ``(e, x)`` that `p_sep_cache` was computed at, so that `parameter_interval` (which
    takes a point, not a state) only reuses it when it applies."""

    state_vector_coordinates: str = "pex"
    """
    The coordinates in which this model's state vector is evolved. This is used to determine the
    order of the state vector and the meaning of its components. It is also used to determine
    the order of the arguments passed to `get_pex`, which is model-specific and must be implemented by subclasses.
    """

    @property
    @abstractmethod
    def model_parameters_class(self) -> type[ModelParameters]:
        """
        The model parameters class describing this family of models. Subclasses must implement this property.
        """
        raise NotImplementedError(
            "model_parameters_class must be implemented when subclassing InspiralPEXBase."
        )

    def __init__(self, *args, bounded: bool = True, **kwargs):
        """
        Initialise the inspiral base class.

        The model parameters are built from :attr:`state_vector_coordinates` (the coordinates
        this variant evolves its state vector in) and this family's
        :attr:`model_parameters_class`.

        Arguments:
            bounded: If True, the model parameters carry a grid domain and bounds are enforced;
                if False, no domain is attached (out-of-grid fallback in place).
            **kwargs: Additional keyword arguments, for flexibility. Also passed to the fallback when it is instantiated.
        """
        self.model_parameters = self.model_parameters_class(
            kind="trajectory",
            state_vector_coordinates=self.state_vector_coordinates,
            bounded=bounded,
        )
        super().__init__(*args, **kwargs)

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    @abstractmethod
    def get_pex(self, state_vector: np.ndarray) -> tuple[float, float, float]:
        """
        This function returns the p, e, and x values from the state vector or parameters.
        As this is model-specific, it must be implemented when subclassing InspiralPEXBase.

        Arguments:
            state_vector: A state vector array.

        Returns:
            p, e, x: The p, e, and x values from the state vector or parameters.
        """
        raise NotImplementedError(
            "get_pex must be implemented when subclassing InspiralPEXBase."
        )

    def boyer_lindquist_angles(
        self, state_vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the Kerr Boyer-Lindquist action angles ``(Phi_phi, Phi_theta, Phi_r)`` corresponding
        to the phases evolved by this model.

        By default, the model phases are by definition the Kerr Boyer-Lindquist action angles.
        Models with phase variables that are a different combination of the
        action angles (e.g. a relabelling of the azimuthal phase for retrograde orbits) must
        override this method to undo that relabelling.

        Phases that the model does not evolve (e.g. ``Phi_theta`` for equatorial models) are
        returned as zeros. As for :meth:`get_pex`, the model parameters must already be set.

        Arguments:
            state_vector: A state vector of shape ``(n_state_elements,)``, or a sequence of
                state vectors of shape ``(n_state_elements, n_points)``.

        Returns:
            The Kerr Boyer-Lindquist action angles ``(Phi_phi, Phi_theta, Phi_r)``, each with shape
            ``state_vector.shape[1:]``.
        """
        state_vector = np.asarray(state_vector)
        angles = []
        for label in ("Phi_phi", "Phi_theta", "Phi_r"):
            if label in self.phase_labels:
                angles.append(state_vector[self.state_element_index(label)].copy())
            else:
                angles.append(np.zeros(state_vector.shape[1:]))
        return tuple(angles)

    def parameter_interval(
        self,
        name: str,
        p: float = None,
        e: float = None,
        x: float = None,
        *,
        inner_edges: bool = True,
    ) -> tuple[float, float]:
        """
        The ``(lo, hi)`` domain-of-validity interval for a canonical coordinate, obtained
        through the domain's generic :meth:`~few.parameters.domains.Domain.interval` accessor
        rather than any coordinate-specific edge method (``min_p``/``max_p``/``max_e``).

        The ODE works in canonical ``(chi1, p, e, x)`` (``get_pex`` has already undone any state
        transform), so this queries the domain directly; the current spin and cached separatrix
        are supplied as context so the domain can evaluate coupled edges.

        Arguments:
            name: The canonical coordinate to bound, e.g. ``"p"`` or ``"e"``.
            p, e, x: The current point; only those an edge actually depends on need be given.
            inner_edges: If False, only the outer edges (see
                :meth:`~few.parameters.domains.Domain.interval`).

        Returns:
            The ``(lo, hi)`` interval for ``name``.
        """
        canonical = {
            "chi1": self.parameters.get("chi1", 0.0),
            "p": p,
            "e": e,
            "x": x,
            # reuse the cached separatrix only if it was computed at this (e, x)
            "p_sep": self.p_sep_cache if (e, x) == self._p_sep_cache_ex else None,
        }
        return self.model_parameters.domain.interval(
            name, canonical, inner_edges=inner_edges
        )

    def get_min_p(self, e: float, x: float) -> float:
        """
        The smallest semi-latus rectum this model can be evaluated at, for the given
        eccentricity and inclination. Routes through :meth:`parameter_interval`, so the domain
        edge and its connection to the physics stay owned by the model parameters.

        Arguments:
            e: The eccentricity value.
            x: The inclination value.

        Returns:
            The minimum p value for the given e and x values.
        """
        return self.parameter_interval("p", e=e, x=x)[0]

    def get_separatrix_cache(self, state_vector: np.ndarray) -> float:
        """
        Returns the value of the separatrix given input state vector, computing
        and caching it only if `state_vector` differs from the last cached call.

        Subclass users can override this function to implement caching of
        quantities that are expensive to compute and are used multiple times
        during the evaluation of the ODE rhs.
        This function is called before `evaluate_rhs` when this class is called.
        """
        key = tuple(state_vector)  # a tuple compare is ~10x cheaper than np.array_equal
        if key != self._p_sep_cache_key:
            _, e, x = self.get_pex(state_vector)
            self.p_sep_cache = get_separatrix(self.parameters.get("chi1", 0.0), e, x)
            self._p_sep_cache_key = key
            self._p_sep_cache_ex = (e, x)
        return self.p_sep_cache

    def set_parameters(self, parameters: dict):
        super().set_parameters(parameters)
        # the cached separatrix belongs to the old parameters (it depends on the spin)
        self.p_sep_cache = None
        self._p_sep_cache_key = None
        self._p_sep_cache_ex = None
        self._boundary_kernel_args_cache = None

    def cache(self, state_vector: np.ndarray):
        """
        Caches the value of the separatrix given input state vector.

        Subclass users can override this function to implement caching of
        quantities that are expensive to compute and are used multiple times
        during the evaluation of the ODE rhs.
        This function is called before `evaluate_rhs` when this class is called.
        """
        # one writer, so that the cached value and the state it belongs to always move together
        self.get_separatrix_cache(state_vector)

    # The flux models' right-hand sides also go through these. `get_pex` is not listed: the stock
    # coordinate variants define it below the class implementing `get_rhs_kernel`, and a
    # different `get_pex` would come with different state vector labels anyway.
    _RHS_KERNEL_METHODS = MultiscaleBinaryODEBase._RHS_KERNEL_METHODS + (
        "get_forcing_functions",
        "get_separatrix_cache",
    )

    _boundary_kernel = None
    """The jitted boundary kernel (see `ODEBase.get_boundary_kernel`) of this model, if any."""

    _boundary_domain_class = None
    """The domain class whose edges `_boundary_kernel` reproduces."""

    _BOUNDARY_KERNEL_METHODS = (
        "distance_to_forward_boundary",
        "distance_to_backward_boundary",
        "generic_distance_to_forward_boundary",
        "generic_distance_to_backward_boundary",
        "fallback_covers_outer_edges",
        "parameter_interval",
        "get_min_p",
        "get_separatrix_cache",
        "get_pex",
        "get_boundary_kernel_args",
    )
    """Methods through which the generic distances are evaluated. The kernel is not used if a
    subclass of the model defining it replaces any of them."""

    _boundary_kernel_args_cache: Optional[tuple] = None
    """``(key, args)`` for the boundary kernel, rebuilt when the parameters or domain change."""

    def _boundary_kernel_owner(self) -> Optional[type]:
        """The class (in the MRO) that set `_boundary_kernel`, if it set one."""
        for cls in type(self).__mro__:
            if "_boundary_kernel" in cls.__dict__:
                return cls if cls.__dict__["_boundary_kernel"] is not None else None
        return None

    def _boundary_kernel_supported(self) -> bool:
        """Whether `_boundary_kernel` reproduces this model's boundary distances.
        """
        owner = self._boundary_kernel_owner()
        if owner is None:
            return False
        domain = self.model_parameters.domain
        domain_class = owner._boundary_domain_class
        if domain_class is None or type(domain) is not domain_class:
            return False
        if type(domain.symmetry) is not type(domain_class.symmetry):
            return False
        if self.fallback_covers_outer_edges:
            return False
        return all(
            getattr(type(self), name) is getattr(owner, name)
            for name in self._BOUNDARY_KERNEL_METHODS
        )

    def get_boundary_kernel(self) -> Optional[Callable]:
        if not self._boundary_kernel_supported():
            return None
        return self._boundary_kernel

    def _boundary_distance_from_kernel(
        self, state_vector: np.ndarray, integrate_backwards: bool
    ) -> Optional[float]:
        """The boundary distance from the jitted kernel, or None where the kernel is unavailable
        or returns NaN (where the generic methods raise), so the caller falls back to them."""
        kernel = self.get_boundary_kernel()
        if kernel is None:
            return None
        domain = self.model_parameters.domain
        try:
            key = (
                self.parameters.get("chi1", 0.0),
                self.parameters.get("x", 1.0),
                id(domain),
                tuple(sorted(vars(domain).items())),
            )
            hash(key)
        except TypeError:  # unhashable domain state: rebuild the args every time
            key = None
        cache = self._boundary_kernel_args_cache
        if key is None or cache is None or cache[0] != key:
            cache = self._boundary_kernel_args_cache = (key, self.get_boundary_kernel_args())
        distance = kernel(
            np.ascontiguousarray(state_vector, dtype=np.float64), integrate_backwards, cache[1]
        )
        return None if np.isnan(distance) else float(distance)

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        """
        The distance to the forwards-in-time boundary of the model domain, which for inspirals
        is the inner edge of the domain of validity.

        The edge is owned by the model parameters (`get_min_p`), so the trajectory terminates
        at `p = min_p(e, x)`. Models with a jitted boundary kernel evaluate it there, which
        reproduces `generic_distance_to_forward_boundary` without its Python overheads.

        The user can overwrite this function to implement a different forwards termination
        condition according to a specific model. Note that the returned value must be positive
        within the domain of validity and cross zero at the boundary.
        """
        distance = self._boundary_distance_from_kernel(state_vector, False)
        if distance is None:
            return self.generic_distance_to_forward_boundary(state_vector)
        return distance

    def generic_distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        """
        `distance_to_forward_boundary` evaluated through the model parameters' domain in Python.
        The separatrix is cached first so that `get_min_p` can reuse it.
        """
        p, e, x = self.get_pex(state_vector)
        self.get_separatrix_cache(state_vector)

        return p - self.get_min_p(e, x)

    @property
    def fallback_covers_outer_edges(self) -> bool:
        """
        True when the flux interpolant has a fallback able to return this model's
        ``_fallback_convention``: the fallback (e.g. PN) then takes over beyond the outer edges
        of the grid, so the model extends past them. The inner edges are never covered by the
        fallback. A fallback that does not declare its ``conventions`` is trusted to cover them.
        """
        interpolant = getattr(self, "flux_interpolant", None)
        fallback = getattr(interpolant, "fallback", None)
        if fallback is None:
            return False
        supported = getattr(fallback, "conventions", None)
        convention = getattr(self, "_fallback_convention", None)
        return supported is None or convention is None or convention in supported

    @property
    def flux_outer_edge_margin(self) -> float:
        """The margin beyond the outer grid edges within which the flux is set to the value
        at the edge: the :attr:`outer_edge_margin` set by the integrator, unless a fallback takes
        over beyond the outer edges, in which case it is zero so that the fallback is used there."""
        if self.fallback_covers_outer_edges:
            return 0.0
        return self.outer_edge_margin

    def distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        """
        The distance to the backwards-in-time boundary of the model domain: the outer edges of
        the domain (in ``p`` and ``e``), unless a fallback extends the model beyond them, in
        which case no backward boundary is imposed. Models with a jitted boundary kernel
        evaluate it there, which reproduces `generic_distance_to_backward_boundary`.

        Negative once the state lies beyond an outer edge. The user can overwrite this function
        to implement a different backwards termination condition.
        """
        distance = self._boundary_distance_from_kernel(state_vector, True)
        if distance is None:
            return self.generic_distance_to_backward_boundary(state_vector)
        return distance

    def generic_distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        """`distance_to_backward_boundary` evaluated through the model parameters' domain in
        Python."""
        domain = self.model_parameters.domain
        if self.fallback_covers_outer_edges or domain is None:
            return 1e100

        p, e, x = self.get_pex(state_vector)
        self.get_separatrix_cache(state_vector)  # the edges read the cached separatrix
        values = {"p": p, "e": e}
        # outer edges only: an upper edge coupled to the inner edge (a max_e inverting min_p) is
        # where a forward integration ends, so a backward one starting there must not stop on it
        distances = [
            self.parameter_interval(name, p, e, x, inner_edges=False)[1] - values[name]
            for name in domain.constrains
        ]
        nearest = min(abs(d) for d in distances)
        return -nearest if any(d < 0 for d in distances) else nearest


class InterpolantWithOptionalFallback(PicklesByReconstruction, ABC):
    """
    This base class acts as a scaffold for the interpolation requirements of specific models.
    Subclasses are responsible for loading, storing and interpolating data. Multiple datasets
    can be handled by the same Interpolant class for more efficient access.

    They also implement safeguards against out-of-bounds interpolation, and can be provided with a callable
    fall-back for when accessing the interpolant out of bounds (e.g. Post-Newtonian information).

    Instances pickle by reconstruction (:class:`~few.core.modules.PicklesByReconstruction`),
    reloading the data, as the compiled splines themselves cannot be pickled.
    """

    def __init__(
        self,
        model_parameters: ModelParameters,
        fallback: Optional[Callable] = None,
        **kwargs,
    ):
        """
        Initialise the interpolant.

        Arguments:
            model_parameters: The model parameters and their associated mapping, which describe the domain of validity and the physical meaning of the parameters.
            fallback: Optional class that can be used when the interpolant is accessed with out-of-bounds
            values. This should be a callable that takes the same arguments as `interpolate` and returns
            the interpolated values in the same order.
            **kwargs: Additional keyword arguments, for flexibility. Also passed to the fallback when it is instantiated.
        """

        self.fallback = fallback(**kwargs) if fallback is not None else None
        """The fallback function to use when the interpolant is accessed with out-of-bounds values."""

        self.model_parameters = model_parameters
        """The model parameters and their associated mapping, which describe the domain of validity and the physical meaning of the parameters."""

    @abstractmethod
    def interpolate(self, *args, **kwargs) -> tuple[Union[float, np.ndarray]]:
        """
        Method to return interpolated values for the given parameters. The specific parameters will depend on the model,
        but for the purposes of efficiency they are expected to be passed in as separate arguments rather than as a
        dictionary or other data structure.

        To implement bounds checking and fallback usage, raise
        `few.core.exceptions.InterpolantOutOfBoundsException` when the parameters lie beyond an
        outer edge (the fallback may then take over), or
        `few.core.exceptions.InterpolantOutOfBoundsNoFallbackException` when they lie beyond an
        edge no fallback may cover. A numba flux core can return a directional status code
        instead, translated into these by `_raise_for_status`.

        Ensure that the return values should be in the order expected by any dependent models.

        Subclasses must implement this method.

        Parameters:
            *args: Positional arguments for interpolation. The specific arguments and their order will depend on the model.
            **kwargs: Keyword arguments for interpolation. The specific arguments will depend on the model.

        Returns:
            tuple(float or np.ndarray): The interpolated values in the order expected by the model.
        """

    def _raise_for_status(self, status: int) -> None:
        """
        Translate a directional grid-bounds status (from a numba flux core) into the fallback
        exceptions, so the Python interpolation path and the jitted kernel share one bounds
        definition. ``BOUNDS_OK`` does nothing; ``BOUNDS_OUT_FALLBACK`` raises the recoverable
        out-of-bounds exception (the fallback may take over); ``BOUNDS_OUT_NO_FALLBACK`` raises
        the non-recoverable one.
        """
        from .kernels import BOUNDS_OUT_FALLBACK, BOUNDS_OUT_NO_FALLBACK

        if status == BOUNDS_OUT_NO_FALLBACK:
            raise InterpolantOutOfBoundsNoFallbackException(
                "Interpolation: parameters below an inner grid edge; no fallback permitted."
            )
        if status == BOUNDS_OUT_FALLBACK:
            raise InterpolantOutOfBoundsException(
                "Interpolation: parameters beyond an outer grid edge."
            )

    def from_fallback(self, *args, **kwargs) -> tuple[float, ...]:
        """
        Method to return values from a fall-back method (e.g. Post-Newtonian information) for the given parameters.
        This method is used when the parameters are out of bounds of the interpolant.
        By default, this will call the `fallback` callable provided at initialisation, but this method can be
        redefined to implement a different fall-back mechanism if desired.

        The arguments and keyword arguments for this method map from the `fallback_args` and `fallback_kwargs`
        arguments of the `__call__` method, which is required for flexibility with different models.

        If no fallback is supplied (or this method is not redefined), this method will raise a NotImplementedError.
        """
        if self.fallback is not None:
            return self.fallback(*args, **kwargs)
        else:
            raise NotImplementedError(
                "This model does not have a fall-back method for out-of-bounds parameters."
            )

    def get_kernel_data(self) -> Optional[tuple]:
        """
        Return the interpolation data required to evaluate this interpolant from JIT-compiled
        code. The result is built once on first use and cached: call
        `clear_kernel_data_cache` to release it.

        Returns:
            A tuple of packed spline data, or None if jitted evaluation is unsupported.
        """
        cache = self.__dict__.setdefault("_kernel_data_cache", {})
        if "default" not in cache:
            cache["default"] = self._build_kernel_data()
        return cache["default"]

    def _build_kernel_data(self) -> Optional[tuple]:
        """
        Build the packed spline data returned by `get_kernel_data`.

        Subclasses that support jitted evaluation should implement this method, returning the
        spline data packed with the helpers in `few.numerics.splines`. Returning None (the
        default) indicates that this interpolant can only be evaluated from Python.

        Returns:
            A tuple of packed spline data, or None if jitted evaluation is unsupported.
        """
        return None

    def clear_kernel_data_cache(self) -> None:
        """Release the packed spline data cached by `get_kernel_data`."""
        self.__dict__.pop("_kernel_data_cache", None)

    def __call__(
        self, *args, fallback_args=[], fallback_kwargs={}, **kwargs
    ) -> tuple[float, ...]:
        try:
            return self.interpolate(*args, **kwargs)
        except InterpolantOutOfBoundsException:
            try:
                return self.from_fallback(*fallback_args, **fallback_kwargs)
            except NotImplementedError:
                raise ValueError(
                    "Interpolant evaluated out of bounds with no fallback in place."
                )
        except InterpolantOutOfBoundsNoFallbackException:
            raise ValueError(
                "Interpolant evaluated out of bounds with no fallback permitted."
            )
