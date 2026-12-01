"""
Resonances: track linear combinations of the orbital (and any additional) frequencies
during integration, and apply a jump to the orbital elements when a resonance is crossed.

To implement a resonance model, subclass :class:`ResonanceBase`, set
:attr:`ResonanceBase.jump_coordinates` to the coordinates the jumps are given in, and implement
:meth:`ResonanceBase.resonance_jump_amplitudes`, which returns the amplitude of the resonant
forcing. The base class turns these amplitudes into jumps with the standard stationary-phase
prefactor (see :class:`ResonanceCrossing`), and handles the conversion between the jump
coordinates and the coordinates the trajectory model evolves. Resonance conditions involving frequencies other than the fundamental orbital
frequencies (e.g. a tidal perturber) are supported by overriding
:attr:`ResonanceBase.num_frequencies`, :meth:`ResonanceBase.get_frequencies` and
:meth:`ResonanceBase.get_phases`; see :class:`TidalResonanceBase`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping

import numpy as np

from ...core.globals import get_logger
from ...odeint.base import EventGroupBase
from ...odeint.dopr853 import evaluate_single_dense_output_given_coefficients
from ...parameters.coordinates import PEX, StateCoordinates, get_state_coordinates

if TYPE_CHECKING:
    from few.odeint.integrate import Integrate

REARM_FACTOR = 2.0
"""Sets how far a resonance must move back into the region it came from, after being crossed,
before it is treated as never crossed again. This is measured in units of the larger of two values:
the distance to resonance just after the jump, and the frequency width of the resonance."""

FREQUENCY_DERIVATIVE_METHODS = ("finite_difference", "dense_output")
"""The methods available to compute the time derivative of the resonant frequency; see
:class:`ResonanceBase`."""

FREQUENCY_DERIVATIVE_STEP = 1e-4
"""Finite-differencing step used when computing frequency time derivatives at a
resonance, as the largest fractional change of a slowly-evolving state element (or its absolute
change, for elements smaller than one) over the step."""

TIDAL_PERTURBER_CALL_SIGNATURE = Callable[
    [np.ndarray[tuple[int], np.dtype[np.float64]], "Integrate"], float
]

TIDAL_PERTURBER_PHASE_CALL_SIGNATURE = Callable[
    [float, np.ndarray[tuple[int], np.dtype[np.float64]], "Integrate"], float
]


@dataclass(frozen=True)
class ResonanceCrossing:
    """
    A resonance at the moment it is crossed.

    Near the resonance, the resonant phase is ``chi(t) = phase + Gamma (t - t_res)^2 / 2``
    with ``Gamma = frequency_derivative``. A forcing term ``G_{s kappa} exp(i s chi)`` (of
    harmonic ``s``) in the rate of change of an orbital element then integrates, by stationary
    phase, to a jump ``G_{s kappa} * prefactor(s)`` across the resonance, as in e.g. Eq. (7) of
    Bonga, Yang & Hughes (arXiv:1905.00030).
    """

    index: int
    """The row of the resonance indices of this resonance."""

    kappa: np.ndarray
    """The resonance indices of this resonance."""

    t: float
    """The time of the resonance, in the units of the integrator."""

    phase: float
    """The resonant phase ``chi = kappa @ phases`` at the resonance, in radians."""

    frequency_derivative: float
    """``Gamma``, the time derivative of the resonant angular frequency
    ``kappa @ (2 pi f)`` at the resonance, in the units of the integrator."""

    @property
    def duration(self) -> float:
        """The characteristic duration of the resonance, ``sqrt(2 pi / |Gamma|)``."""
        return np.sqrt(2 * np.pi / abs(self.frequency_derivative))

    def prefactor(
        self, harmonics: int | np.ndarray = 1
    ) -> complex | np.ndarray[Any, np.dtype[np.complex128]]:
        """
        The stationary-phase prefactors of resonant forcing terms,

        ``sqrt(2 pi / |s Gamma|) exp(i [sgn(s Gamma) pi / 4 + s chi])``,

        for the harmonics ``s`` of this resonance (i.e. the forcing terms with indices
        ``s * kappa``).

        Arguments:
            harmonics: The (non-zero) harmonic ``s``, or an array of them.

        Returns:
            The complex prefactor, or an array of the prefactors of each harmonic.
        """
        harmonics = np.asarray(harmonics)
        if np.any(harmonics == 0):
            raise ValueError("The harmonics of a resonance must be non-zero.")
        gamma = harmonics * self.frequency_derivative
        prefactors = np.sqrt(2 * np.pi / np.abs(gamma)) * np.exp(
            1j * (np.sign(gamma) * np.pi / 4 + harmonics * self.phase)
        )
        return prefactors[()] if prefactors.ndim == 0 else prefactors


class ResonanceBase(EventGroupBase, ABC):
    """
    Baseclass for resonance event groups.

    Each resonance is described by a row of integer indices ``kappa``, and is crossed when the
    linear combination ``kappa @ f`` of the frequencies ``f`` returned by
    :meth:`get_frequencies` passes through zero. On crossing, :meth:`action` applies the jumps
    returned by :meth:`resonance_jumps` to the state vector.

    While transient self-force resonances are only encountered once, more exotic resonances
    (e.g. dynamical tidal perturber) may lead to multiple crossings per integration.
    A repeated resonance crossing is applied only if it goes the opposite way to the last crossing
    of that resonance (see :attr:`last_crossing_direction`).

    Subclasses must define :attr:`jump_coordinates` and implement
    :meth:`resonance_jump_amplitudes`. They may also override :attr:`num_frequencies`,
    :meth:`get_frequencies` and :meth:`get_phases` to include frequencies beyond the
    fundamental orbital frequencies, or :meth:`resonance_jumps` to compute the jumps in some
    other way.
    """

    num_frequencies: int = 3
    """The number of frequencies (and hence indices) specifying a resonance."""

    @property
    def harmonics(self) -> tuple[int, ...]:
        """The (positive) harmonics ``s`` of each resonance whose forcing terms contribute to the
        jumps, i.e. the terms with indices ``s * kappa``; each also stands for the conjugate term
        with indices ``-s * kappa``. :meth:`resonance_jumps` sums over these unless given others.
        By default only the leading harmonic, ``s = 1``."""
        return (1,)

    @property
    @abstractmethod
    def jump_coordinates(self) -> str | StateCoordinates:
        """The coordinate system in which the jumps are given, as a name understood by
        :func:`few.parameters.coordinates.get_state_coordinates` (e.g. ``"pex"``, ``"elq"`` or
        ``"pey"``) or a :class:`~few.parameters.coordinates.StateCoordinates` instance. The jumps
        are converted to the coordinates of the trajectory model as needed."""
        raise NotImplementedError

    def __init__(
        self,
        /,
        resonance_indices: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        frequency_derivative_method: str = "finite_difference",
        **kwargs,
    ):
        """
        Initialise the resonance handler with a set of resonance indices to track.

        Arguments:
            resonance_indices: A 2D array of shape `(num_resonances, num_frequencies)` containing
                the integer resonance indices to track. The columns are ordered as the
                frequencies returned by :meth:`get_frequencies`; by default these are
                `(kappa_m, kappa_k, kappa_n)`, multiplying the azimuthal, polar and radial
                frequencies respectively.
            frequency_derivative_method: How the time derivative of the resonant frequency is
                computed at a resonance; one of :data:`FREQUENCY_DERIVATIVE_METHODS`.
                ``"finite_difference"`` (the default) differences :meth:`get_frequencies`,
                evaluated from the model alone, along the flow of the ODE.
                ``"dense_output"`` differentiates the integrator's dense output twice (see
                :meth:`get_frequency_derivatives`), and so follows the trajectory actually
                integrated, to a precision set by the integrator tolerance and step size. As
                no dense output is available with fixed stepping, finite differences are used
                there regardless.
        """
        if frequency_derivative_method not in FREQUENCY_DERIVATIVE_METHODS:
            raise ValueError(
                f"Unknown frequency_derivative_method {frequency_derivative_method!r}; expected "
                f"one of {FREQUENCY_DERIVATIVE_METHODS}."
            )
        self.frequency_derivative_method = frequency_derivative_method
        resonance_indices = np.atleast_2d(np.asarray(resonance_indices))
        if not np.issubdtype(resonance_indices.dtype, np.integer):
            raise TypeError("resonance_indices must be an array of integers.")
        if (
            resonance_indices.ndim != 2
            or resonance_indices.shape[1] != self.num_frequencies
        ):
            raise ValueError(
                f"resonance_indices should have shape (num_resonances, {self.num_frequencies}), "
                f"with one column per frequency returned by {type(self).__name__}.get_frequencies; "
                f"got shape {resonance_indices.shape}."
            )

        self.resonance_indices = resonance_indices
        self.last_crossing_direction = np.zeros(self.num_resonances, dtype=int)
        """For each resonance, the sign of ``kappa @ f`` just after its last crossing: +1 if it
        was crossed from below, -1 if from above. 0 means it has not been crossed, or has been
        reset (see :meth:`get_distances_to_events`). A crossing in the same direction as the
        last one is ignored. Reset at the start of each integration."""

        self.rearm_distance = np.zeros(self.num_resonances)
        """For each crossed resonance, how far ``kappa @ f`` must move back past zero
        before :attr:`last_crossing_direction` is reset."""

        self.crossings: list[ResonanceCrossing] = []
        """The resonances crossed during the last integration, in the order they were crossed."""

        super().__init__()

    @property
    def num_events(self) -> int:
        return self.num_resonances

    @property
    def num_resonances(self) -> int:
        return self.resonance_indices.shape[0]

    @property
    def kappa_m(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 0]

    @property
    def kappa_k(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 1]

    @property
    def kappa_n(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 2]

    def initialise(self, t0, y0, spline_info, integrator):
        # The jumps are triggered where the incoming trajectory reaches resonance, which does
        # not invert under time reversal: the outgoing trajectory reaches resonance elsewhere,
        # at a different resonant phase, so subtracting the jump there does not exactly undo
        # it. The mismatch enters at higher order in the mass ratio than the jump itself.
        if integrator.integrate_backwards:
            get_logger().warning(
                "Resonance events (%s) are applied during backwards integration by subtracting "
                "the jump evaluated at the resonance reached by the backwards trajectory. This "
                "does not exactly invert the forwards evolution: forwards-backwards symmetry is "
                "broken to the same order in the mass ratio (albeit with a suppressed coefficient). "
                "This is currently supported to allow for this to be investigated further.",
                self.name,
            )
        # every resonance can be triggered again in a new integration
        self.last_crossing_direction = np.zeros(self.num_resonances, dtype=int)
        self.rearm_distance = np.zeros(self.num_resonances)
        self.crossings = []
        super().initialise(t0, y0, spline_info, integrator)

    def state_derivative(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
    ) -> np.ndarray:
        """
        The time derivative of the state vector, taken from the dense output where it is
        available and from the ODE model otherwise.

        Arguments:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation, or None.
            integrator: The integrator object.

        Returns:
            The derivative of the state vector, ordered as the model's state vector labels.
        """
        if spline_info is None or spline_info[3] is None:
            return integrator.model(y)

        (s, dT, y_prev, coeffs) = spline_info
        return evaluate_single_dense_output_given_coefficients(
            s, y_prev, coeffs, order=1, dt=dT
        )

    def get_frequencies(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
    ) -> np.ndarray:
        """
        The frequencies entering the resonance conditions, ordered as the columns of the
        resonance indices. Override this (along with :attr:`num_frequencies` and
        :meth:`get_phases`) to include additional frequencies. Must support `spline_info=None`,
        in which case the frequencies are evaluated from the state `y` alone.

        By default, these are the fundamental orbital frequencies
        `(f_phi, f_theta, f_r)`, obtained from the time derivatives of the orbital phases. A
        phase that the model does not evolve (e.g. `Phi_theta` for equatorial models) is
        assigned a frequency of zero.

        Arguments:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation, or None.
            integrator: The integrator object.

        Returns:
            Array of shape `(num_frequencies,)`, in cycles per unit integrator time.
        """
        derivative = self.state_derivative(t, y, spline_info, integrator)
        labels = integrator.model.state_vector_labels
        return np.array(
            [
                derivative[labels.index(phase)] / (2 * np.pi)
                if phase in labels
                else 0.0
                for phase in ("Phi_phi", "Phi_theta", "Phi_r")
            ]
        )

    def get_frequency_derivatives(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple,
        integrator: "Integrate",
    ) -> np.ndarray:
        """
        The time derivatives of the frequencies of :meth:`get_frequencies`, from the dense
        output, in the same order. Used when `frequency_derivative_method` is
        ``"dense_output"``; override this alongside :meth:`get_frequencies`.

        By default, these are the second time derivatives of the orbital phases divided by
        `2 pi`; a phase that the model does not evolve is assigned a derivative of zero.

        Arguments:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object.

        Returns:
            Array of shape `(num_frequencies,)`, in cycles per unit integrator time squared.
        """
        (s, dT, y_prev, coeffs) = spline_info
        second_derivative = evaluate_single_dense_output_given_coefficients(
            s, y_prev, coeffs, order=2, dt=dT
        )
        labels = integrator.model.state_vector_labels
        return np.array(
            [
                second_derivative[labels.index(phase)] / (2 * np.pi)
                if phase in labels
                else 0.0
                for phase in ("Phi_phi", "Phi_theta", "Phi_r")
            ]
        )

    def get_phases(
        self, t: float, y: np.ndarray, integrator: "Integrate"
    ) -> np.ndarray:
        """
        The phases (in radians) whose time derivatives are `2 pi` times the frequencies of
        :meth:`get_frequencies`, in the same order. Override this alongside
        :meth:`get_frequencies`.

        By default, these are the orbital phases `(Phi_phi, Phi_theta, Phi_r)`; a phase that
        the model does not evolve is taken to be zero.

        Arguments:
            t: Current time of integrator.
            y: Current position of integrator.
            integrator: The integrator object.

        Returns:
            Array of shape `(num_frequencies,)`.
        """
        labels = integrator.model.state_vector_labels
        return np.array(
            [
                y[labels.index(phase)] if phase in labels else 0.0
                for phase in ("Phi_phi", "Phi_theta", "Phi_r")
            ]
        )

    def event_distance_functions(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
    ) -> np.ndarray:
        frequencies = self.get_frequencies(t, y, spline_info, integrator)
        return self.resonance_indices @ frequencies

    def get_sign_changes(self) -> np.ndarray:
        """
        The resonances crossed in the last step, leaving out repeat crossings: those in the
        same direction as the previous crossing of the same resonance. A repeat crossing can
        happen only because the jump moved the state back across the resonance (see
        :class:`ResonanceBase`).
        """
        changed = super().get_sign_changes()
        direction = np.sign(self.distances_to_events[changed])
        return changed[direction != self.last_crossing_direction[changed]]

    def get_distances_to_events(
        self,
        t,
        y,
        spline_info,
        integrator,
        update_previous=True,
        indices=None,
    ):
        """
        As :meth:`EventGroupBase.get_distances_to_events`. In addition, at the end of each step
        it resets the record of the last crossing for any resonance whose ``kappa @ f`` has
        moved well back into the region it was crossed from without crossing again. Here "well
        back" means beyond :attr:`rearm_distance`. This covers the case where, after the jump,
        the trajectory moves away from the resonance instead of crossing it again. A later
        crossing in the original direction is then real, and is applied.
        """
        distances = super().get_distances_to_events(
            t, y, spline_info, integrator, update_previous, indices
        )
        if update_previous and indices is None:
            reset = (self.last_crossing_direction != 0) & (
                self.last_crossing_direction * distances < -self.rearm_distance
            )
            self.last_crossing_direction[reset] = 0
        return distances

    def resonant_frequency_derivative(
        self,
        kappa: np.ndarray,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
    ) -> float:
        """
        The time derivative of the resonant angular frequency `kappa @ (2 pi f)` at `(t, y)`,
        computed according to `frequency_derivative_method`.

        With ``"dense_output"``, this is taken from :meth:`get_frequency_derivatives`, unless
        no dense output is available (fixed stepping). Otherwise, it is evaluated by
        fourth-order central differences of :meth:`get_frequencies`.

        Arguments:
            kappa: The resonance indices.
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation, or None.
            integrator: The integrator object.

        Returns:
            The derivative, in the units of the integrator.
        """
        if (
            self.frequency_derivative_method == "dense_output"
            and spline_info is not None
            and spline_info[3] is not None
        ):
            derivatives = self.get_frequency_derivatives(t, y, spline_info, integrator)
            return float(2 * np.pi * kappa @ derivatives)

        y = np.asarray(y, dtype=float)
        ydot = integrator.model(y)

        # step so that the slowly-evolving elements (i.e. not the phases) change by a small
        # fraction; the phases advance on the orbital timescale and do not set the step
        phase_labels = set(getattr(integrator.model, "phase_labels", ()))
        slow = [
            i
            for i, label in enumerate(integrator.model.state_vector_labels)
            if label not in phase_labels
        ]
        rate = np.max(
            np.abs(ydot[slow]) / np.maximum(np.abs(y[slow]), 1.0), initial=0.0
        )
        if rate == 0.0:
            raise ValueError(
                "Cannot compute the frequency derivative at a resonance of a state that does "
                "not evolve."
            )
        h = FREQUENCY_DERIVATIVE_STEP / rate

        def resonant_frequency(k):
            return kappa @ self.get_frequencies(
                t + k * h, y + k * h * ydot, None, integrator
            )

        derivative = (
            8 * (resonant_frequency(1) - resonant_frequency(-1))
            - (resonant_frequency(2) - resonant_frequency(-2))
        ) / (12 * h)
        return float(2 * np.pi * derivative)

    @abstractmethod
    def resonance_jump_amplitudes(
        self,
        crossing: ResonanceCrossing,
        values: Mapping[str, float],
        integrator: "Integrate",
        harmonics: np.ndarray[tuple[int], np.dtype[np.int64]],
    ) -> Mapping[str, np.ndarray[tuple[int], np.dtype[np.complex128]]]:
        """
        The amplitudes of the resonant forcing, from which :meth:`resonance_jumps` computes the
        jumps. Subclasses must implement this method.

        The rate of change of each orbital element `J` in :attr:`jump_coordinates` contains
        resonant terms `G_{s kappa} exp(i s chi) + G_{-s kappa} exp(-i s chi)` for each harmonic
        `s > 0`, with `G_{-s kappa} = conj(G_{s kappa})` as the rate is real. `G_{s kappa}` is
        the amplitude returned here, in units of `J` per unit integrator time (so including any
        mass-ratio scaling of the forcing). The jump across the resonance is then
        `2 Re[sum_s G_{s kappa} * crossing.prefactor(s)]`.

        Arguments:
            crossing: The resonance being crossed.
            values: The state at the resonance, mapping names to values. Contains the model's
                state vector (including the phases) and static parameters, the canonical
                coordinates `(chi1, p, e, x)`, and the orbital elements in
                :attr:`jump_coordinates`.
            integrator: The integrator object.
            harmonics: The (positive) harmonics `s` to return the amplitudes of.

        Returns:
            A mapping from the names of orbital elements in :attr:`jump_coordinates` to their
            (complex) amplitudes, as arrays with one entry per harmonic in `harmonics`. Elements
            that are omitted do not jump.
        """
        raise NotImplementedError

    def resonance_jumps(
        self,
        crossing: ResonanceCrossing,
        values: Mapping[str, float],
        integrator: "Integrate",
        harmonics: np.ndarray | None = None,
    ) -> Mapping[str, float]:
        """
        The jumps in the orbital elements across the resonance, forwards in time, summed over
        the contributions of each harmonic from :meth:`resonance_jump_amplitudes`. Override this
        to compute the jumps in some other way.

        Arguments:
            crossing: The resonance being crossed.
            values: The state at the resonance, as for :meth:`resonance_jump_amplitudes`.
            integrator: The integrator object.
            harmonics: The (positive) harmonics `s` to sum over. Defaults to :attr:`harmonics`.

        Returns:
            A mapping from the names of orbital elements in :attr:`jump_coordinates` to their
            jumps. Elements that are omitted do not jump.
        """
        s_values = np.atleast_1d(self.harmonics if harmonics is None else harmonics)
        if (
            s_values.ndim != 1
            or not np.issubdtype(s_values.dtype, np.integer)
            or np.any(s_values <= 0)
        ):
            raise ValueError(
                f"The harmonics of a resonance must be positive integers, got {s_values}."
            )

        prefactors = crossing.prefactor(s_values)
        amplitudes = self.resonance_jump_amplitudes(
            crossing, values, integrator, s_values
        )

        jumps = {}
        for name, amplitude in amplitudes.items():
            amplitude = np.asarray(amplitude)
            if amplitude.shape != s_values.shape:
                raise ValueError(
                    f"The resonance jump amplitudes of {self.name} for {name} have shape "
                    f"{amplitude.shape}, but there are {len(s_values)} harmonics {s_values}."
                )
            jumps[name] = 2 * np.real(np.sum(amplitude * prefactors))
        return jumps

    def model_coordinates(self, integrator: "Integrate") -> StateCoordinates:
        """The coordinate system of the trajectory model's orbital elements."""
        state = getattr(integrator.model.model_parameters, "state", None)
        # no adapter means the declared names are already canonical
        return PEX if state is None else state

    def apply_jumps(
        self,
        y: np.ndarray,
        jumps: Mapping[str, float],
        values: Mapping[str, float],
        integrator: "Integrate",
    ) -> np.ndarray:
        """
        Apply jumps given in :attr:`jump_coordinates` to the state vector `y`, converting them
        to the coordinates of the trajectory model.

        Arguments:
            y: The state vector at the resonance.
            jumps: The jumps to add, keyed by orbital element names in :attr:`jump_coordinates`.
            values: The state at the resonance, as passed to :meth:`resonance_jumps`.
            integrator: The integrator object.

        Returns:
            The state vector after the jumps.

        Raises:
            ValueError: If a jump is given for an element not in :attr:`jump_coordinates`, or
                if the jumps change an orbital element the model does not evolve (e.g. `Q` for
                an equatorial model, or `x` where it is a static parameter).
        """
        jump_coordinates = get_state_coordinates(self.jump_coordinates)
        model_coordinates = self.model_coordinates(integrator)

        unknown = set(jumps) - set(jump_coordinates.orbital_names)
        if unknown:
            raise ValueError(
                f"The resonance jumps of {self.name} are given for {sorted(unknown)}, which are "
                f"not orbital elements of the jump coordinates {jump_coordinates.orbital_names}."
            )

        jumped = {
            name: values[name] + jumps.get(name, 0.0)
            for name in jump_coordinates.orbital_names
        }
        new_elements = jump_coordinates.convert_to(
            model_coordinates, {**values, **jumped}
        )

        y_new = y.copy()
        labels = integrator.model.state_vector_labels
        for name, value in new_elements.items():
            if name in labels:
                y_new[labels.index(name)] = value
                continue
            # not evolved by the model: fine only if the jump leaves it unchanged
            previous = values.get(name, model_coordinates.implicit_values.get(name))
            if previous is None or not np.isclose(
                value, previous, rtol=1e-10, atol=1e-12
            ):
                kind = (
                    "a static parameter of"
                    if name in integrator.model.static_parameter_labels
                    else "not evolved by"
                )
                raise ValueError(
                    f"The jumps of resonance event {self.name} change {name} "
                    f"(from {previous} to {value}), which is {kind} the trajectory model "
                    f"{type(integrator.model).__name__}."
                )
        return y_new

    def action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: "Integrate",
        idx: int = 0,
    ) -> np.ndarray:
        """
        Apply the jumps of resonance `idx` to the state vector (subtracting them when integrating
        backwards), and record the direction of the crossing, so that a repeat crossing caused
        by the jump is ignored.
        """
        kappa = self.resonance_indices[idx]
        crossing = ResonanceCrossing(
            index=idx,
            kappa=kappa,
            t=float(t),
            phase=float(kappa @ self.get_phases(t, y, integrator)),
            frequency_derivative=self.resonant_frequency_derivative(
                kappa, t, y, spline_info, integrator
            ),
        )

        jump_coordinates = get_state_coordinates(self.jump_coordinates)
        model_coordinates = self.model_coordinates(integrator)

        # include the elements the model need not carry (e.g. Q = 0 when equatorial)
        context = {
            **model_coordinates.implicit_values,
            **integrator.model.bounds_context(y),
        }
        values = {
            **context,
            **model_coordinates.to_canonical(context),
            **model_coordinates.convert_to(jump_coordinates, context),
        }

        jumps = self.resonance_jumps(crossing, values, integrator)
        if integrator.integrate_backwards:
            # crossing the resonance in reverse: the state before the resonance is the state
            # after it, less the jump (to leading order in the mass ratio; see initialise)
            jumps = {name: -jump for name, jump in jumps.items()}
        y_new = self.apply_jumps(y, jumps, values, integrator)

        # the side of the resonance the trajectory is on after the crossing: the distance at the
        # end of the step in which it was found (fixed by the sign change)
        direction = int(np.sign(self.distances_to_events[idx]))
        if direction == 0:
            direction = int(
                np.sign(integrator.direction * crossing.frequency_derivative)
            )
        distance_after_jump = kappa @ self.get_frequencies(t, y_new, None, integrator)
        width = np.sqrt(abs(crossing.frequency_derivative) / (2 * np.pi))
        self.last_crossing_direction[idx] = direction
        self.rearm_distance[idx] = REARM_FACTOR * max(abs(distance_after_jump), width)

        self.crossings.append(crossing)
        return y_new


class TidalResonanceBase(ResonanceBase):
    """
    Baseclass for resonances that also involve the frequency of a tidal perturber, with
    resonance indices `(kappa_m, kappa_k, kappa_n, kappa_tidal)`.
    """

    num_frequencies = 4

    def __init__(
        self,
        /,
        resonance_indices: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        tidal_perturber_frequency: int | float | TIDAL_PERTURBER_CALL_SIGNATURE,
        tidal_perturber_phase: int | float | TIDAL_PERTURBER_PHASE_CALL_SIGNATURE = 0.0,
        tidal_perturber_frequency_derivative: TIDAL_PERTURBER_CALL_SIGNATURE
        | None = None,
        **kwargs,
    ):
        """
        Arguments:
            resonance_indices: A 2D array of shape `(num_resonances, 4)` with columns
                `(kappa_m, kappa_k, kappa_n, kappa_tidal)`.
            tidal_perturber_frequency: The tidal perturber frequency, in cycles per unit
                integrator time (as for the orbital frequencies). Either a constant, or a
                callable taking the current system state and integrator and returning the
                frequency.
            tidal_perturber_phase: The tidal perturber phase in radians, which enters the
                prefactor of the resonance jumps. For a constant frequency this may be given
                as the (constant) phase at zero time; otherwise it must be a callable taking the
                time, system state and integrator and returning the phase.
            tidal_perturber_frequency_derivative: The time derivative of the tidal perturber
                frequency, as a callable taking the current system state and integrator. Only
                used, and then required for a non-constant frequency, when
                `frequency_derivative_method` is ``"dense_output"``; for a constant frequency it
                is zero.
            **kwargs: Passed to :class:`ResonanceBase`, e.g. `frequency_derivative_method`.
        """
        if isinstance(tidal_perturber_frequency, (int, float)):
            constant_frequency = float(tidal_perturber_frequency)

            def constant_frequency_func(y, integrator):
                return constant_frequency

            tidal_perturber_frequency = constant_frequency_func

            if isinstance(tidal_perturber_phase, (int, float)):
                initial_phase = float(tidal_perturber_phase)

                def linear_phase_func(t, y, integrator):
                    return initial_phase + 2 * np.pi * constant_frequency * t

                tidal_perturber_phase = linear_phase_func

            if tidal_perturber_frequency_derivative is None:

                def zero_derivative_func(y, integrator):
                    return 0.0

                tidal_perturber_frequency_derivative = zero_derivative_func

        if not callable(tidal_perturber_phase):
            raise TypeError(
                "If the tidal perturber frequency is not constant, its phase must be given as a "
                "callable."
            )

        self.tidal_perturber_frequency = tidal_perturber_frequency
        self.tidal_perturber_phase = tidal_perturber_phase
        self.tidal_perturber_frequency_derivative = tidal_perturber_frequency_derivative
        super().__init__(resonance_indices, **kwargs)

        if (
            self.frequency_derivative_method == "dense_output"
            and self.tidal_perturber_frequency_derivative is None
        ):
            raise TypeError(
                "With frequency_derivative_method='dense_output', the derivative of a "
                "non-constant tidal perturber frequency must be given as a callable."
            )

    @property
    def kappa_tidal(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.resonance_indices[:, 3]

    def get_frequencies(self, t, y, spline_info, integrator) -> np.ndarray:
        orbital = super().get_frequencies(t, y, spline_info, integrator)
        return np.append(orbital, self.tidal_perturber_frequency(y, integrator))

    def get_phases(self, t, y, integrator) -> np.ndarray:
        orbital = super().get_phases(t, y, integrator)
        return np.append(orbital, self.tidal_perturber_phase(t, y, integrator))

    def get_frequency_derivatives(self, t, y, spline_info, integrator) -> np.ndarray:
        orbital = super().get_frequency_derivatives(t, y, spline_info, integrator)
        return np.append(
            orbital, self.tidal_perturber_frequency_derivative(y, integrator)
        )
