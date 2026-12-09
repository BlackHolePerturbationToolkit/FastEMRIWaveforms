"""
Parameter-space symmetries of a model family.

A grid often covers only a reduced region of physical parameter space, the rest being recovered
by a symmetry of the physics. A :class:`ParameterSymmetry` owns both halves of that statement:

- :meth:`~ParameterSymmetry.reduce` maps a physical point onto the equivalent point the grid
  covers, returning the sign ``s`` (``+1`` or ``-1`` per point) recording whether it was flipped;
- :meth:`~ParameterSymmetry.restore` maps a quantity evaluated at the reduced point back to the
  physical point, as ``s**k * value`` where ``k`` is the quantity's parity under the symmetry.

Parities are a property of the quantity under the symmetry, not of any model: every Kerr
equatorial model shares the same table. A domain uses only :meth:`~ParameterSymmetry.reduce`
(whether a point is inside is invariant under the symmetry); evaluators that return physical
quantities additionally :meth:`~ParameterSymmetry.restore` them.
"""

import numpy as np


class ParameterSymmetry:
    """The trivial symmetry: every point is already covered, and every quantity is unchanged."""

    odd: frozenset = frozenset()
    """Quantities which change sign under the symmetry."""

    even: frozenset = None
    """Quantities which are unchanged under the symmetry. ``None`` means every quantity not in
    :attr:`odd` (only safe for the trivial symmetry)."""

    def apply(self, chi1, p, e, x, s):
        """Act on the point ``(chi1, p, e, x)`` with the symmetry element ``s``: ``-1`` flips,
        ``+1`` is the identity (elementwise for arrays)."""
        return chi1, p, e, x

    def reduce(self, chi1, p, e, x, xp=np):
        """Map the physical point ``(chi1, p, e, x)`` onto the point the grid covers.

        Returns:
            ``(chi1, p, e, x, s)``: the reduced point, and the sign ``s`` of the flip applied.
        """
        return chi1, p, e, x, 1.0

    def parity(self, name: str) -> int:
        """``1`` if ``name`` changes sign under the symmetry, ``0`` if it is unchanged."""
        if name in self.odd:
            return 1
        if self.even is None or name in self.even:
            return 0
        raise KeyError(
            f"The parity of '{name}' under {type(self).__name__} is not declared."
        )

    def restore(self, name: str, value, s):
        """Map ``value`` of quantity ``name``, evaluated at the reduced point, back to the
        physical point."""
        return value * s if self.parity(name) else value


class RetrogradeSpinFlip(ParameterSymmetry):
    """Equatorial Kerr: the retrograde orbit (``x = -1``) about a black hole of spin ``a`` is the
    prograde orbit (``x = +1``) about spin ``-a``, traversed in the opposite azimuthal sense.

    So ``(chi1, x) -> (chi1 * s, |x|)`` with ``s = sign(x)``, and quantities odd under
    reflection of the azimuthal direction pick up ``s``, e.g.
    ``Ldot(a, p, e, x) = s * Ldot(s * a, p, e, |x|)``.
    """

    odd = frozenset({"x", "xdot", "L", "Ldot", "Omega_phi", "Phi_phi"})
    even = frozenset(
        {
            "p",
            "pdot",
            "e",
            "edot",
            "E",
            "Edot",
            "Q",
            "Qdot",
            "Omega_r",
            "Omega_theta",
            "Phi_r",
            "Phi_theta",
        }
    )

    def apply(self, chi1, p, e, x, s):
        return chi1 * s, p, e, x * s

    def reduce(self, chi1, p, e, x, xp=np):
        # the representative with x > 0; scalars stay plain floats, as the scalar edge
        # functions take a non-array path
        s = (-1.0 if x < 0 else 1.0) if np.ndim(x) == 0 else xp.where(x < 0, -1.0, 1.0)
        return (*self.apply(chi1, p, e, x, s), s)
