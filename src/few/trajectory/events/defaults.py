from typing import Optional

import numpy as np

from ...numerics.tolerance import EDGE_ATOL
from ...odeint.base import EventGroupBase


class BoundaryStoppingCondition(EventGroupBase):
    """
    The default stopping condition event group, which terminates integration when the trajectory
    reaches the boundary of the model's domain of validity.

    The boundary is defined by the ODE model, which provides a distance to it for each direction
    of integration:

    - For forward integration, `distance_to_forward_boundary` is used. For inspiral models, this
      triggers by default when the separatrix, plus some buffer distance
      (the domain's `edge_buffer`), is reached.
    - For backward integration, `distance_to_backward_boundary` is used. For inspiral models, this
      triggers at the outer edge of the domain (e.g. the edge of a data grid), unless the model has
      a fallback (e.g. PN) that extends it beyond that edge, in which case no boundary is imposed.

    Both distances are expected to be positive within the domain of validity and to cross zero at
    the boundary. A model that defines neither boundary is never stopped by this condition.

    Reaching a boundary can be made an error rather than a termination, separately for each
    direction, using the arguments below.

    Args:
        error_on_forward_boundary: If ``True``, raise an error if the trajectory reaches the
            forward boundary, rather than terminating there. As this boundary marks the expected
            end of a forwards trajectory (e.g. the separatrix for inspirals), this defaults to
            ``False``.
        error_on_backward_boundary: If ``True``, raise an error if the trajectory reaches the
            backward boundary (e.g. the edge of a model's data grid), rather than terminating
            there. Defaults to ``True``.
    """

    stops_when_started_on_surface = True

    def __init__(
        self,
        error_on_forward_boundary: bool = False,
        error_on_backward_boundary: bool = True,
    ):
        self.error_on_forward_boundary = error_on_forward_boundary
        self.error_on_backward_boundary = error_on_backward_boundary

    @property
    def is_terminal(self) -> bool:
        return True

    def initial_surface_index(self) -> Optional[int]:
        # the boundary distances are positive inside the domain, so a start on the boundary
        # within tolerance, or beyond it, is on the surface
        if np.atleast_1d(self.distances_to_events)[0] <= EDGE_ATOL:
            return 0
        return None

    @property
    def is_model_boundary(self) -> bool:
        # the compiled loop skips every hook of this group on the steps it keeps, so a subclass,
        # which may change any of them, is not the model boundary
        return type(self) is BoundaryStoppingCondition

    def event_distance_functions(self, t, y, spline_info, integrator):
        # in both cases, we want the returned distance to go to zero at the boundary
        if integrator.integrate_backwards:
            dist = integrator.model.distance_to_backward_boundary(y)
            if dist < 0 and self.error_on_backward_boundary:
                raise ValueError(
                    "Trajectory reached the boundary of the model domain during backwards integration."
                )
        else:
            dist = integrator.model.distance_to_forward_boundary(y)
            if dist < 0 and self.error_on_forward_boundary:
                raise ValueError(
                    "Trajectory reached the boundary of the model domain during forwards integration."
                )
        return dist
