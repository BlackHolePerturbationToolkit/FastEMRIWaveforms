from ..geodesic import get_separatrix
from ...odeint.base import EventGroupBase

class SeparatrixGridDefaultStoppingCondition(EventGroupBase):
    """
    The default stopping condition event group that stops integration when triggered.
    For forward integration, this occurs when the separatrix, plus some buffer distance, is reached.
    For backward integration, this occurs when the grid boundary is reached, unless this is
    explicitly disabled by passing `error_on_grid_boundary=True` to this function (via integrator kwarg).
    """

    def __init__(self, error_on_grid_boundary: bool = False):
        self.error_on_grid_boundary = error_on_grid_boundary

    @property
    def is_terminal(self) -> bool:
        return True

    def event_distance_functions(self, t, y, spline_info, integrator):
        if integrator.integrate_backwards:
            dist = integrator.model.distance_to_outer_grid_boundary(y)
            if dist < 0 and self.error_on_grid_boundary:
                raise ValueError(
                    "Trajectory reached the grid boundary during backwards integration."
                )
            return dist
        else:
            p, e, xI = integrator.model.get_pex(y)

            # get the separatrix value at this new step
            if not integrator.model.enforce_schwarz_sep:
                p_sep = get_separatrix(integrator.model.parameters.get("a", 0.0), e, xI)
            else:
                p_sep = 6 + 2 * e

            return p - (
                p_sep + integrator.model.separatrix_buffer_dist
            )  # we want this to go to zero
