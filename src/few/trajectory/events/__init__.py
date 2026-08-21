"""
The event module of the trajectory package provides the tools needed for users to implement custom events that can be triggered during the integration of an ODE,
by subclassing `few.trajectory.events.EventGroupBase`. A default stopping condition, which terminates integration when the trajectory reaches the boundary of the
model's domain of validity (by default, the separatrix plus buffer on forward integration for inspiral models, or the grid boundary on backward integration),
is provided in `few.trajectory.events.BoundaryStoppingCondition`, and is included by default in the inspiral trajectory class.
"""

from .defaults import (
    BoundaryStoppingCondition as BoundaryStoppingCondition,
)
