"""
The event module of the trajectory package provides the tools needed for users to implement custom events that can be triggered during the integration of an ODE,
by subclassing `few.trajectory.events.EventGroupBase`. A default stopping condition, which terminates integration at the separatrix (plus buffer) on forward integration,
or the grid boundary on backward integration, is provided in `few.trajectory.events.SeparatrixGridDefaultStoppingCondition`, and is included by default in the inspiral trajectory class.
"""

# from ...odeint.base import EventGroupBase as EventGroupBase
from .defaults import (
    SeparatrixGridDefaultStoppingCondition as SeparatrixGridDefaultStoppingCondition,
)
