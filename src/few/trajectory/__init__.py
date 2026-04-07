"""
The trajectory package provides a framework for integrating the equations of motion of
compact binary systems, returning phase-space trajectories (orbital phases and orbital parameters) given
initial conditions. Additional tools are provided for geodesic-related operations, including angle conversion
routines.

"""

from .interface import EvolveTrajectory as EvolveTrajectory
