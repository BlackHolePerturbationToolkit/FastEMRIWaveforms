"""
The trajectory package houses modules that turn initial orbital parameters into
phase-space trajectories (orbital phases and orbital parameters). These are
determined by numerical integrators that interpolate over the relevant
quantities.

"""

from .interface import EvolveTrajectory as EvolveTrajectory
