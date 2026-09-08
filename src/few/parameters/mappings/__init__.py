"""
The mappings package houses transformations between the intrinsic parameters of the orbit
to the intrinsic parameters used by different models and splines.

These mappings back the domain checking performed by
:class:`few.parameters.base.ParameterSpecification`: a model's forward map sends the
physical parameters onto interpolation coordinates confined to the unit interval, so
mapping a set of parameters and checking the result is a vectorised test of whether those
parameters lie within the model's domain.
"""
