import multiprocessing as mp

import numpy as np


def to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


def in_spawned_process(function, *args):
    """Call a module-level function in a newly spawned process and return its result."""
    with mp.get_context("spawn").Pool(1) as pool:
        return pool.apply(function, args)
