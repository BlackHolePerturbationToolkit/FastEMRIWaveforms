import numpy as np


def to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)
