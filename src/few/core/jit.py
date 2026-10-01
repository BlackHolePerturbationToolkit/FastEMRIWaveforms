"""Numba JIT decorators with configuration support."""

from functools import partial

from numba import jit as numba_jit
from numba.cuda import jit as numba_cuda_jit

from .globals import Globals, get_config

cfg = get_config()

jit_no_cache = partial(numba_jit, cache=False, nopython=True)

jit = partial(numba_jit, cache=cfg.numba_jit_cache, nopython=True)

cuda_jit_no_cache = partial(numba_cuda_jit, cache=False, nopython=True)

cuda_jit = partial(numba_cuda_jit, cache=cfg.numba_jit_cache, nopython=True)

Globals().reset()
