"""
Sharing the large, read-only data of waveform models (e.g. amplitude interpolation coefficients)
between model instances, host threads and processes, so that it is held only once per device.

Two mechanisms are provided:

* A process-wide cache of built modules (:func:`get_shared_module`). Waveform models fetch their
  amplitude generator from it, so every model in a process built with the same amplitude model,
  options, backend and GPU uses the same amplitude generator and its data. This is what lets
  several host threads generate waveforms on one GPU without duplicating the data. 
  The cache holds weak references: the data is freed once no model uses it any more.

* :func:`export_model` / :func:`import_model`, which hand a model to other processes (e.g.
  ``multiprocessing`` workers) without copying its large GPU arrays. The exporting process keeps
  the data; importing processes map the same device memory through CUDA IPC, so they neither read
  the data files nor allocate the arrays again.
"""

from __future__ import annotations

import copyreg
import ctypes
import io
import os
import pickle
import sys
import threading
import weakref
from typing import Any, Callable, Hashable, Optional

from ..cutils import Backend
from .globals import get_backend, get_first_backend
from .modules import PicklesByReconstruction

_SHARED_KEY_ATTR = "_few_shared_module_key"


# ---------------------------------------------------------------------------------------------
# Process-wide cache
# ---------------------------------------------------------------------------------------------


class _SharedModuleCache:
    """Thread-safe map from a key to a built module, holding only weak references.

    Each key is built at most once at a time: a thread asking for a key that another thread is
    building waits for that build instead of starting its own.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._modules: "weakref.WeakValueDictionary[Hashable, Any]" = weakref.WeakValueDictionary()
        self._build_locks: dict[Hashable, threading.Lock] = {}

    def get_or_build(self, key: Hashable, build: Callable[[], Any]) -> Any:
        with self._lock:
            module = self._modules.get(key)
            if module is not None:
                return module
            build_lock = self._build_locks.setdefault(key, threading.Lock())
        try:
            with build_lock:
                with self._lock:
                    module = self._modules.get(key)
                if module is None:
                    module = build()
                    setattr(module, _SHARED_KEY_ATTR, key)
                    with self._lock:
                        self._modules[key] = module
                return module
        finally:
            with self._lock:
                if self._build_locks.get(key) is build_lock:
                    del self._build_locks[key]

    def register(self, key: Hashable, module: Any) -> None:
        """Enter an existing module under `key`, unless a live module is already there."""
        with self._lock:
            if self._modules.get(key) is None:
                self._modules[key] = module

    def clear(self) -> None:
        with self._lock:
            self._modules.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._modules)


_cache = _SharedModuleCache()


def _freeze(value: Any) -> Hashable:
    """A hashable, picklable form of a constructor argument; raises TypeError if there is none."""
    if isinstance(value, dict):
        return ("__dict__", tuple(sorted((k, _freeze(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze(v) for v in value))
    if isinstance(value, Backend):
        return value.name
    hash(value)
    return value


def _device_id(backend) -> Optional[str]:
    """PCI bus id of the current GPU (stable across processes, unlike the device index), or None
    on the CPU backend."""
    if not backend.uses_gpu:
        return None
    return backend.xp.cuda.Device().pci_bus_id


def shared_module_key(cls: type, kwargs: Optional[dict] = None) -> Optional[Hashable]:
    """The cache key of module class `cls` built with keyword arguments `kwargs`.

    It combines the class, the arguments, the backend the module would resolve to and, on a GPU
    backend, the current device. Returns None if an argument cannot be used in a key (e.g. an
    array), in which case the module is not cached.
    """
    kwargs = dict(kwargs or {})
    force_backend = kwargs.get("force_backend")
    if force_backend is not None:
        backend = get_backend(force_backend.name if isinstance(force_backend, Backend) else force_backend)
    else:
        backend = get_first_backend(cls.supported_backends())
    kwargs["force_backend"] = backend.name
    try:
        frozen = _freeze(kwargs)
    except TypeError:
        return None
    return (cls, frozen, _device_id(backend))


def get_shared_module(cls: type, kwargs: Optional[dict] = None) -> Any:
    """Return the module of class `cls` built with `kwargs` in this process, building it if no
    live one exists. The module is shared, so it must not be modified by its users.

    Modules whose arguments cannot be used in a key (see :func:`shared_module_key`) are built
    afresh on every call.
    """
    kwargs = dict(kwargs or {})
    key = shared_module_key(cls, kwargs)
    if key is None:
        return cls(**kwargs)
    return _cache.get_or_build(key, lambda: cls(**kwargs))


def clear_shared_module_cache() -> None:
    """Forget every cached module. Modules still used by models stay alive (and shared between
    those models), but later models build new ones."""
    _cache.clear()


def num_shared_modules() -> int:
    """Number of live modules in this process's cache."""
    return len(_cache)


# ---------------------------------------------------------------------------------------------
# Export / import between processes with CUDA IPC
# ---------------------------------------------------------------------------------------------

_libcuda = None
_opened_lock = threading.Lock()
_opened: dict[bytes, Any] = {}  # IPC handle -> mapped memory, per importing process


def _allocation_range(ptr: int) -> tuple[int, int]:
    """(base, size) of the cudaMalloc allocation containing device pointer `ptr`.

    CUDA IPC exports whole allocations, while an array from CuPy's memory pool may sit anywhere in
    one, so the array is exported as its allocation plus an offset. CuPy does not wrap
    cuMemGetAddressRange, so the driver is called directly. Needs a current context on this thread.
    """
    global _libcuda
    if _libcuda is None:
        _libcuda = ctypes.CDLL("libcuda.so.1")
        _libcuda.cuMemGetAddressRange_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64,
        ]
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    status = _libcuda.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ptr)
    if status != 0:
        raise RuntimeError(f"cuMemGetAddressRange failed with CUDA driver error {status}")
    return base.value, size.value


def _open_ipc_array(handle, alloc_size, offset, shape, strides, dtype, device_id, owner_pid):
    """Unpickle an exported array as a view of the exporting process's device memory."""
    import cupy as cp

    if owner_pid == os.getpid():
        raise ValueError(
            "import_model() must be called in another process than export_model(): within one "
            "process, models already share their data through the module cache."
        )
    if cp.cuda.Device().pci_bus_id != device_id:
        visible = [cp.cuda.Device(i).pci_bus_id for i in range(cp.cuda.runtime.getDeviceCount())]
        hint = (
            f"select device {visible.index(device_id)} with cupy.cuda.Device({visible.index(device_id)}).use() "
            if device_id in visible
            else "that device is not visible in this process (check CUDA_VISIBLE_DEVICES) "
        )
        raise RuntimeError(
            f"The model was exported from the GPU at PCI bus id {device_id}, but the current "
            f"device is {cp.cuda.Device().pci_bus_id}: {hint}before importing it."
        )
    with _opened_lock:
        mem = _opened.get(handle)
        if mem is None:
            ptr = cp.cuda.runtime.ipcOpenMemHandle(handle)
            mem = _opened[handle] = cp.cuda.UnownedMemory(ptr, alloc_size, owner=None)
    return cp.ndarray(shape, dtype, cp.cuda.MemoryPointer(mem, offset), strides=strides)


def _set_state(obj, state):
    """State setter for modules pickled by state: avoids looking up ``__setstate__`` on the
    half-built object, and enters shared modules into the importing process's cache."""
    obj.__dict__.update(state)
    key = state.get(_SHARED_KEY_ATTR)
    if key is not None:
        _cache.register(key, obj)


_PACKAGE = __name__.partition(".")[0]


def _is_ours(cls: type) -> bool:
    return any(c.__module__.partition(".")[0] == _PACKAGE for c in cls.__mro__)


def _large_array_holders(root: Any, min_bytes: int) -> set[int]:
    """ids of the objects from which a CuPy array of at least `min_bytes` can be reached.
    """
    import cupy as cp

    found: dict[int, bool] = {}

    def visit(obj) -> bool:
        key = id(obj)
        if key in found:
            return found[key]
        found[key] = False  # also breaks cycles
        cls = type(obj)  # not isinstance(), which even a dead weak proxy answers with an error
        if issubclass(cls, cp.ndarray):
            holds = obj.nbytes >= min_bytes
        elif issubclass(cls, dict):
            holds = any([visit(v) for v in obj.values()])
        elif issubclass(cls, (list, tuple, set, frozenset)):
            holds = any([visit(v) for v in obj])
        elif _is_ours(cls):
            # read the instance dict directly, not through the class's own attribute lookup
            try:
                attrs = object.__getattribute__(obj, "__dict__")
            except AttributeError:
                attrs = None
            holds = isinstance(attrs, dict) and any([visit(v) for v in attrs.values()])
        else:
            holds = False
        found[key] = holds
        return holds

    visit(root)
    return {key for key, holds in found.items() if holds}


class _ExportPickler(pickle.Pickler):
    def __init__(self, file, min_bytes: int, holders: set[int]):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.min_bytes = min_bytes
        self.holders = holders
        self.handles: dict[int, tuple[bytes, int]] = {}  # allocation base -> (handle, size)
        self.devices: set[int] = set()
        self.shared_bytes = 0

    def reducer_override(self, obj):
        import cupy as cp

        if isinstance(obj, cp.ndarray) and obj.nbytes >= self.min_bytes:
            device = obj.device
            with device:
                if device.id not in self.devices:
                    # the arrays must be complete before another process reads them, and the
                    # driver call below needs this device's context to be current
                    device.synchronize()
                    self.devices.add(device.id)
                base, size = _allocation_range(obj.data.ptr)
                if base not in self.handles:
                    try:
                        handle = cp.cuda.runtime.ipcGetMemHandle(base)
                    except cp.cuda.runtime.CUDARuntimeError as exc:
                        raise RuntimeError(
                            "Cannot export a device array through CUDA IPC (arrays from "
                            "stream-ordered memory pools, e.g. cupy.cuda.MemoryAsyncPool, are not "
                            "supported)."
                        ) from exc
                    self.handles[base] = (handle, size)
                    self.shared_bytes += size
                handle, size = self.handles[base]
                return _open_ipc_array, (
                    handle, size, obj.data.ptr - base, obj.shape, obj.strides, obj.dtype.str,
                    device.pci_bus_id, os.getpid(),
                )
        if isinstance(obj, PicklesByReconstruction) and id(obj) in self.holders:
            # by state, rather than by running the constructor again (which would reload the
            # data); modules without large arrays (e.g. the trajectory generator) are rebuilt.
            # __getstate__ drops what the module does not pickle (e.g. its cached backend).
            state = obj.__getstate__()
            state = dict(state) if isinstance(state, dict) else vars(obj).copy()
            return copyreg.__newobj__, (type(obj),), state, None, None, _set_state
        return NotImplemented


def export_model(model: Any, min_bytes: int = 1 << 20) -> bytes:
    """Serialise `model` (e.g. a waveform model) for :func:`import_model` in other processes,
    without copying its large GPU arrays.

    Every CuPy array of at least `min_bytes` is replaced by a CUDA IPC handle to its device
    memory, which importing processes map instead of allocating their own copy. Modules holding
    such arrays are serialised by state; everything else is pickled as usual (FEW modules that
    pickle by reconstruction, such as trajectory generators, are rebuilt by the importer).

    Requirements:

    * The exporting process must keep `model` (or at least its large arrays) alive, and must
      outlive every importing process's use of it: the importers only map its memory.
    * Importing processes must not be forked from a process that has already initialised CUDA
      (use the ``spawn`` or ``forkserver`` start method), and must use the same GPU (selected
      before importing; it is checked by PCI bus id).
    * CUDA IPC is only available on Linux.

    NumPy arrays (e.g. models on the CPU backend) are pickled as usual, i.e. copied.

    Parameters:
        model: The object to export.
        min_bytes: Size from which a CuPy array is shared rather than copied.

    Returns:
        The serialised model.
    """
    if not sys.platform.startswith("linux"):
        raise NotImplementedError("CUDA IPC, used by export_model, is only available on Linux.")
    try:
        import cupy  # noqa: F401
    except ImportError:
        holders: set[int] = set()
    else:
        holders = _large_array_holders(model, min_bytes)
    buffer = io.BytesIO()
    _ExportPickler(buffer, min_bytes, holders).dump(model)
    return buffer.getvalue()


def import_model(data: bytes) -> Any:
    """Rebuild a model serialised by :func:`export_model` in another process.

    Its large GPU arrays are views of the exporting process's device memory, so they must be
    treated as read-only. Shared modules (e.g. the amplitude generator) are entered into this
    process's module cache, so waveform models built later in this process with the same options
    share them too.
    """
    return pickle.loads(data)


__all__ = [
    "clear_shared_module_cache",
    "export_model",
    "get_shared_module",
    "import_model",
    "num_shared_modules",
    "shared_module_key",
]
