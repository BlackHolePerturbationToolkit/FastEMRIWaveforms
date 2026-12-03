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
  ``multiprocessing`` workers) without each of them holding its large arrays. The exporting
  process keeps the data and importing processes map the same memory, so they neither read the
  data files nor allocate the arrays again. Arrays on a CUDA device are mapped through CUDA IPC;
  arrays in host memory (the CPU and Metal backends) through POSIX shared memory.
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
from multiprocessing import shared_memory
from typing import Any, Callable, Hashable, Optional

import numpy as np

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
    if not backend.uses_cuda:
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
# Export / import between processes: CUDA IPC for device arrays, shared memory for host arrays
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


_segments_lock = threading.Lock()
_exported_segments: dict[int, tuple[Any, int]] = {}  # id of a buffer's owner -> (segment, address)
_attached_segments: dict[str, Any] = {}  # segment name -> mapping, per importing process


def _buffer_owner(array: np.ndarray) -> np.ndarray:
    """The array owning the memory `array` views (itself, unless it is a view), or a contiguous
    array spanning it if the owner is not a NumPy array (e.g. a memory map)."""
    owner = array
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    return owner


def _release_segment(owner_id: int) -> None:
    """Free the shared copy of an exported buffer, once its source array is gone (or at exit).
    Processes that have already mapped it keep their mapping."""
    with _segments_lock:
        entry = _exported_segments.pop(owner_id, None)
    if entry is not None:
        segment = entry[0]
        segment.close()
        try:
            segment.unlink()
        except FileNotFoundError:  # already removed, e.g. by the resource tracker
            pass


def _export_host_array(array: np.ndarray) -> tuple[str, int, int, bool]:
    """Place the memory `array` views in a shared memory segment, once per owning array, and
    return ``(segment name, segment size, offset of the array's first element, standalone)``.

    Views of one owner (e.g. an array and its flattened view) map to the same segment, so they
    still alias each other in the importing processes. If the owner is not a contiguous NumPy
    array (e.g. a strided view of some other buffer), `array` is shared on its own instead, in C
    order (`standalone`). The segment lives until the owning array is garbage collected or this
    process exits.
    """
    owner = _buffer_owner(array)
    standalone = not (owner.flags.c_contiguous or owner.flags.f_contiguous)
    if standalone:
        owner = array
    with _segments_lock:
        entry = _exported_segments.get(id(owner))
        if entry is None:
            segment = shared_memory.SharedMemory(create=True, size=max(owner.nbytes, 1))
            # same memory layout as the owner, so that the strides of its views stay valid
            order = "C" if standalone or owner.flags.c_contiguous else "F"
            target = np.ndarray(owner.shape, owner.dtype, buffer=segment.buf, order=order)
            target[...] = owner
            del target
            entry = _exported_segments[id(owner)] = (segment, owner.__array_interface__["data"][0])
            weakref.finalize(owner, _release_segment, id(owner))
        segment, low = entry
    offset = 0 if standalone else array.__array_interface__["data"][0] - low
    return segment.name, owner.nbytes, offset, standalone


def _attach_segment(name: str):
    """Map a shared memory segment created by another process, without taking ownership of it."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    # Before Python 3.13, attaching registers the segment with this process's resource tracker,
    # which would remove it (for every process) when this process exits. Only the exporter owns it.
    from multiprocessing import resource_tracker

    register = resource_tracker.register
    resource_tracker.register = lambda *args, **kwargs: None
    try:
        return shared_memory.SharedMemory(name=name)
    finally:
        resource_tracker.register = register


def _open_host_array(name, size, offset, shape, strides, dtype, owner_pid):
    """Unpickle an exported host array as a read-only view of the exporter's shared memory."""
    if owner_pid == os.getpid():
        raise ValueError(
            "import_model() must be called in another process than export_model(): within one "
            "process, models already share their data through the module cache."
        )
    with _segments_lock:
        segment = _attached_segments.get(name)
        if segment is None:
            try:
                segment = _attach_segment(name)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "The shared memory of an exported model no longer exists: the exporting "
                    "process must keep the model alive while it is being imported."
                ) from exc
            _attached_segments[name] = segment
    array = np.ndarray(shape, dtype, buffer=segment.buf, offset=offset, strides=strides)
    array.flags.writeable = False
    return array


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


def _cupy():
    """The CuPy module, or None if it is not installed."""
    try:
        import cupy
    except ImportError:
        return None
    return cupy


def _array_types() -> tuple[type, ...]:
    """The array classes that can be shared between processes: NumPy's and, if installed, CuPy's."""
    cp = _cupy()
    return (np.ndarray,) if cp is None else (np.ndarray, cp.ndarray)


def _children(obj, array_types: tuple[type, ...]) -> list:
    """The objects the export search descends into from `obj`: container items, and the instance
    attributes of FEW objects (not those of other libraries, e.g. compiled kernels)."""
    cls = type(obj)  # not isinstance(), which even a dead weak proxy answers with an error
    if issubclass(cls, array_types):
        return []
    if issubclass(cls, dict):
        return list(obj.values())
    if issubclass(cls, (list, tuple, set, frozenset)):
        return list(obj)
    if _is_ours(cls):
        # read the instance dict directly
        try:
            attrs = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            return []
        return list(attrs.values()) if isinstance(attrs, dict) else []
    return []


def _shareable_flag(obj) -> Optional[bool]:
    """The ``shareable`` flag of a FEW module (True: read-only once built, e.g. an interpolated
    amplitude model; False: it may write to its arrays), or None if its class has no such flag."""
    if not _is_ours(type(obj)):
        return None
    flag = getattr(type(obj), "shareable", None)
    return None if flag is None else flag is True


def _shared_arrays(root: Any, min_bytes: int) -> dict[int, Any]:
    """The arrays of at least `min_bytes` to share with importing processes (by id): the CuPy
    and NumPy arrays that belong to shareable modules, which are read-only once built.

    An array belongs to the nearest module above it that has a ``shareable`` flag: objects without
    the flag (e.g. the spline evaluators inside an amplitude model) inherit it from the object
    holding them, while a module setting ``shareable = False`` keeps its arrays private even inside
    a shareable one. Arrays that are not shared (e.g. work buffers a module overwrites on every
    call) are copied, so that each importer has its own: sharing them would make every importing
    process write to the same memory.
    """
    array_types = _array_types()

    shared: dict[int, Any] = {}
    seen: set[tuple[int, bool]] = set()
    stack = [(root, False)]
    while stack:
        obj, inside = stack.pop()
        if (id(obj), inside) in seen:
            continue
        seen.add((id(obj), inside))
        flag = _shareable_flag(obj)
        if flag is not None:
            inside = flag
        if issubclass(type(obj), array_types):
            if inside and obj.nbytes >= min_bytes:
                shared[id(obj)] = obj  # keep it referenced, so that its id stays unique
            continue
        stack.extend((child, inside) for child in _children(obj, array_types))
    return shared


def _shared_array_holders(root: Any, shared: dict[int, Any]) -> set[int]:
    """ids of the objects from which a shared array can be reached. They are pickled by state:
    reconstructing them would load or allocate the shared data again."""
    array_types = _array_types()

    found: dict[int, bool] = {}

    def visit(obj) -> bool:
        key = id(obj)
        if key in found:
            return found[key]
        found[key] = False  # also breaks cycles
        holds = key in shared or any([visit(child) for child in _children(obj, array_types)])
        found[key] = holds
        return holds

    visit(root)
    return {key for key, holds in found.items() if holds}


def _large_array_holders(root: Any, min_bytes: int) -> set[int]:
    """ids of the objects from which a shared array (see :func:`_shared_arrays`) of at least
    `min_bytes` can be reached."""
    return _shared_array_holders(root, _shared_arrays(root, min_bytes))


class _ExportPickler(pickle.Pickler):
    def __init__(self, file, shared: dict[int, Any], holders: set[int], cp: Any = None):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.shared = shared  # id -> array, of the arrays to share rather than copy
        self.holders = holders
        self.cp = cp  # None without CuPy: only host arrays are shared
        self.handles: dict[int, tuple[bytes, int]] = {}  # allocation base -> (handle, size)
        self.devices: set[int] = set()
        self.shared_bytes = 0

    def reducer_override(self, obj):
        if isinstance(obj, Backend):
            # backends hold compiled modules, which cannot be pickled; they are looked up again
            # by name (e.g. in the arguments recorded by modules pickled by state)
            return get_backend, (obj.name,)
        cp = self.cp
        if id(obj) in self.shared and type(obj) is np.ndarray:
            name, size, offset, standalone = _export_host_array(obj)
            return _open_host_array, (
                name, size, offset, obj.shape, None if standalone else obj.strides,
                obj.dtype.str, os.getpid(),
            )
        if cp is not None and id(obj) in self.shared and isinstance(obj, cp.ndarray):
            if not sys.platform.startswith("linux"):
                raise NotImplementedError(
                    "CUDA IPC, used by export_model for device arrays, is only available on Linux."
                )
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
    without each of them holding a copy of its large, read-only arrays.

    Every array of at least `min_bytes` that belongs to a ``shareable`` module (one that is
    read-only once built, e.g. the spline-based amplitude models) is replaced by a reference to
    memory that importing processes map instead of allocating their own copy:

    * A CuPy array (the CUDA backends) by a CUDA IPC handle to its device memory.
    * A NumPy array (the CPU and Metal backends) by the name of a POSIX shared memory segment
      holding a copy of it. The copy is made once per array, however often the model is exported,
      and is freed when the array is garbage collected or the exporting process exits. The
      exporting process therefore holds the data twice (its own arrays and the shared copy);
      importing processes hold none.

    Arrays of other modules are never shared, as their owners may write to them; they are copied,
    so that each importer has its own. An object without a ``shareable`` flag (e.g. a spline
    evaluator inside an amplitude model) follows the module holding it. Modules holding shared
    arrays (and the objects leading to them) are serialised by state; everything else is pickled
    as usual (FEW modules that pickle by reconstruction, such as trajectory generators, are
    rebuilt by the importer).

    Requirements:

    * The exporting process must keep `model` (or at least its large arrays) alive until every
      importing process has imported it. For device arrays it must also outlive every importing
      process's use of them, as the importers only map its device memory.
    * Importing processes must be other processes than the exporter, and should be started with
      the ``spawn`` or ``forkserver`` method: a forked process must not use CUDA or Metal if its
      parent has already initialised them.
    * For device arrays, importing processes must use the same GPU (selected before importing;
      it is checked by PCI bus id), and the platform must be Linux (CUDA IPC).

    Parameters:
        model: The object to export.
        min_bytes: Size from which an array of a shareable module is shared rather than copied.

    Returns:
        The serialised model.
    """
    shared = _shared_arrays(model, min_bytes)
    holders = _shared_array_holders(model, shared)
    buffer = io.BytesIO()
    _ExportPickler(buffer, shared, holders, _cupy()).dump(model)
    return buffer.getvalue()


def import_model(data: bytes) -> Any:
    """Rebuild a model serialised by :func:`export_model` in another process.

    Its large arrays are views of the exporting process's device memory or of its shared host
    memory, so they must be treated as read-only (the host arrays are marked as such). Shared
    modules (e.g. the amplitude generator) are entered into this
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
