from __future__ import annotations

import ctypes
import dataclasses
import functools
import os
import threading
from pathlib import Path

import jax

from nanorts.kernels import build

SWITCH = "NANORTS_KERNELS"

_PREFIX = "nanorts_"

_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class _Library:
    path: Path
    digest: str
    targets: tuple[str, ...]
    architectures: tuple[str, ...]
    ptx: str | None
    handle: ctypes.CDLL


SELECTED: bool = os.environ.get(SWITCH) != "0"

ONLY: bool = os.environ.get(SWITCH) == "only"


def loaded() -> tuple[_Library | None, str]:
    with _LOCK:
        return _loaded()


@functools.cache
def _loaded() -> tuple[_Library | None, str]:
    if not SELECTED:
        return None, f"{SWITCH} is 0"
    if not capabilities():
        return None, "JAX sees no CUDA device"
    try:
        compilers = build.toolchain()
        directory = build.cache()
        built = build.cached(build.PACKAGE, compilers, directory)
        if built is None:
            built = build.build(
                build.PACKAGE, build.for_devices(compilers, capabilities()), directory
            )
    except (build.KernelBuildError, OSError) as error:
        return None, f"the kernel library was not built: {error}"
    return _opened(built)


def _opened(built: build.Build) -> tuple[_Library | None, str]:
    try:
        handle = ctypes.CDLL(str(built.library))
        handle.nanorts_build_id.restype = ctypes.c_char_p
        handle.nanorts_targets.restype = ctypes.c_char_p
        handle.nanorts_self_check.restype = ctypes.c_char_p
        handle.nanorts_self_check.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
        ]
        handle.nanorts_shared_opt_in.restype = ctypes.c_int64
        handle.nanorts_shared_opt_in.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
        ]
        digest = handle.nanorts_build_id().decode()
        targets = tuple(
            sorted(filter(None, handle.nanorts_targets().decode().split(",")))
        )
    except (OSError, AttributeError) as error:
        return None, f"the kernel library at {built.library} did not load: {error}"
    if digest != built.digest:
        return None, f"{built.library} carries digest {digest}, not {built.digest}"
    strays = [name for name in targets if not name.startswith(_PREFIX)]
    if strays:
        return None, f"the kernel library defines unprefixed targets {strays}"
    for name in targets:
        jax.ffi.register_ffi_target(
            name, jax.ffi.pycapsule(getattr(handle, name)), platform="CUDA"
        )
    return _Library(
        path=built.library,
        digest=digest,
        targets=targets,
        architectures=built.architectures,
        ptx=built.ptx,
        handle=handle,
    ), ""


@functools.cache
def capabilities() -> frozenset[str]:
    try:
        devices = jax.devices("cuda")
    except RuntimeError:
        return frozenset()
    return frozenset(
        str(getattr(device, "compute_capability", "unknown")) for device in devices
    )


def build_id() -> str | None:
    library, _ = loaded()
    return None if library is None else library.digest


def targets() -> tuple[str, ...]:
    library, _ = loaded()
    return () if library is None else library.targets


def shared_opt_in(devices: list[int]) -> int:
    library, _ = loaded()
    if library is None:
        return 0
    ordinals = (ctypes.c_int32 * len(devices))(*devices)
    return library.handle.nanorts_shared_opt_in(ordinals, len(devices))


def self_check(devices: list[int]) -> str:
    library, reason = loaded()
    if library is None:
        return reason
    ordinals = (ctypes.c_int32 * len(devices))(*devices)
    failure = library.handle.nanorts_self_check(ordinals, len(devices)).decode()
    return f"the kernel library's self-check failed on {failure}" if failure else ""
