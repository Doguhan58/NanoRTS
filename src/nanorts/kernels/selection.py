from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import jax
from jax import lax

from nanorts.kernels import build, library


def dispatch[T](*operands: Any, kernel: Callable[..., T], program: Callable[..., T]) -> T:
    if not selected():
        return program(*operands)
    leaves, tree = jax.tree.flatten(operands)
    traced = [isinstance(leaf, jax.core.Tracer) for leaf in leaves]
    if not any(traced):
        return _compiled(kernel, program)(*operands)
    if library.ONLY:
        return kernel(*operands)

    def bound(stage: Callable[..., T]) -> Callable[..., T]:
        def call(*dynamic: Any) -> T:
            given = iter(dynamic)
            return stage(
                *jax.tree.unflatten(
                    tree,
                    [
                        next(given) if t else leaf
                        for leaf, t in zip(leaves, traced, strict=True)
                    ],
                )
            )

        return call

    return lax.platform_dependent(
        *(leaf for leaf, t in zip(leaves, traced, strict=True) if t),
        cuda=bound(kernel),
        default=bound(program),
    )


@functools.lru_cache(maxsize=32)
def _compiled(kernel: Callable[..., Any], program: Callable[..., Any]) -> Any:
    return jax.jit(
        lambda *operands: dispatch(*operands, kernel=kernel, program=program)
    )


def only(enabled: bool = True) -> None:
    library.ONLY = enabled


def skips_programs() -> bool:
    return library.ONLY and selected()


def selected() -> bool:
    if not library.SELECTED:
        return False
    reason = _refusal()
    if reason:
        _warn_once(reason)
        return False
    return True


def devices_within(capabilities: frozenset[str]) -> bool:
    return library.capabilities() <= capabilities


@functools.cache
def shared_opt_in_bytes() -> int:
    loaded, _ = library.loaded()
    if loaded is None:
        return 0
    return library.shared_opt_in(
        [device.local_hardware_id for device in jax.local_devices(backend="cuda")]
    )


@functools.cache
def _refusal() -> str:
    loaded, reason = library.loaded()
    if loaded is None:
        return reason
    unserved = sorted(
        capability
        for capability in library.capabilities()
        if not build.serves(capability, loaded.architectures, loaded.ptx)
    )
    if unserved:
        return (
            f"the kernel library holds no code for compute capability {unserved}; "
            f"it carries SASS for {list(loaded.architectures)} and PTX for "
            f"{loaded.ptx}"
        )
    return library.self_check(
        [device.local_hardware_id for device in jax.devices("cuda")]
    )


@functools.cache
def _warn_once(reason: str) -> None:
    if not library.capabilities():
        return
    warnings.warn(
        f"nanoRTS runs its JAX programs: {reason}; set {library.SWITCH}=0 to "
        "skip the kernels",
        UserWarning,
        stacklevel=4,
    )
