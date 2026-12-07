import importlib
import types
from collections.abc import Mapping
from typing import Any

__all__ = [
    "DOUBLE_BUFFER_COMPILER_OPTIONS",
    "RECOMMENDED_COMPILER_OPTIONS",
    "make",
    "map_name_to_scenario",
    "scenario_names",
]

RECOMMENDED_COMPILER_OPTIONS: Mapping[str, str] = types.MappingProxyType(
    {
        "xla_gpu_enable_command_buffer": (
            "FUSION,WHILE,CONDITIONAL,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,"
            "CUBLAS,CUBLASLT,CUDNN,CONVOLUTION"
        ),
        "xla_gpu_graph_min_graph_size": "2",
        "xla_gpu_memory_limit_slop_factor": "300",
    }
)

DOUBLE_BUFFER_COMPILER_OPTIONS: Mapping[str, str] = types.MappingProxyType(
    {"xla_gpu_enable_while_loop_unrolling": "WHILE_LOOP_UNROLLING_DOUBLE_BUFFER"}
)

_EDITION_ADAPTERS: Mapping[str, str] = types.MappingProxyType(
    {
        "NanoRTS": "nanorts.nanorts.adapters.jaxmarl",
        "NanoRTS-Classic": "nanorts.nanorts_classic.adapters.jaxmarl",
    }
)

_NAMES_BOUND_ON_FIRST_USE = ("map_name_to_scenario", "scenario_names")


def make(env_id: str, *, scenario: Any, **options: Any) -> Any:
    if env_id not in _EDITION_ADAPTERS:
        raise ValueError(
            f"nanorts.make refuses environment id {env_id!r}: the accepted ids are "
            f"{list(_EDITION_ADAPTERS)}"
        )
    adapter = importlib.import_module(_EDITION_ADAPTERS[env_id])
    return adapter.make(env_id, scenario=scenario, **options)


def __getattr__(name: str) -> Any:
    if name in _NAMES_BOUND_ON_FIRST_USE:
        return getattr(importlib.import_module(_EDITION_ADAPTERS["NanoRTS"]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
