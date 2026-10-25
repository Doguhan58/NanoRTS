import importlib
from typing import Any

__all__ = ["make", "map_name_to_scenario", "scenario_names"]

_NAMES_BOUND_ON_FIRST_USE = ("make", "map_name_to_scenario", "scenario_names")


def __getattr__(name: str) -> Any:
    if name in _NAMES_BOUND_ON_FIRST_USE:
        return getattr(
            importlib.import_module("nanorts.nanorts_classic.adapters.jaxmarl"), name
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
