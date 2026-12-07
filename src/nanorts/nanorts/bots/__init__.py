import importlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from nanorts.nanorts.bots.barricade_defense import barricadeDefense
from nanorts.nanorts.bots.bot import Bot
from nanorts.nanorts.bots.coac import coacAI
from nanorts.nanorts.bots.heavy_defense import heavyDefense
from nanorts.nanorts.bots.heavy_rush import heavyRush
from nanorts.nanorts.bots.light_defense import lightDefense
from nanorts.nanorts.bots.light_rush import lightRushAI
from nanorts.nanorts.bots.mayari_bot import mayari
from nanorts.nanorts.bots.mix import Group, GroupMix
from nanorts.nanorts.bots.obi_bot_kenobi import obiBotKenobi
from nanorts.nanorts.bots.passive import passiveAI
from nanorts.nanorts.bots.random_biased import randomAI, randomBiasedAI
from nanorts.nanorts.bots.ranged_defense import rangedDefense
from nanorts.nanorts.bots.ranged_rush import rangedRush
from nanorts.nanorts.bots.siege_push import siegePush
from nanorts.nanorts.bots.tma_bot import tma
from nanorts.nanorts.bots.worker_defense import workerDefense
from nanorts.nanorts.bots.worker_rush import workerRushAI

__all__ = [
    "LEARNER",
    "ROSTER",
    "SEAT_RULES",
    "Bot",
    "Group",
    "GroupMix",
    "SeatEnv",
    "SeatState",
    "SeatStep",
    "barricadeDefense",
    "coacAI",
    "heavyDefense",
    "heavyRush",
    "legal_seat_actions",
    "lightDefense",
    "lightRushAI",
    "mayari",
    "obiBotKenobi",
    "observe_seat",
    "passiveAI",
    "randomAI",
    "randomBiasedAI",
    "rangedDefense",
    "rangedRush",
    "reset_seat",
    "seat_commands",
    "seat_slot_cells",
    "siegePush",
    "step_seat",
    "tma",
    "workerDefense",
    "workerRushAI",
]

ROSTER: Mapping[str, Bot[Any]] = MappingProxyType(
    {
        bot.name: bot
        for bot in (
            passiveAI,
            randomAI,
            randomBiasedAI,
            obiBotKenobi,
            workerRushAI,
            lightRushAI,
            heavyRush,
            rangedRush,
            workerDefense,
            lightDefense,
            heavyDefense,
            rangedDefense,
            mayari,
            coacAI,
            tma,
        )
    }
)

_NAMES_BOUND_ON_FIRST_USE = (
    "LEARNER",
    "SEAT_RULES",
    "SeatEnv",
    "SeatState",
    "SeatStep",
    "legal_seat_actions",
    "observe_seat",
    "reset_seat",
    "seat_commands",
    "seat_slot_cells",
    "step_seat",
)


def __getattr__(name: str) -> Any:
    if name in _NAMES_BOUND_ON_FIRST_USE:
        return getattr(importlib.import_module("nanorts.nanorts.bots.seat"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
