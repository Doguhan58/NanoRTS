from __future__ import annotations

from typing import Final

from jax import Array

from nanorts.nanorts_classic.bots import abstraction, family
from nanorts.nanorts_classic.bots.abstraction import AbstractActions
from nanorts.nanorts_classic.bots.bot import Bot
from nanorts.nanorts_classic.model import TYPE_RANGED, Commands, GameConfig, State


def _act(key: Array, actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
    del key
    return family.act(
        family.BARRACKS_DEFENSE, actions, state, game, player, trained=TYPE_RANGED
    )


rangedDefense: Final[Bot[AbstractActions]] = Bot(
    name="rangedDefense", init=abstraction.empty_actions, act=_act
)
