from __future__ import annotations

from typing import Final

from nanorts.nanorts_classic.bots import abstraction, family
from nanorts.nanorts_classic.bots.abstraction import AbstractActions
from nanorts.nanorts_classic.bots.bot import Bot
from nanorts.nanorts_classic.model import TYPE_RANGED

rangedDefense: Final[Bot[AbstractActions]] = Bot(
    name="rangedDefense",
    init=abstraction.empty_actions,
    act=family.bot_act(family.BARRACKS_DEFENSE, TYPE_RANGED),
)
