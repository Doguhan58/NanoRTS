from __future__ import annotations

from typing import Final

from nanorts.nanorts.bots import abstraction, family
from nanorts.nanorts.bots.abstraction import AbstractActions
from nanorts.nanorts.bots.bot import Bot
from nanorts.nanorts.model import TYPE_RANGED

rangedDefense: Final[Bot[AbstractActions]] = Bot(
    name="rangedDefense",
    init=abstraction.empty_actions,
    act=family.bot_act(family.BARRACKS_DEFENSE, TYPE_RANGED),
)
