from __future__ import annotations

from typing import Final

from nanorts.nanorts_classic.bots import abstraction, family
from nanorts.nanorts_classic.bots.abstraction import AbstractActions
from nanorts.nanorts_classic.bots.bot import Bot

workerDefense: Final[Bot[AbstractActions]] = Bot(
    name="workerDefense",
    init=abstraction.empty_actions,
    act=family.bot_act(family.WORKER_DEFENSE),
)
