from __future__ import annotations

from typing import Final

from nanorts.nanorts.bots import abstraction, family
from nanorts.nanorts.bots.abstraction import AbstractActions
from nanorts.nanorts.bots.bot import Bot

workerDefense: Final[Bot[AbstractActions]] = Bot(
    name="workerDefense",
    init=abstraction.empty_actions,
    act=family.bot_act(family.WORKER_DEFENSE),
)
