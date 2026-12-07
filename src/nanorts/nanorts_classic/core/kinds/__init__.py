from typing import Final

from nanorts.nanorts_classic.core.kinds import (
    attack,
    harvest,
    move,
    none,
    produce,
    return_,
)
from nanorts.nanorts_classic.core.kinds.action_kind import (
    ActionKind,
    IsValid,
    LegalityGrid,
    Member,
    Request,
    RetainedActor,
)
from nanorts.nanorts_classic.model import (
    ACTION_KIND_COUNT,
    KIND_PRODUCE,
    POSITION_CLAIMING_KINDS,
)

__all__ = [
    "CLAIMLESS_KINDS",
    "KINDS",
    "ActionKind",
    "IsValid",
    "LegalityGrid",
    "Member",
    "Request",
    "RetainedActor",
]

KINDS: Final[tuple[ActionKind, ...]] = (
    none.KIND,
    move.KIND,
    harvest.KIND,
    return_.KIND,
    produce.KIND,
    attack.KIND,
)

CLAIMLESS_KINDS: Final[tuple[ActionKind, ...]] = tuple(
    kind for kind in KINDS if not kind.claims_position and kind.cost is None
)

if [kind.code for kind in KINDS] != list(range(ACTION_KIND_COUNT)):
    raise ImportError("KINDS must hold one kind per code, in code order")
if (
    tuple(kind.code for kind in KINDS if kind.claims_position)
    != POSITION_CLAIMING_KINDS
):
    raise ImportError("the kinds claiming a position disagree with the model")
if any(kind.creates_unit and not kind.claims_position for kind in KINDS):
    raise ImportError("a kind creating units must claim the cell it creates them on")
if tuple(kind.code for kind in KINDS if kind.cost is not None) != (KIND_PRODUCE,):
    raise ImportError(
        "only PRODUCE may cost resources: Admission's claimless bulk pass relies "
        "on its balance check"
    )
