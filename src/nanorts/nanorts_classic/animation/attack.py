from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from nanorts.nanorts_classic.animation.status import status_pixel
from nanorts.nanorts_classic.model import KIND_ATTACK

if TYPE_CHECKING:
    import pygame

    from nanorts.nanorts_classic.animation.assets import AnimationAssets, SpriteFrame
    from nanorts.nanorts_classic.animation.frame import Shown
    from nanorts.nanorts_classic.animation.snapshot import Unit
    from nanorts.nanorts_classic.model import UnitType

RETURN_MS: Final[int] = 100

_LUNGE_REACH: Final[int] = 5

_STRIKE_SHARE_WITHOUT_ATTACK: Final[float] = 0.2

_SHORTEST: Final[float] = 1e-6

_LUNGE: Final[str] = "lunge"

_ARROW: Final[str] = "arrow"

_QUARTER_TURN: Final[int] = 90


class Strike(NamedTuple):
    dx: float
    dy: float
    start: float


def shown_attacks(unit_types: tuple[UnitType, ...]) -> tuple[str, ...]:
    return tuple(_shown_attack(unit) for unit in unit_types)


def struck_cells(action: Unit, assets: AnimationAssets) -> tuple[int, ...]:
    return (action.pending_target_cell,)


def landing_effects(action: Unit, assets: AnimationAssets) -> tuple[tuple[str, int, int], ...]:
    return ()


def drawn_position(item: Shown, shown: Mapping[int, Shown], strike: Strike | None, assets: AnimationAssets, presentation_ms: float) -> tuple[float, float]:
    if _attacking(item) and assets.attacks[item.unit.unit_type] == _LUNGE:
        return _lunged(item, _aim(item.action.pending_target_cell, shown, assets), assets)
    if strike is not None:
        return _returning(item, strike, presentation_ms)
    return item.x, item.y


def strike(item: Shown, action: Unit, shown: Mapping[int, Shown], assets: AnimationAssets, presentation_ms: float) -> Strike | None:
    if assets.attacks[action.unit_type] != _LUNGE:
        return None
    target_x, target_y = _aim(action.pending_target_cell, shown, assets)
    length = max(np.hypot(target_x - item.x, target_y - item.y), _SHORTEST)
    reach = _LUNGE_REACH * status_pixel(assets)
    return Strike(float((target_x - item.x) / length * reach), float((target_y - item.y) / length * reach), presentation_ms)


def draw_projectiles(canvas: pygame.Surface, assets: AnimationAssets, shown: Mapping[int, Shown], places: Mapping[int, tuple[int, int]]) -> None:
    import pygame

    for birth in sorted(shown):
        item = shown[birth]
        shown_as = assets.attacks[item.unit.unit_type]
        frames = assets.shared.get(shown_as)
        if not _attacking(item) or shown_as == _LUNGE or frames is None or item.progress < 1 - _strike_share(_animations(item, assets)):
            continue
        start_x, start_y = places[birth]
        end_x, end_y = _arrow_aim(item.action.pending_target_cell, shown, places, assets)
        flown = _strike_progress(item, assets)
        picture = frames[0].right
        if shown_as == _ARROW:
            picture = pygame.transform.rotate(picture, _QUARTER_TURN * _quarter_turns(end_x - start_x, end_y - start_y))
        canvas.blit(picture, (round(start_x + (end_x - start_x) * flown), round(start_y + (end_y - start_y) * flown)))


def _shown_attack(unit: UnitType) -> str:
    if unit.attack_range > 1:
        return _ARROW
    return _LUNGE


def _attacking(item: Shown) -> bool:
    return item.action is not None and item.action.pending_kind == KIND_ATTACK


def _aim(target_cell: int, shown: Mapping[int, Shown], assets: AnimationAssets) -> tuple[float, float]:
    target = _standing_on(target_cell, shown)
    if target is None:
        return _cell_corner(target_cell, assets)
    return shown[target].x, shown[target].y


def _arrow_aim(target_cell: int, shown: Mapping[int, Shown], places: Mapping[int, tuple[int, int]], assets: AnimationAssets) -> tuple[float, float]:
    target = _standing_on(target_cell, shown)
    if target is None:
        return _cell_corner(target_cell, assets)
    return places[target]


def _standing_on(cell: int, shown: Mapping[int, Shown]) -> int | None:
    return next((birth for birth, other in shown.items() if other.unit.cell == cell), None)


def _quarter_turns(dx: float, dy: float) -> int:
    if abs(dx) >= abs(dy):
        return 0 if dx >= 0 else 2
    return 1 if dy < 0 else 3


def _lunged(item: Shown, aim: tuple[float, float], assets: AnimationAssets) -> tuple[float, float]:
    reach = _LUNGE_REACH * status_pixel(assets) * _strike_progress(item, assets)
    aim_x, aim_y = aim
    length = max(np.hypot(aim_x - item.x, aim_y - item.y), _SHORTEST)
    return float(item.x + (aim_x - item.x) / length * reach), float(item.y + (aim_y - item.y) / length * reach)


def _strike_progress(item: Shown, assets: AnimationAssets) -> float:
    share = _strike_share(_animations(item, assets))
    return min(max((item.progress - (1 - share)) / share, 0.0), 1.0)


def _returning(item: Shown, struck: Strike, presentation_ms: float) -> tuple[float, float]:
    left = 1 - (presentation_ms - struck.start) / RETURN_MS
    if left <= 0:
        return item.x, item.y
    return item.x + struck.dx * left, item.y + struck.dy * left


def _animations(item: Shown, assets: AnimationAssets) -> Mapping[str, tuple[SpriteFrame, ...]]:
    return assets.animations[item.unit.unit_type][item.unit.owner + 1]


def _strike_share(animations: Mapping[str, tuple[SpriteFrame, ...]]) -> float:
    frames = animations.get("attack")
    if frames is None:
        return _STRIKE_SHARE_WITHOUT_ATTACK
    return frames[-1].duration / sum(frame.duration for frame in frames)


def _cell_corner(cell: int, assets: AnimationAssets) -> tuple[float, float]:
    return cell % assets.width * assets.cell, cell // assets.width * assets.cell
