from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from nanorts.nanorts_classic.animation import attack
from nanorts.nanorts_classic.animation.assets import AnimationAssets, SpriteFrame
from nanorts.nanorts_classic.animation.marks import Marks, draw_cycles_left, draw_marks
from nanorts.nanorts_classic.animation.snapshot import (
    Snapshot,
    Unit,
    consecutive,
    units,
)
from nanorts.nanorts_classic.animation.status import draw_status, reserved_corner
from nanorts.nanorts_classic.model import (
    DIRECTION_LEFT,
    DIRECTION_OFFSETS,
    DIRECTION_RIGHT,
    KIND_ABSENT,
    KIND_ATTACK,
    KIND_HARVEST,
    KIND_MOVE,
    KIND_NONE,
    KIND_PRODUCE,
    KIND_RETURN,
)

if TYPE_CHECKING:
    import pygame

    from nanorts.nanorts_classic.animation.scene import Scene

FLASH_MS: Final[int] = 100

_ANIMATION_OF_KIND: Final[Mapping[int, str]] = {
    KIND_MOVE: "move",
    KIND_HARVEST: "harvest",
    KIND_RETURN: "return",
    KIND_PRODUCE: "produce",
    KIND_ATTACK: "attack",
}

_FALLBACKS: Final[Mapping[str, tuple[str, ...]]] = {
    "move": ("idle",),
    "attack": ("idle",),
    "harvest": ("idle",),
    "return": ("idle",),
    "produce": ("harvest", "idle"),
}

_PHASE_PER_BIRTH_MS: Final[int] = 137

_PLAYER_ONE: Final[int] = 1


class Shown(NamedTuple):
    unit: Unit
    action: Unit | None
    x: float
    y: float
    progress: float
    facing_left: bool


def draw(assets: AnimationAssets, was: Snapshot | None, now: Snapshot, fraction: float, presentation_ms: float, scene: Scene, marks: Marks | None = None, zoom: int = 1) -> np.ndarray:
    factor = whole_number(zoom, "zoom")
    if not consecutive(was, now):
        was, scene = None, type(scene)()
    if was is None:
        shown = still_units(assets, units(now), scene)
    else:
        shown = shown_units(assets, units(was), units(now), int(now.time), int(was.time) + fraction, scene, reached=fraction >= 1)
    places = {
        birth: _rounded(attack.drawn_position(item, shown, scene.last_strike.get(birth), assets, presentation_ms))
        for birth, item in shown.items()
    }
    canvas = assets.terrain.copy()
    _draw_silhouettes(canvas, assets, shown)
    _draw_units(canvas, assets, shown, places, scene, presentation_ms)
    attack.draw_projectiles(canvas, assets, shown, places)
    _draw_effects(canvas, assets, scene, presentation_ms)
    draw_status(canvas, assets, shown, places)
    if marks is not None:
        draw_marks(canvas, assets, marks, places, now)
    canvas = _enlarged(canvas, factor)
    if marks is not None:
        draw_cycles_left(canvas, assets, marks, places, now, factor)
    return _pixels(canvas)


def whole_number(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return int(value)


def duration(frames: tuple[SpriteFrame, ...]) -> int:
    return sum(frame.duration for frame in frames)


def shown_units(assets: AnimationAssets, was: Mapping[int, Unit], now: Mapping[int, Unit], now_time: int, moment: float, scene: Scene, reached: bool) -> dict[int, Shown]:
    drawn = now if reached else was
    return {birth: _shown(assets, unit, _action(birth, was, now, now_time), moment, scene) for birth, unit in drawn.items()}


def still_units(assets: AnimationAssets, now: Mapping[int, Unit], scene: Scene) -> dict[int, Shown]:
    return {birth: _shown(assets, unit, None, 0.0, scene) for birth, unit in now.items()}


def _frame_at(frames: tuple[SpriteFrame, ...], at: float) -> SpriteFrame | None:
    for frame in frames:
        if at < frame.duration:
            return frame
        at -= frame.duration
    return None


def _action(birth: int, was: Mapping[int, Unit], now: Mapping[int, Unit], now_time: int) -> Unit | None:
    here = now.get(birth)
    if here is not None and here.pending_kind != KIND_ABSENT:
        return here if here.pending_kind > KIND_NONE else None
    before = was.get(birth)
    if before is not None and before.pending_kind > KIND_NONE and (before.pending_completes_at == now_time or here is None):
        return before
    return None


def _shown(assets: AnimationAssets, unit: Unit, action: Unit | None, moment: float, scene: Scene) -> Shown:
    x, y = unit.cell % assets.width, unit.cell // assets.width
    progress = 0.0
    if action is not None:
        progress = min(max((moment - action.pending_issued_at) / max(action.pending_completes_at - action.pending_issued_at, 1), 0.0), 1.0)
        if action.pending_kind == KIND_MOVE:
            dx, dy = DIRECTION_OFFSETS[action.pending_direction]
            x, y = action.cell % assets.width + dx * progress, action.cell // assets.width + dy * progress
    return Shown(unit, action, x * assets.cell, y * assets.cell, progress, _faces_left(unit, action, assets.width, scene))


def _faces_left(unit: Unit, action: Unit | None, width: int, scene: Scene) -> bool:
    if action is not None:
        if action.pending_kind == KIND_ATTACK:
            across = action.pending_target_cell % width - action.cell % width
            if across:
                return across < 0
        elif action.pending_direction in (DIRECTION_RIGHT, DIRECTION_LEFT):
            return action.pending_direction == DIRECTION_LEFT
    return scene.facing_left.get(unit.birth, unit.owner == _PLAYER_ONE)


def _rounded(position: tuple[float, float]) -> tuple[int, int]:
    return round(position[0]), round(position[1])


def _draw_silhouettes(canvas: pygame.Surface, assets: AnimationAssets, shown: Mapping[int, Shown]) -> None:
    for item in shown.values():
        corner = reserved_corner(item, assets)
        if corner is None:
            continue
        silhouette = assets.silhouettes[item.action.pending_produced_type][item.unit.owner + 1]
        cut = round(silhouette.bottom + 1 - item.progress * (silhouette.bottom + 1 - silhouette.top))
        picture = silhouette.left if item.unit.owner == _PLAYER_ONE else silhouette.right
        canvas.blit(picture, (corner[0], corner[1] + cut), (0, cut, assets.cell, assets.cell - cut))


def _draw_units(canvas: pygame.Surface, assets: AnimationAssets, shown: Mapping[int, Shown], places: Mapping[int, tuple[int, int]], scene: Scene, presentation_ms: float) -> None:
    striking = {birth for birth, item in shown.items() if item.action is not None and item.action.pending_kind == KIND_ATTACK}
    for birth in sorted(shown, key=lambda birth: (places[birth][1], birth in striking, birth)):
        frame = _sprite_frame(assets, shown[birth], presentation_ms)
        flashing = birth in scene.last_hit and presentation_ms - scene.last_hit[birth] < FLASH_MS
        if flashing:
            picture = frame.white_left if shown[birth].facing_left else frame.white_right
        else:
            picture = frame.left if shown[birth].facing_left else frame.right
        canvas.blit(picture, places[birth])


def _sprite_frame(assets: AnimationAssets, item: Shown, presentation_ms: float) -> SpriteFrame:
    animations = assets.animations[item.unit.unit_type][item.unit.owner + 1]
    clock = presentation_ms + item.unit.birth * _PHASE_PER_BIRTH_MS
    if item.action is None:
        return _looped(animations["idle"], clock)
    name, frames = _animation(animations, _ANIMATION_OF_KIND[item.action.pending_kind])
    if name == "attack":
        return _stretched(frames, item.progress)
    return _looped(frames, clock)


def _animation(animations: Mapping[str, tuple[SpriteFrame, ...]], name: str) -> tuple[str, tuple[SpriteFrame, ...]]:
    return next((candidate, animations[candidate]) for candidate in (name, *_FALLBACKS[name]) if candidate in animations)


def _looped(frames: tuple[SpriteFrame, ...], clock: float) -> SpriteFrame:
    return _frame_at(frames, clock % duration(frames)) or frames[-1]


def _stretched(frames: tuple[SpriteFrame, ...], progress: float) -> SpriteFrame:
    return _frame_at(frames[:-1], progress * duration(frames)) or frames[-1]


def _draw_effects(canvas: pygame.Surface, assets: AnimationAssets, scene: Scene, presentation_ms: float) -> None:
    for effect in scene.effects:
        frame = _frame_at(assets.shared.get(effect.name, ()), presentation_ms - effect.start)
        if frame is not None:
            canvas.blit(frame.right, (effect.x, effect.y))


def _enlarged(canvas: pygame.Surface, factor: int) -> pygame.Surface:
    import pygame

    if factor > 1:
        return pygame.transform.scale(canvas, (canvas.get_width() * factor, canvas.get_height() * factor))
    return canvas


def _pixels(canvas: pygame.Surface) -> np.ndarray:
    import pygame

    pixels = np.frombuffer(bytearray(pygame.image.tobytes(canvas, "RGB")), np.uint8)
    return pixels.reshape(canvas.get_height(), canvas.get_width(), 3)
