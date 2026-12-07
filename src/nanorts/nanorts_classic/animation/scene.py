from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from nanorts.nanorts_classic.animation import attack
from nanorts.nanorts_classic.animation.assets import AnimationAssets
from nanorts.nanorts_classic.animation.frame import FLASH_MS, duration, shown_units
from nanorts.nanorts_classic.animation.snapshot import (
    Snapshot,
    Unit,
    consecutive,
    units,
)
from nanorts.nanorts_classic.model import (
    DIRECTION_OFFSETS,
    KIND_ATTACK,
    KIND_HARVEST,
    KIND_RETURN,
)


class Effect(NamedTuple):
    name: str
    birth: int
    x: int
    y: int
    start: float


@dataclasses.dataclass(frozen=True)
class Scene:
    facing_left: Mapping[int, bool] = dataclasses.field(default_factory=lambda: MappingProxyType({}))
    effects: tuple[Effect, ...] = ()
    last_hit: Mapping[int, float] = dataclasses.field(default_factory=lambda: MappingProxyType({}))
    last_strike: Mapping[int, attack.Strike] = dataclasses.field(default_factory=lambda: MappingProxyType({}))


def advance(assets: AnimationAssets, was: Snapshot | None, now: Snapshot, presentation_ms: float, scene: Scene) -> Scene:
    if not consecutive(was, now):
        return Scene()
    before, after = units(was), units(now)
    now_time = int(now.time)
    ended = shown_units(assets, before, after, now_time, now_time, scene, reached=False)
    impact = shown_units(assets, before, after, now_time, now_time, scene, reached=True)
    due = [item.action for item in ended.values() if item.action is not None and item.action.pending_completes_at == now_time]
    facing_left = {**scene.facing_left, **{birth: item.facing_left for birth, item in ended.items()}}
    last_hit = dict(scene.last_hit)
    last_strike = dict(scene.last_strike)
    attacks = sorted(action for action in due if action.pending_kind == KIND_ATTACK)
    for action in attacks:
        struck = attack.strike(ended[action.birth], action, impact, assets, presentation_ms)
        if struck is not None:
            last_strike[action.birth] = struck
    effects = [effect for effect in scene.effects if presentation_ms - effect.start < _effect_length(assets, effect.name)]
    effects += [Effect(name, action.birth, x, y, presentation_ms) for action in attacks for name, x, y in attack.landing_effects(action, assets)]
    for birth in sorted(before):
        unit, later = before[birth], after.get(birth)
        x, y = round(ended[birth].x), round(ended[birth].y)
        if later is None:
            if _killed(assets, unit, due):
                effects.append(Effect("puff", birth, x, y, presentation_ms))
            continue
        if later.hit_points < unit.hit_points:
            last_hit[birth] = presentation_ms
        if later.carried_resources != unit.carried_resources and unit.pending_kind in (KIND_HARVEST, KIND_RETURN) and unit.pending_completes_at == now_time:
            effects.append(Effect("sparkle", birth, x, y, presentation_ms))
    next_birth = int(was.next_birth)
    for birth in sorted(after):
        if birth >= next_birth:
            effects.append(Effect("pop", birth, after[birth].cell % assets.width * assets.cell, after[birth].cell // assets.width * assets.cell, presentation_ms))
    slots = len(now.birth)
    playing = tuple(effect for effect in effects if _effect_length(assets, effect.name) > 0)[-slots:]
    return Scene(_living(facing_left, after), playing, _living(last_hit, after), _living(last_strike, after))


def settled_at(assets: AnimationAssets, scene: Scene) -> float:
    ends = [effect.start + _effect_length(assets, effect.name) for effect in scene.effects]
    ends += [start + FLASH_MS for start in scene.last_hit.values()]
    ends += [strike.start + attack.RETURN_MS for strike in scene.last_strike.values()]
    return max(ends, default=float("-inf"))


def _effect_length(assets: AnimationAssets, name: str) -> int:
    return duration(assets.shared.get(name, ()))


def _living[T](memory: Mapping[int, T], after: Mapping[int, Unit]) -> Mapping[int, T]:
    return MappingProxyType({birth: value for birth, value in memory.items() if birth in after})


def _killed(assets: AnimationAssets, unit: Unit, due: list[Unit]) -> bool:
    struck = any(action.pending_kind == KIND_ATTACK and unit.cell in attack.struck_cells(action, assets) for action in due)
    return struck or (assets.is_resource[unit.unit_type] and any(action.pending_kind == KIND_HARVEST and _harvested_cell(action, assets.width) == unit.cell for action in due))


def _harvested_cell(action: Unit, width: int) -> int:
    dx, dy = DIRECTION_OFFSETS[action.pending_direction]
    return action.cell + dx + dy * width
