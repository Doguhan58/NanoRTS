from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from nanorts.nanorts_classic.animation.asset_set import (
    OWNERS,
    AssetSet,
    Colour,
    Sheet,
    read_asset_set,
    recoloured,
    visible,
)
from nanorts.nanorts_classic.animation.attack import shown_attacks
from nanorts.nanorts_classic.model import GameConfig

if TYPE_CHECKING:
    import pygame

_WHITE: Final[Colour] = (255, 255, 255)

_SWAPPED_OWNERS: Final[tuple[str, ...]] = ("neutral", "player1", "player0")


class SpriteFrame(NamedTuple):
    right: pygame.Surface
    left: pygame.Surface
    white_right: pygame.Surface
    white_left: pygame.Surface
    duration: int


class Silhouette(NamedTuple):
    right: pygame.Surface
    left: pygame.Surface
    top: int
    bottom: int


@dataclasses.dataclass(frozen=True, eq=False)
class AnimationAssets:
    cell: int
    width: int
    height: int
    terrain: pygame.Surface
    animations: tuple[tuple[Mapping[str, tuple[SpriteFrame, ...]], ...], ...]
    silhouettes: tuple[tuple[Silhouette, ...], ...]
    shared: Mapping[str, tuple[SpriteFrame, ...]]
    max_hit_points: tuple[int, ...]
    is_resource: tuple[bool, ...]
    largest_stack: int
    attacks: tuple[str, ...]


def prepare_assets(game: GameConfig, asset_set: str | os.PathLike[str] = "medieval", swap_owner_colours: bool = False) -> AnimationAssets:
    loaded = read_asset_set(asset_set, game.unit_types)
    owners = _SWAPPED_OWNERS if swap_owner_colours else OWNERS
    owner_shades = tuple(loaded.shades[owner] for owner in owners)
    walls = np.asarray(game.terrain).reshape(game.bucket.height, game.bucket.width)
    return AnimationAssets(
        cell=loaded.cell,
        width=game.bucket.width,
        height=game.bucket.height,
        terrain=_terrain(loaded, walls),
        animations=tuple(
            tuple(_animations(sheet, loaded.shades["drawn"], shades) for shades in owner_shades)
            for sheet in loaded.units
        ),
        silhouettes=tuple(
            tuple(_silhouette(sheet, shades, loaded.ground_shadow) for shades in owner_shades)
            for sheet in loaded.units
        ),
        shared=MappingProxyType(
            {name: _sprite_frames(sheet.frames, sheet.durations) for name, sheet in loaded.shared.items()}
        ),
        max_hit_points=tuple(unit.hit_points for unit in game.unit_types),
        is_resource=tuple(unit.is_resource for unit in game.unit_types),
        largest_stack=_largest_stack(game),
        attacks=shown_attacks(game.unit_types),
    )


def _terrain(loaded: AssetSet, walls: np.ndarray) -> pygame.Surface:
    import pygame

    cell = loaded.cell
    height, width = walls.shape
    terrain = pygame.Surface((width * cell, height * cell))
    floor, wall = _surface(loaded.floor), _surface(loaded.wall)
    for y in range(height):
        for x in range(width):
            terrain.blit(wall if walls[y, x] else floor, (x * cell, y * cell))
    return terrain


def _animations(sheet: Sheet, drawn: tuple[Colour, ...], shades: tuple[Colour, ...]) -> Mapping[str, tuple[SpriteFrame, ...]]:
    frames = _sprite_frames(tuple(recoloured(frame, drawn, shades) for frame in sheet.frames), sheet.durations)
    return MappingProxyType(
        {name: tuple(frames[index] for index in order) for name, order in sheet.animations.items()}
    )


def _sprite_frames(frames: tuple[np.ndarray, ...], durations: tuple[int, ...]) -> tuple[SpriteFrame, ...]:
    return tuple(_sprite_frame(frame, duration) for frame, duration in zip(frames, durations, strict=True))


def _sprite_frame(frame: np.ndarray, duration: int) -> SpriteFrame:
    return SpriteFrame(*_facings(frame), *_facings(_filled(frame, _WHITE)), duration)


def _silhouette(sheet: Sheet, shades: tuple[Colour, ...], ground_shadow: Colour | None) -> Silhouette:
    first = sheet.frames[sheet.animations["idle"][0]]
    dark = _filled(first, shades[0])
    if ground_shadow is not None:
        dark[np.all(first[..., :3] == ground_shadow, axis=-1), 3] = 0
    return Silhouette(*_facings(dark), *_rows_covered(dark))


def _filled(frame: np.ndarray, colour: Colour) -> np.ndarray:
    out = frame.copy()
    out[visible(frame), :3] = colour
    return out


def _rows_covered(frame: np.ndarray) -> tuple[int, int]:
    rows = np.flatnonzero(visible(frame).any(axis=1))
    if not rows.size:
        return len(frame), len(frame) - 1
    return int(rows[0]), int(rows[-1])


def _facings(frame: np.ndarray) -> tuple[pygame.Surface, pygame.Surface]:
    return _surface(frame), _surface(frame[:, ::-1])


def _surface(frame: np.ndarray) -> pygame.Surface:
    import pygame

    solid = frame.copy()
    solid[..., 3] = np.where(visible(frame), 255, 0)
    return pygame.image.frombytes(solid.tobytes(), (frame.shape[1], frame.shape[0]), "RGBA")


def _largest_stack(game: GameConfig) -> int:
    start = game.initial_state
    unit_type = np.clip(np.asarray(start.unit_type), 0, None)
    resource = np.asarray([unit.is_resource for unit in game.unit_types])[unit_type]
    stacks = np.asarray(start.carried_resources)[(np.asarray(start.birth) >= 0) & resource]
    return int(stacks.max(initial=0))
