from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from nanorts.nanorts_classic.animation.asset_set import Colour
from nanorts.nanorts_classic.model import DIRECTION_OFFSETS, KIND_PRODUCE

if TYPE_CHECKING:
    import pygame

    from nanorts.nanorts_classic.animation.assets import AnimationAssets
    from nanorts.nanorts_classic.animation.frame import Shown

_STATUS_PIXELS_PER_CELL: Final[int] = 16

_BAR_LENGTH: Final[int] = 10

_DARK: Final[Colour] = (0x1D, 0x18, 0x26)

_GREEN: Final[Colour] = (0x6F, 0xD1, 0x4A)

_YELLOW: Final[Colour] = (0xF0, 0xC6, 0x4A)

_RED: Final[Colour] = (0xE5, 0x43, 0x2F)

_GOLD: Final[Colour] = (0xF0, 0xC6, 0x4A)

_CREAM: Final[Colour] = (0xE6, 0xCF, 0x8C)

_ROUNDING: Final[float] = 1e-9


def status_pixel(assets: AnimationAssets) -> int:
    return assets.cell // _STATUS_PIXELS_PER_CELL


def reserved_corner(item: Shown, assets: AnimationAssets) -> tuple[int, int] | None:
    if item.action is None or item.action.pending_kind != KIND_PRODUCE or item.progress >= 1:
        return None
    dx, dy = DIRECTION_OFFSETS[item.action.pending_direction]
    return (item.action.cell % assets.width + dx) * assets.cell, (item.action.cell // assets.width + dy) * assets.cell


def _lit_pixels(length: int, share: float) -> int:
    if share <= 0:
        return 0
    if share >= 1:
        return length
    return min(length - 1, max(1, math.ceil(length * share - _ROUNDING)))


def draw_status(canvas: pygame.Surface, assets: AnimationAssets, shown: Mapping[int, Shown], places: Mapping[int, tuple[int, int]]) -> None:
    for birth in sorted(shown):
        item, (x, y) = shown[birth], places[birth]
        if assets.is_resource[item.unit.unit_type]:
            _draw_stack(canvas, assets, item, x, y)
            continue
        _draw_hit_points(canvas, assets, item, x, y)
        if item.unit.carried_resources > 0:
            _draw_load(canvas, assets, item, x, y)
        production = reserved_corner(item, assets)
        if production is not None:
            _draw_bar(canvas, assets, *production, _BAR_LENGTH, _lit_pixels(_BAR_LENGTH, item.progress), _CREAM)


def _draw_stack(canvas: pygame.Surface, assets: AnimationAssets, item: Shown, x: int, y: int) -> None:
    lit = _lit_pixels(_BAR_LENGTH, item.unit.carried_resources / max(assets.largest_stack, 1))
    _draw_bar(canvas, assets, x, y, lit, lit, _GOLD, backing=False)


def _draw_hit_points(canvas: pygame.Surface, assets: AnimationAssets, item: Shown, x: int, y: int) -> None:
    share = item.unit.hit_points / assets.max_hit_points[item.unit.unit_type]
    _draw_bar(canvas, assets, x, y, _BAR_LENGTH, _lit_pixels(_BAR_LENGTH, share), _health(share))


def _draw_load(canvas: pygame.Surface, assets: AnimationAssets, item: Shown, x: int, y: int) -> None:
    load = assets.shared.get("load")
    if load is None:
        _draw_bar(canvas, assets, x, y + status_pixel(assets), _BAR_LENGTH, _BAR_LENGTH, _GOLD)
        return
    canvas.blit(load[0].left if item.facing_left else load[0].right, (x, y))


def _health(share: float) -> Colour:
    if share > 0.5:
        return _GREEN
    if share > 0.25:
        return _YELLOW
    return _RED


def _draw_bar(canvas: pygame.Surface, assets: AnimationAssets, x: int, y: int, length: int, lit: int, colour: Colour, backing: bool = True) -> None:
    pixel = status_pixel(assets)
    start = (_STATUS_PIXELS_PER_CELL - length) // 2
    canvas.fill(_DARK, (x + (start - 1) * pixel, y, pixel, pixel))
    canvas.fill(_DARK, (x + (start + length) * pixel, y, pixel, pixel))
    if backing:
        canvas.fill(_DARK, (x + start * pixel, y, length * pixel, pixel))
    if lit:
        canvas.fill(colour, (x + start * pixel, y, lit * pixel, pixel))
