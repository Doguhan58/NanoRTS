from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from nanorts.nanorts_classic.animation.asset_set import Colour
from nanorts.nanorts_classic.animation.assets import AnimationAssets
from nanorts.nanorts_classic.animation.snapshot import Snapshot, units
from nanorts.nanorts_classic.animation.status import status_pixel
from nanorts.nanorts_classic.model import KIND_ABSENT

if TYPE_CHECKING:
    import pygame

_SELECTION: Final[Colour] = (255, 236, 120)

_ORDER: Final[Colour] = (140, 200, 255)

_PLATE: Final[Colour] = (0x1D, 0x18, 0x26)

_STATUS_PIXELS_PER_CELL: Final[int] = 16

_BRACKET: Final[tuple[tuple[int, int], ...]] = ((0, 0), (1, 0), (0, 1), (0, 2))

_ARROW: Final[tuple[tuple[int, int], ...]] = ((0, 3), (1, 2), (2, 1))

_DIGITS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "0": ("111", "101", "101", "101", "111"),
        "1": ("010", "110", "010", "010", "111"),
        "2": ("111", "001", "111", "100", "111"),
        "3": ("111", "001", "111", "001", "111"),
        "4": ("101", "101", "111", "001", "001"),
        "5": ("111", "100", "111", "001", "111"),
        "6": ("111", "100", "111", "101", "111"),
        "7": ("111", "001", "001", "001", "001"),
        "8": ("111", "101", "111", "101", "111"),
        "9": ("111", "101", "111", "001", "111"),
    }
)

_DIGIT_ADVANCE: Final[int] = 4

_DIGITS_TOP: Final[int] = 3

_DIGIT_ROWS: Final[int] = len(_DIGITS["0"])

_DIGIT_PIXELS_PER_STATUS_PIXEL: Final[int] = 2


@dataclasses.dataclass(frozen=True)
class Marks:
    selected: int | None = None
    orders: Mapping[int, tuple[int, int]] = dataclasses.field(default_factory=lambda: MappingProxyType({}))


def draw_marks(canvas: pygame.Surface, assets: AnimationAssets, marks: Marks, places: Mapping[int, tuple[int, int]], now: Snapshot) -> None:
    standing = units(now)
    pixel = status_pixel(assets)
    for birth in sorted(marks.orders):
        if birth in places and birth in standing:
            side = _side(standing[birth].cell, marks.orders[birth], assets.width)
            if side is not None:
                _paint(canvas, places[birth], pixel, _arrow(side), _ORDER)
    if marks.selected in places:
        _paint(canvas, places[marks.selected], pixel, _brackets(), _SELECTION)


def draw_cycles_left(canvas: pygame.Surface, assets: AnimationAssets, marks: Marks, places: Mapping[int, tuple[int, int]], now: Snapshot, zoom: int) -> None:
    unit = units(now).get(marks.selected)
    if marks.selected not in places or unit is None or unit.pending_kind == KIND_ABSENT:
        return
    pixel = max(status_pixel(assets) * zoom // _DIGIT_PIXELS_PER_STATUS_PIXEL, 1)
    x, y = places[marks.selected]
    corner = (x + assets.cell) * zoom - _STATUS_PIXELS_PER_CELL * pixel, y * zoom
    _draw_number(canvas, corner, pixel, str(max(unit.pending_completes_at - int(now.time), 0)))


def _side(cell: int, target: tuple[int, int], width: int) -> tuple[int, int] | None:
    across, down = target[0] - cell % width, target[1] - cell // width
    if not across and not down:
        return None
    if abs(across) >= abs(down):
        return (1 if across > 0 else -1), 0
    return 0, (1 if down > 0 else -1)


def _brackets() -> Iterator[tuple[int, int]]:
    last = _STATUS_PIXELS_PER_CELL - 1
    for corner_x, step_x in ((0, 1), (last, -1)):
        for corner_y, step_y in ((0, 1), (last, -1)):
            for along_x, along_y in _BRACKET:
                yield corner_x + step_x * along_x, corner_y + step_y * along_y


def _arrow(side: tuple[int, int]) -> Iterator[tuple[int, int]]:
    step_x, step_y = side
    for beyond, half in _ARROW:
        along = _STATUS_PIXELS_PER_CELL - 1 + beyond if step_x + step_y > 0 else -beyond
        for across in range(_STATUS_PIXELS_PER_CELL // 2 - half, _STATUS_PIXELS_PER_CELL // 2 + half):
            yield (along, across) if step_x else (across, along)


def _draw_number(canvas: pygame.Surface, corner: tuple[int, int], pixel: int, text: str) -> None:
    right = _STATUS_PIXELS_PER_CELL - 2
    first = right + 1 - _DIGIT_ADVANCE * len(text)
    plate = ((x, y) for y in range(_DIGITS_TOP - 1, _DIGITS_TOP + _DIGIT_ROWS + 1) for x in range(first - 1, right + 1))
    _paint(canvas, corner, pixel, plate, _PLATE)
    lit = (
        (first + _DIGIT_ADVANCE * index + x, _DIGITS_TOP + y)
        for index, digit in enumerate(text)
        for y, row in enumerate(_DIGITS[digit])
        for x, bit in enumerate(row)
        if bit == "1"
    )
    _paint(canvas, corner, pixel, lit, _SELECTION)


def _paint(canvas: pygame.Surface, place: tuple[int, int], pixel: int, pixels: Iterator[tuple[int, int]], colour: Colour) -> None:
    x, y = place
    for across, down in pixels:
        canvas.fill(colour, (x + across * pixel, y + down * pixel, pixel, pixel))
