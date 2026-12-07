from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, NamedTuple

import imageio.v3 as iio
import numpy as np

from nanorts.nanorts_classic.model import UnitType


class AssetSetError(ValueError): ...


type Colour = tuple[int, int, int]

OWNERS: Final[tuple[str, ...]] = ("neutral", "player0", "player1")

_ANIMATIONS: Final[tuple[str, ...]] = ("idle", "move", "attack", "harvest", "return", "produce")

_SHARED: Final[tuple[str, ...]] = ("puff", "pop", "sparkle", "arrow", "boulder", "splash", "load")

_ART_DIRECTORY: Final[Path] = Path(__file__).resolve().parents[1] / "art"

_SHADE_LISTS: Final[tuple[str, ...]] = ("drawn", *OWNERS)

_VISIBLE_ALPHA: Final[int] = 128

_STATUS_GRID: Final[int] = 16

_CELLS_ACROSS: Final[Mapping[str, int]] = MappingProxyType({"splash": 3})

_SINGLE_FRAME_MS: Final[int] = 500


class Sheet(NamedTuple):
    frames: tuple[np.ndarray, ...]
    durations: tuple[int, ...]
    animations: Mapping[str, tuple[int, ...]]


class AssetSet(NamedTuple):
    name: str
    cell: int
    shades: Mapping[str, tuple[Colour, ...]]
    ground_shadow: Colour | None
    floor: np.ndarray
    wall: np.ndarray
    units: tuple[Sheet, ...]
    shared: Mapping[str, Sheet]


def asset_set_names() -> tuple[str, ...]:
    return tuple(
        sorted(
            folder.name
            for folder in _ART_DIRECTORY.iterdir()
            if (folder / "set.toml").is_file()
        )
    )


def read_asset_set(asset_set: str | os.PathLike[str], unit_types: tuple[UnitType, ...]) -> AssetSet:
    folder = _folder(asset_set)
    shades, ground_shadow = _manifest(folder / "set.toml")
    floor = _terrain(folder, "floor")
    cell = _cell(folder / "floor.png", floor)
    wall = _terrain(folder, "wall")
    _check_cells(folder / "wall.png", (wall,), cell)
    units = tuple(_unit_sheet(folder, _sheet_name(unit), cell) for unit in unit_types)
    shared = {
        name: _shared_sheet(folder, name, cell)
        for name in _SHARED
        if (folder / f"{name}.png").is_file()
    }
    _check_distinct(folder, units, unit_types, shades)
    return AssetSet(
        name=folder.name,
        cell=cell,
        shades=MappingProxyType(shades),
        ground_shadow=ground_shadow,
        floor=floor,
        wall=wall,
        units=units,
        shared=MappingProxyType(shared),
    )


def visible(frame: np.ndarray) -> np.ndarray:
    return frame[..., 3] >= _VISIBLE_ALPHA


def recoloured(frame: np.ndarray, drawn: tuple[Colour, ...], shades: tuple[Colour, ...]) -> np.ndarray:
    out = frame.copy()
    for old, new in zip(drawn, shades, strict=True):
        out[np.all(frame[..., :3] == old, axis=-1) & visible(frame), :3] = new
    return out


def _sheet_name(unit: UnitType) -> str:
    return unit.name.lower()


def _folder(asset_set: str | os.PathLike[str]) -> Path:
    names = asset_set_names()
    if isinstance(asset_set, str) and asset_set in names:
        return _ART_DIRECTORY / asset_set
    if isinstance(asset_set, str | os.PathLike) and Path(asset_set).is_dir():
        return Path(asset_set)
    raise AssetSetError(
        f"{asset_set!r} is neither a built-in Asset set nor a folder; the "
        f"built-in sets are {', '.join(repr(name) for name in names)}"
    )


def _manifest(path: Path) -> tuple[dict[str, tuple[Colour, ...]], Colour | None]:
    if not path.is_file():
        raise AssetSetError(f"{path} is missing, and an Asset set names its owner shades there")
    try:
        manifest = tomllib.loads(path.read_text(encoding="utf-8"))
        shades = {
            name: tuple(_colour(code) for code in manifest["owner"][name])
            for name in _SHADE_LISTS
        }
        ground_shadow = _colour(manifest["ground_shadow"]) if "ground_shadow" in manifest else None
    except (tomllib.TOMLDecodeError, KeyError, TypeError, ValueError) as error:
        raise AssetSetError(
            f"{path} does not hold the [owner] table of {', '.join(_SHADE_LISTS)} "
            f"as lists of '#rrggbb' shades: {error!r}"
        ) from error
    lengths = {name: len(shade) for name, shade in shades.items()}
    if len(set(lengths.values())) != 1:
        raise AssetSetError(
            f"{path}: the owner lists hold {lengths} shades, and every list must "
            "hold as many"
        )
    return shades, ground_shadow


def _colour(code: str) -> Colour:
    if not (isinstance(code, str) and len(code) == 7 and code[0] == "#"):
        raise ValueError(f"{code!r} is not '#rrggbb'")
    red, green, blue = (int(code[i : i + 2], 16) for i in (1, 3, 5))
    return red, green, blue


def _terrain(folder: Path, name: str) -> np.ndarray:
    path = folder / f"{name}.png"
    if not path.is_file():
        raise AssetSetError(f"{path} is missing, and an Asset set needs floor.png and wall.png")
    frames, _, _ = _sheet(folder, name)
    if len(frames) != 1:
        raise AssetSetError(f"{path} holds {len(frames)} frames, and a terrain tile is one frame")
    if not bool(np.all(visible(frames[0]))):
        raise AssetSetError(
            f"{path} has a pixel that is not opaque, and terrain is the ground "
            "every unit is drawn over"
        )
    return frames[0]


def _cell(path: Path, floor: np.ndarray) -> int:
    height, width = floor.shape[:2]
    if height != width or not height or height % _STATUS_GRID:
        raise AssetSetError(
            f"{path} is {width}x{height} pixels, and the floor sets the set's cell, "
            f"a square whose side is a multiple of {_STATUS_GRID}"
        )
    return height


def _check_cells(path: Path, frames: tuple[np.ndarray, ...], cell: int, cells_across: int = 1) -> None:
    side = cell * cells_across
    for index, frame in enumerate(frames):
        if frame.shape[:2] != (side, side):
            raise AssetSetError(
                f"{path}: frame {index} is {frame.shape[1]}x{frame.shape[0]} pixels, and "
                f"this file's frames are {side}x{side} in a set whose floor is {cell}x{cell}"
            )


def _unit_sheet(folder: Path, name: str, cell: int) -> Sheet:
    path = folder / f"{name}.png"
    if not path.is_file():
        raise AssetSetError(
            f"{path} is missing, and every unit type of the table in play needs "
            "a sheet with idle"
        )
    frames, durations, tags = _sheet(folder, name)
    _check_cells(path, frames, cell)
    data = folder / f"{name}.json"
    animations = _animations(data, tags, len(frames))
    if "idle" not in animations:
        raise AssetSetError(
            f"{data} has no idle tag, and idle is the one animation a unit type needs"
        )
    return Sheet(frames, durations, MappingProxyType(animations))


def _shared_sheet(folder: Path, name: str, cell: int) -> Sheet:
    frames, durations, _ = _sheet(folder, name)
    _check_cells(folder / f"{name}.png", frames, cell, _CELLS_ACROSS.get(name, 1))
    return Sheet(frames, durations, MappingProxyType({}))


def _animations(path: Path, tags: tuple[tuple[str, tuple[int, ...]], ...], frame_count: int) -> dict[str, tuple[int, ...]]:
    if not tags:
        return {"idle": tuple(range(frame_count))}
    for name, _ in tags:
        if name not in _ANIMATIONS:
            raise AssetSetError(
                f"{path} has the tag {name!r}, and a unit's tags are "
                f"{', '.join(_ANIMATIONS)}"
            )
    return dict(tags)


def _sheet(folder: Path, name: str) -> tuple[tuple[np.ndarray, ...], tuple[int, ...], tuple[tuple[str, tuple[int, ...]], ...]]:
    image = np.asarray(iio.imread(folder / f"{name}.png", mode="RGBA"))
    path = folder / f"{name}.json"
    if not path.is_file():
        return (image,), (_SINGLE_FRAME_MS,), ()
    try:
        return _sheet_data(path, image)
    except AssetSetError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise AssetSetError(
            f"{path} is not the data of an Aseprite sprite sheet: {error!r}"
        ) from error


def _sheet_data(path: Path, image: np.ndarray) -> tuple[tuple[np.ndarray, ...], tuple[int, ...], tuple[tuple[str, tuple[int, ...]], ...]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["frames"]
    records = list(records.values()) if isinstance(records, Mapping) else list(records)
    frames = tuple(_placed(path, image, record) for record in records)
    durations = tuple(int(record["duration"]) for record in records)
    tags = tuple(
        (tag["name"], _play_order(tag, len(frames)))
        for tag in data["meta"].get("frameTags", [])
    )
    return frames, durations, tags


def _play_order(tag: Mapping[str, Any], frame_count: int) -> tuple[int, ...]:
    if not 0 <= tag["from"] <= tag["to"] < frame_count:
        raise IndexError(
            f"the tag {tag['name']!r} spans frames {tag['from']} to {tag['to']} "
            f"of {frame_count}"
        )
    order = list(range(tag["from"], tag["to"] + 1))
    direction = tag.get("direction", "forward")
    if direction in ("reverse", "pingpong_reverse"):
        order.reverse()
    if direction.startswith("pingpong"):
        order += order[-2:0:-1]
    return tuple(order)


def _placed(path: Path, image: np.ndarray, record: Mapping[str, Any]) -> np.ndarray:
    if record.get("rotated"):
        raise AssetSetError(
            f"{path}: the frame {record.get('filename')!r} is rotated, and a "
            "sheet's frames must not be"
        )
    box, inside, whole = record["frame"], record["spriteSourceSize"], record["sourceSize"]
    canvas = np.zeros((whole["h"], whole["w"], 4), np.uint8)
    canvas[
        inside["y"] : inside["y"] + box["h"], inside["x"] : inside["x"] + box["w"]
    ] = image[box["y"] : box["y"] + box["h"], box["x"] : box["x"] + box["w"]]
    return canvas


def _check_distinct(folder: Path, units: tuple[Sheet, ...], unit_types: tuple[UnitType, ...], shades: Mapping[str, tuple[Colour, ...]]) -> None:
    seen: dict[bytes, str] = {}
    for unit, sheet in zip(unit_types, units, strict=True):
        name = _sheet_name(unit)
        first = sheet.frames[sheet.animations["idle"][0]]
        pictures = [
            _fingerprint(recoloured(first, shades["drawn"], shades[owner]))
            for owner in OWNERS
        ]
        if not unit.is_resource and pictures[1] == pictures[2]:
            raise AssetSetError(
                f"{folder / f'{name}.png'}: player0 and player1 draw the same first idle frame, "
                "and a unit's owner must show; give it pixels of the drawn shades"
            )
        for picture in pictures:
            other = seen.setdefault(picture, name)
            if other != name:
                raise AssetSetError(
                    f"{folder / f'{other}.png'} and {folder / f'{name}.png'} draw the same "
                    "first idle frame, and each unit type must look different"
                )


def _fingerprint(frame: np.ndarray) -> bytes:
    shown = visible(frame)
    return np.where(shown[..., None], frame[..., :3], 0).tobytes() + shown.tobytes()
