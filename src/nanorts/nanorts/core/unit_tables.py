from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Final

import numpy as np

from nanorts.nanorts.model import GameConfig, UnitType, host_arrays, table_rules

UNIT_TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "unit_can_move",
    "unit_can_harvest",
    "unit_is_resource",
    "unit_is_stockpile",
    "unit_can_attack",
    "unit_attack_range",
    "unit_cost",
)

TIMING_COLUMNS: Final[tuple[str, ...]] = (
    "unit_move_time",
    "unit_harvest_time",
    "unit_attack_time",
    "unit_produce_time",
    "unit_hit_points",
    "unit_attack_damage",
    "unit_harvest_amount",
)

_WINDOW_OFFSETS: Final = 64

_BUILD_RADIUS: Final = 127

_PATTERN_WORDS: Final = 2

_AREA: Final = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def unit_table(game: GameConfig) -> np.ndarray:
    columns = host_arrays(game.unit_types)
    return np.concatenate(
        [
            np.stack(
                [columns[name].astype(np.int32) for name in UNIT_TABLE_COLUMNS],
                axis=-1,
            ),
            columns["unit_produces"].astype(np.int32),
        ],
        axis=-1,
    )


def unit_timings(game: GameConfig) -> np.ndarray:
    columns = host_arrays(game.unit_types)
    return np.stack(
        [columns[name].astype(np.int32) for name in TIMING_COLUMNS], axis=-1
    )


def extended(game: GameConfig) -> bool:
    return any(table_rules(game.unit_types))


def encodes_extension(game: GameConfig) -> bool:
    columns = host_arrays(game.unit_types)
    return (
        columns["unit_attack_pattern"].shape[1] <= _WINDOW_OFFSETS
        and int(columns["unit_build_radius"].max()) <= _BUILD_RADIUS
    )


def extension_row(game: GameConfig) -> np.ndarray:
    return _extension_row(game.unit_types, game.bucket.max_attack_range)


@functools.cache
def _extension_row(table: tuple[UnitType, ...], window_radius: int) -> np.ndarray:
    columns = host_arrays(table)
    row = np.concatenate(
        [
            np.asarray([window_radius], np.int32),
            columns["unit_damage_against"].astype(np.int32).reshape(-1),
            _type_flags(columns),
            _pattern_words(columns["unit_attack_pattern"]).reshape(-1),
            _packed_offsets(columns),
        ]
    )
    row.flags.writeable = False
    return row


def _type_flags(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    types = columns["unit_splashes"].shape[0]
    splashing = np.flatnonzero(columns["unit_splashes"])
    placed = np.flatnonzero(columns["unit_build_radius"] > 0)
    no_type = np.zeros(types, np.bool_)
    flags = (
        columns["unit_keeps_player_alive"],
        columns["unit_attackable_by_owner"],
        columns["unit_splashes"],
        columns["unit_damage_against"][splashing[0]] > 0 if splashing.size else no_type,
        columns["unit_build_radius"] > 0,
        columns["unit_built_near"][placed[0]] if placed.size else no_type,
        columns["unit_not_next_to_enemy"][placed[0]] if placed.size else no_type,
    )
    return sum(flag.astype(np.int32) << bit for bit, flag in enumerate(flags))


def _pattern_words(pattern: np.ndarray) -> np.ndarray:
    types = pattern.shape[0]
    bits = np.zeros((types, 32 * _PATTERN_WORDS), np.uint64)
    bits[:, : pattern.shape[1]] = pattern
    words = bits.reshape(types, _PATTERN_WORDS, 32) << np.arange(32, dtype=np.uint64)
    return words.sum(axis=-1).astype(np.uint32).view(np.int32)


def _packed_offsets(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    placed = np.flatnonzero(columns["unit_build_radius"] > 0)
    radius = int(columns["unit_build_radius"][placed[0]]) if placed.size else -1
    disc = [
        (dx, dy, abs(dx) + abs(dy) == 1)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]
    offsets = [(dx, dy, True) for dx, dy in _AREA] + disc
    return np.asarray(
        [(dx & 0xFF) | (dy & 0xFF) << 8 | near << 16 for dx, dy, near in offsets],
        np.int32,
    )
