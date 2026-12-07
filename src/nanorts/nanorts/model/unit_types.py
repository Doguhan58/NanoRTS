import dataclasses
import functools
import hashlib
import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts.nanorts.model.errors import ModelError
from nanorts.nanorts.model.vocabulary import UnitTypeTableVersion


@dataclasses.dataclass(frozen=True)
class UnitType:
    name: str
    cost: int = 1
    hit_points: int = 1
    produce_time: int = 10
    move_time: int = 10
    attack_time: int = 10
    harvest_time: int = 10
    attack_range: int = 1
    attack_damage: int = 1
    harvest_amount: int = 1
    sight_radius: int = 4
    is_resource: bool = False
    is_stockpile: bool = False
    can_harvest: bool = False
    can_move: bool = True
    can_attack: bool = True
    produced_by: tuple[str, ...] = ()
    attack_pattern: tuple[tuple[int, int], ...] = ()
    splashes: bool = False
    damage_against: tuple[tuple[str, int], ...] = ()
    keeps_player_alive: bool = True
    attackable_by_owner: bool = False
    build_radius: int = 0
    built_near: tuple[str, ...] = ()
    not_next_to_enemy: tuple[str, ...] = ()


_NON_SCALAR_FIELDS: Final[tuple[str, ...]] = (
    "name",
    "produced_by",
    "attack_pattern",
    "damage_against",
    "built_near",
    "not_next_to_enemy",
)

_ATTRIBUTES: Final = tuple(
    field
    for field in dataclasses.fields(UnitType)
    if field.name not in _NON_SCALAR_FIELDS
)

_DTYPES: Final[Mapping[Any, Any]] = MappingProxyType({int: jnp.int32, bool: jnp.bool_})

_EXTENSION_FIELDS: Final[tuple[str, ...]] = (
    "attack_pattern",
    "splashes",
    "damage_against",
    "keeps_player_alive",
    "attackable_by_owner",
    "build_radius",
    "built_near",
    "not_next_to_enemy",
)

_EXTENSION_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        field.name: field.default
        for field in dataclasses.fields(UnitType)
        if field.name in _EXTENSION_FIELDS
    }
)

_EXTENSION_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"unit_{name}" for name in _EXTENSION_FIELDS
)


class TableRules(NamedTuple):
    aims: bool
    splash: bool
    typed_damage: bool
    owner_attack: bool
    survival: bool
    placement: bool


_RESOURCE: Final = UnitType(
    "Resource", sight_radius=0, is_resource=True, can_move=False, can_attack=False
)
_BASE: Final = UnitType(
    "Base",
    cost=10,
    hit_points=10,
    produce_time=250,
    sight_radius=5,
    is_stockpile=True,
    can_move=False,
    can_attack=False,
    produced_by=("Worker",),
)
_BARRACKS: Final = UnitType(
    "Barracks",
    cost=5,
    hit_points=4,
    produce_time=200,
    sight_radius=3,
    can_move=False,
    can_attack=False,
    produced_by=("Worker",),
)
_WORKER: Final = UnitType(
    "Worker",
    produce_time=50,
    attack_time=5,
    harvest_time=20,
    sight_radius=3,
    can_harvest=True,
    produced_by=("Base",),
)
_LIGHT: Final = UnitType(
    "Light",
    cost=2,
    hit_points=4,
    produce_time=80,
    move_time=8,
    attack_time=5,
    attack_damage=2,
    sight_radius=2,
    produced_by=("Barracks",),
)
_HEAVY: Final = UnitType(
    "Heavy",
    cost=2,
    hit_points=4,
    produce_time=120,
    move_time=12,
    attack_time=5,
    attack_damage=4,
    sight_radius=2,
    produced_by=("Barracks",),
)
_RANGED: Final = UnitType(
    "Ranged",
    cost=2,
    produce_time=100,
    attack_time=5,
    attack_range=3,
    sight_radius=3,
    produced_by=("Barracks",),
)

_ORDER: Final[tuple[UnitType, ...]] = (
    _RESOURCE,
    _BASE,
    _BARRACKS,
    _WORKER,
    _LIGHT,
    _HEAVY,
    _RANGED,
)

TYPE_RESOURCE: Final[int] = _ORDER.index(_RESOURCE)
TYPE_BASE: Final[int] = _ORDER.index(_BASE)
TYPE_BARRACKS: Final[int] = _ORDER.index(_BARRACKS)
TYPE_WORKER: Final[int] = _ORDER.index(_WORKER)
TYPE_LIGHT: Final[int] = _ORDER.index(_LIGHT)
TYPE_HEAVY: Final[int] = _ORDER.index(_HEAVY)
TYPE_RANGED: Final[int] = _ORDER.index(_RANGED)

TYPE_NAMES: Final[tuple[str, ...]] = tuple(unit.name for unit in _ORDER)

_FINETUNED_ORDER: Final[tuple[UnitType, ...]] = (
    _RESOURCE,
    dataclasses.replace(_BASE, produce_time=200),
    dataclasses.replace(_BARRACKS, produce_time=100),
    _WORKER,
    _LIGHT,
    dataclasses.replace(_HEAVY, cost=3, hit_points=8, move_time=10),
    _RANGED,
)

_AGAINST_BARRICADE: Final[tuple[tuple[str, int], ...]] = (("Barricade", 1),)

_BARRICADE: Final = UnitType(
    "Barricade",
    hit_points=3,
    produce_time=30,
    sight_radius=0,
    can_move=False,
    can_attack=False,
    produced_by=("Worker",),
    keeps_player_alive=False,
    attackable_by_owner=True,
    build_radius=3,
    built_near=("Base", "Barracks"),
    not_next_to_enemy=("Base", "Barracks"),
)
_SIEGE: Final = UnitType(
    "Siege",
    cost=3,
    hit_points=2,
    produce_time=120,
    move_time=20,
    attack_range=3,
    attack_damage=0,
    sight_radius=3,
    produced_by=("Barracks",),
    attack_pattern=((0, -3), (3, 0), (0, 3), (-3, 0)),
    splashes=True,
    damage_against=(("Base", 3), ("Barracks", 4), ("Barricade", 3)),
)

_BARRICADE_SIEGE_ORDER: Final[tuple[UnitType, ...]] = (
    *(
        dataclasses.replace(unit, damage_against=_AGAINST_BARRICADE)
        if unit.can_attack
        else unit
        for unit in _FINETUNED_ORDER
    ),
    _BARRICADE,
    _SIEGE,
)

TYPE_BARRICADE: Final[int] = _BARRICADE_SIEGE_ORDER.index(_BARRICADE)
TYPE_SIEGE: Final[int] = _BARRICADE_SIEGE_ORDER.index(_SIEGE)


TABLES: Final[Mapping[UnitTypeTableVersion, tuple[UnitType, ...]]] = MappingProxyType(
    {
        UnitTypeTableVersion.ORIGINAL: _ORDER,
        UnitTypeTableVersion.ORIGINAL_FINETUNED: _FINETUNED_ORDER,
        UnitTypeTableVersion.BARRICADE_SIEGE: _BARRICADE_SIEGE_ORDER,
    }
)


@functools.cache
def host_arrays(table: tuple[UnitType, ...]) -> Mapping[str, np.ndarray]:
    names = [unit.name for unit in table]
    if shared := _repeated(names):
        raise ModelError(f"the table declares {shared} more than once")
    _check_references(table, set(names))
    _check_attack_patterns(table)
    _check_placement(table)
    _check_splash(table)
    columns = {
        f"unit_{field.name}": np.asarray(
            [getattr(unit, field.name) for unit in table], _DTYPES[field.type]
        )
        for field in _ATTRIBUTES
    }
    columns["unit_produces"] = np.asarray(
        [
            [producer.name in produced.produced_by for produced in table]
            for producer in table
        ],
        jnp.bool_,
    )
    columns["unit_attack_pattern"] = _attack_pattern(table)
    columns["unit_damage_against"] = _damage_against(table, names)
    columns["unit_built_near"] = _named_types(table, "built_near")
    columns["unit_not_next_to_enemy"] = _named_types(table, "not_next_to_enemy")
    for column in columns.values():
        column.flags.writeable = False
    return MappingProxyType(columns)


def _check_references(table: tuple[UnitType, ...], names: set[str]) -> None:
    for field, referenced in (
        ("produced_by", [unit.produced_by for unit in table]),
        ("damage_against", [_damage_targets(unit) for unit in table]),
        ("built_near", [unit.built_near for unit in table]),
        ("not_next_to_enemy", [unit.not_next_to_enemy for unit in table]),
    ):
        if unknown := sorted({name for row in referenced for name in row} - names):
            raise ModelError(f"{field} names {unknown}, which the table does not hold")
    for unit in table:
        if repeated := _repeated(_damage_targets(unit)):
            raise ModelError(
                f"{unit.name}'s damage_against names {repeated} more than once"
            )


def _repeated(names: Sequence[str]) -> list[str]:
    return sorted({name for name in names if names.count(name) > 1})


def _damage_targets(unit: UnitType) -> tuple[str, ...]:
    return tuple(name for name, _ in unit.damage_against)


def _check_attack_patterns(table: tuple[UnitType, ...]) -> None:
    for unit in table:
        for dx, dy in unit.attack_pattern:
            if max(abs(dx), abs(dy)) > unit.attack_range:
                raise ModelError(
                    f"{unit.name}'s attack_pattern aims at ({dx}, {dy}), outside "
                    f"the window of its attack_range {unit.attack_range}"
                )


def _check_placement(table: tuple[UnitType, ...]) -> None:
    for unit in table:
        zoned = unit.build_radius > 0
        if (
            unit.build_radius < 0
            or bool(unit.built_near) != zoned
            or (bool(unit.not_next_to_enemy) and not zoned)
        ):
            raise ModelError(
                f"{unit.name} declares build_radius {unit.build_radius}, built_near "
                f"{list(unit.built_near)} and not_next_to_enemy "
                f"{list(unit.not_next_to_enemy)}: a placement rule is a positive "
                "radius around the built_near types, which not_next_to_enemy "
                "only narrows"
            )
    placed = [unit for unit in table if unit.build_radius > 0]
    if len({_placement_rule(unit) for unit in placed}) > 1:
        raise ModelError(
            f"the placed types {[unit.name for unit in placed]} declare different "
            "placement rules, and a table holds at most one"
        )


def _check_splash(table: tuple[UnitType, ...]) -> None:
    splashing = [unit for unit in table if unit.splashes]
    damaged = {_damaged_names(unit, table) for unit in splashing}
    if len(damaged) > 1 or frozenset() in damaged:
        raise ModelError(
            f"the splashing types {[unit.name for unit in splashing]} damage "
            f"{sorted(sorted(names) for names in damaged)}: a table holds one "
            "non-empty set of splash targets"
        )


def _damaged_names(attacker: UnitType, table: tuple[UnitType, ...]) -> frozenset[str]:
    names = [unit.name for unit in table]
    return frozenset(
        name
        for name, damage in zip(names, _damage_row(attacker, names), strict=True)
        if damage > 0
    )


def _placement_rule(unit: UnitType) -> tuple[int, frozenset[str], frozenset[str]]:
    return (
        unit.build_radius,
        frozenset(unit.built_near),
        frozenset(unit.not_next_to_enemy),
    )


def _attack_pattern(table: tuple[UnitType, ...]) -> np.ndarray:
    radius = max(unit.attack_range for unit in table)
    window = [
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    ]
    return np.asarray(
        [
            [
                (dx, dy) in unit.attack_pattern
                if unit.attack_pattern
                else dx * dx + dy * dy <= unit.attack_range * unit.attack_range
                for dx, dy in window
            ]
            for unit in table
        ],
        jnp.bool_,
    )


def _damage_against(table: tuple[UnitType, ...], names: list[str]) -> np.ndarray:
    return np.asarray([_damage_row(attacker, names) for attacker in table], jnp.int32)


def _damage_row(attacker: UnitType, names: list[str]) -> list[int]:
    overrides = dict(attacker.damage_against)
    return [overrides.get(name, attacker.attack_damage) for name in names]


def _named_types(table: tuple[UnitType, ...], field: str) -> np.ndarray:
    return np.asarray(
        [[anchor.name in getattr(unit, field) for anchor in table] for unit in table],
        jnp.bool_,
    )


@functools.cache
def _columns_at_default(table: tuple[UnitType, ...]) -> frozenset[str]:
    columns = host_arrays(table)
    defaults = host_arrays(
        tuple(dataclasses.replace(unit, **_EXTENSION_DEFAULTS) for unit in table)
    )
    return frozenset(
        name
        for name in _EXTENSION_COLUMNS
        if np.array_equal(columns[name], defaults[name])
    )


@functools.cache
def table_rules(table: tuple[UnitType, ...]) -> TableRules:
    used = set(_EXTENSION_COLUMNS) - _columns_at_default(table)
    return TableRules(
        aims="unit_attack_pattern" in used,
        splash="unit_splashes" in used,
        typed_damage="unit_damage_against" in used,
        owner_attack="unit_attackable_by_owner" in used,
        survival="unit_keeps_player_alive" in used,
        placement="unit_build_radius" in used,
    )


def type_arrays(table: tuple[UnitType, ...]) -> dict[str, Array]:
    return {name: jnp.asarray(array) for name, array in host_arrays(table).items()}


def content_hash(table: tuple[UnitType, ...]) -> str:
    omitted = _columns_at_default(table)
    payload = {
        name: array.tolist()
        for name, array in host_arrays(table).items()
        if name not in omitted
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
