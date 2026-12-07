from __future__ import annotations

from typing import Final

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts import kernels
from nanorts.nanorts import core
from nanorts.nanorts.adapters import factors
from nanorts.nanorts.adapters.jaxmarl.layout import JaxMARLLayout
from nanorts.nanorts.core.legality import kernels_serve, packed_mask_on_device
from nanorts.nanorts.model import (
    ABSENT,
    KIND_ABSENT,
    KIND_NONE,
    PLAYER_COUNT,
    Commands,
    GameConfig,
    Legality,
    ModelError,
    State,
)

NONE_DURATION: Final[int] = 1

_ACTION_DTYPES: Final[tuple[jnp.dtype, ...]] = (
    jnp.dtype(jnp.int32),
    jnp.dtype(jnp.int16),
    jnp.dtype(jnp.int8),
    jnp.dtype(jnp.uint8),
)

AvailActions = dict[str, Array]


def legal_actions(state: State, game: GameConfig, *, layout: JaxMARLLayout) -> AvailActions:
    if layout.mask_form == "packed":
        masks = (
            kernels.dispatch(
                state, game, kernel=packed_mask_on_device, program=_packed_masks
            )
            if kernels_serve(game)
            else _packed_masks(state, game)
        )
    else:
        masks = _masked_rows(state, game)
    return {agent: masks[player] for player, agent in enumerate(layout.agents)}


def legality_actions(legality: Legality, *, layout: JaxMARLLayout) -> AvailActions:
    masks = _rows_of(legality)
    return {agent: masks[player] for player, agent in enumerate(layout.agents)}


def _packed_masks(state: State, game: GameConfig) -> Array:
    return factors.pack(_masked_rows(state, game), factors.widths(game.bucket))


def _masked_rows(state: State, game: GameConfig) -> Array:
    return _rows_of(core.legal_commands(state, game, stored="words"))


def _rows_of(legality: Legality) -> Array:
    concatenated = factors.concatenated(legality)
    available = legality.available
    rows = concatenated & available[..., None]
    idle = jnp.zeros(concatenated.shape[-1:], jnp.bool_).at[KIND_NONE].set(True)
    return rows | (~available[..., None] & idle)


def slot_cells(state: State, game: GameConfig, *, layout: JaxMARLLayout) -> dict[str, Array]:
    bucket = game.bucket
    owned = slice(bucket.neutral_capacity, bucket.entity_capacity)
    cells = (
        state.cell[owned]
        .astype(jnp.int32)
        .reshape(PLAYER_COUNT, bucket.per_player_capacity)
    )
    return {agent: cells[player] for player, agent in enumerate(layout.agents)}


def unpack_mask(mask: Array, *, layout: JaxMARLLayout) -> Array:
    if layout.mask_form == "packed":
        return factors.unpack(mask, layout.action_widths)
    return mask


def decode_actions(actions: dict[str, Array], state: State, game: GameConfig, *, layout: JaxMARLLayout) -> Commands:
    bucket = game.bucket
    rows = _stacked(actions, layout)

    available = core.legal_commands(state, game).available
    owned = slice(bucket.neutral_capacity, bucket.entity_capacity)
    cell = state.cell[owned].reshape(PLAYER_COUNT, bucket.per_player_capacity)

    kind = rows[..., 0]
    direction = factors.direction(kind, rows)
    produced_type = factors.produced_type(kind, rows)
    target_cell = factors.attack_target(kind, rows, cell, bucket)

    def issued(values: Array, empty: int) -> Array:
        return jnp.where(available, values, empty).astype(jnp.int32)

    return Commands(
        kind=issued(kind, KIND_ABSENT),
        direction=issued(direction, ABSENT),
        none_duration=issued(jnp.where(kind == KIND_NONE, NONE_DURATION, 0), 0),
        target_cell=issued(target_cell, ABSENT),
        produced_type=issued(produced_type, ABSENT),
        request_order=jnp.full(available.shape, ABSENT, jnp.int32),
    )


def check_actions(actions: dict[str, Array], *, layout: JaxMARLLayout) -> None:
    if set(actions) != set(layout.agents):
        raise ModelError(
            f"jaxmarl actions are keyed by {sorted(actions)}, expected "
            f"{list(layout.agents)}"
        )
    bound = max(layout.action_widths) - 1
    accepted = [dtype for dtype in _ACTION_DTYPES if jnp.iinfo(dtype).max >= bound]
    for agent in layout.agents:
        array = np.asarray(actions[agent])
        if array.shape != layout.actions_shape:
            raise ModelError(
                f"jaxmarl actions for {agent} have shape {array.shape}, expected "
                f"{layout.actions_shape} - one row per player-local slot, not per "
                "cell and not per environment"
            )
        if array.dtype not in accepted:
            raise ModelError(
                f"jaxmarl actions for {agent} have dtype {array.dtype}, expected one "
                f"of {[dtype.name for dtype in accepted]}"
            )
        factors.refuse_out_of_range(
            array,
            layout.action_factors,
            layout.action_widths,
            subject=f"jaxmarl action factor {{index}} ({{name}}) of {agent}",
            exempt="one this kind does not read and one at a slot holding no unit",
        )


def _stacked(actions: dict[str, Array], layout: JaxMARLLayout) -> Array:
    first, second = (actions[agent] for agent in layout.agents)
    if first is second:
        return jnp.stack([first, second]).astype(jnp.int32)
    first_player = np.arange(PLAYER_COUNT)[:, None] == 0
    columns = [
        jnp.where(first_player, first[..., factor], second[..., factor]).astype(
            jnp.int32
        )
        for factor in range(len(layout.action_widths))
    ]
    return jnp.stack(columns, axis=-1)
