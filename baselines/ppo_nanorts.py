from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from baselines import videos as video_files
from jax import Array
from jax.extend.random import threefry2x32_p

import nanorts
from nanorts import kernels
from nanorts.nanorts import animation, bots
from nanorts.nanorts.adapters import jaxmarl
from nanorts.nanorts.model import ABSENT, UnitTypeTableVersion


def _process_start() -> float:
    try:
        fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        started = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        alive = time.clock_gettime(time.CLOCK_BOOTTIME) - started
    except (OSError, ValueError, IndexError, AttributeError):
        alive = 0.0
    return time.monotonic() - alive


PROCESS_START = _process_start()

EDITION = "NanoRTS"
PACKAGE = "nanorts.nanorts"

SELF_PLAY = "self-play"

FEATURE_MAPS = (
    "hit_points",
    "carried_resources",
    "owner",
    "unit_type",
    "pending_action_kind",
    "terrain",
)

MASK_VALUE = -1e8
DENSE_DECISION_SLOTS = 16_384

WILSON_Z = 1.959964
DTYPES = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}
WANDB_MODES = ("online", "offline", "disabled")
VIDEO_KEYS = tuple(f"video_{name}" for name in video_files.Look._fields)
REMOVED_VIDEO_KEYS = ("video_stride", "video_frame_ms")
OUTCOMES = ("wins", "draws", "losses")
LOSSES = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
GRADIENTS = (
    "grad_norm",
    "actor_grad_norm",
    "critic_grad_norm",
    "clip_scale",
    "actor_below_eps",
)
CRITIC_LAYERS = ("critic_", "value_head")
EXACT_LAYERS = ("value_head", "slot_logits")
HEAD_LAYERS = ("slot_input", "slot_logits")
LOSS_EXACT_LAYERS = (*EXACT_LAYERS, *HEAD_LAYERS)
FIRST_LAYERS = ("actor_0", "critic_0")
SHARED_FIRST_LAYERS = ("shared",)
FOLD_ALIGNMENT = 64
SPARSE_CELLS = 8
SPARSE_COLUMNS = 2048
SPARSE_DEFAULT_CELLS = 64 * 64

_TINY = np.finfo(np.float32).tiny
_COMPARED_SLOTS = 32
_OWNER = FEATURE_MAPS.index("owner")
_TERRAIN = FEATURE_MAPS.index("terrain")
_UNTOUCHED = 2**30


class ConfigError(ValueError): ...


@dataclasses.dataclass(frozen=True, eq=False)
class Widths:
    planes: tuple[int, ...]
    actions: tuple[int, ...]
    small: int
    block: int
    padded: int
    plane_starts: tuple[int, ...]
    starts: np.ndarray
    head: int
    source: np.ndarray
    real: np.ndarray
    floor: np.ndarray
    word: np.ndarray
    shift: np.ndarray
    small_entries: np.ndarray
    attack_entries: np.ndarray
    indexed_slots: int
    cell_shifts: np.ndarray
    cell_masks: np.ndarray
    cell_limits: np.ndarray
    cell_code: np.dtype
    owner_field: int
    owner_swap: int
    fold_width: int
    fold_offsets: np.ndarray
    action_shifts: np.ndarray
    action_masks: np.ndarray
    byte_shifts: np.ndarray

    def __post_init__(self) -> None:
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)


@functools.cache
def derived_widths(types: int, attack_window: int) -> Widths:
    planes = (5, 5, 3, types + 1, 6, 2)
    actions = (6, 4, 4, 4, 4, types, attack_window)
    small = len(actions) - 1
    block = max(actions[:-1])
    starts = np.cumsum((0, *actions[:-1]))
    head = int(starts[-1])
    if head > 32 or attack_window > 64:
        raise ConfigError(
            f"the packed mask holds 32 head bits and 64 attack bits, not {head} "
            f"and {attack_window}"
        )
    factor, entry = np.divmod(np.arange(small * block), block)
    source = np.concatenate(
        [
            np.where(np.asarray(actions)[factor] > entry, starts[factor] + entry, -1),
            head + np.arange(actions[-1]),
        ]
    )
    real = source >= 0
    attack = np.maximum(source - head, 0)
    cell_bits = np.asarray([(width - 1).bit_length() for width in planes], np.int32)
    cell_shifts = np.cumsum(cell_bits, dtype=np.int32) - cell_bits
    cell_masks = (1 << cell_bits) - 1
    action_bits = np.asarray([(width - 1).bit_length() for width in actions], np.uint32)
    action_shifts = np.cumsum(action_bits, dtype=np.uint32) - action_bits
    return Widths(
        planes=planes,
        actions=actions,
        small=small,
        block=block,
        padded=small * block + actions[-1],
        plane_starts=tuple(int(start) for start in np.cumsum((0, *planes[:-1]))),
        starts=starts,
        head=head,
        source=source,
        real=real,
        floor=np.where(real, MASK_VALUE, 2 * MASK_VALUE).astype(np.float32),
        word=np.where(source < head, 0, 1 + attack // 32),
        shift=np.where(source < head, np.maximum(source, 0), attack % 32).astype(
            np.uint32
        ),
        small_entries=np.arange(small * block, dtype=np.uint32).reshape(small, block),
        attack_entries=np.arange(actions[-1], dtype=np.uint32),
        indexed_slots=2**32 // max(small * block, actions[-1]),
        cell_shifts=cell_shifts,
        cell_masks=cell_masks,
        cell_limits=np.asarray(planes, np.int32) - 1,
        cell_code=np.dtype(np.uint16 if cell_bits.sum() <= 16 else np.uint32),
        owner_field=int(cell_masks[_OWNER] << cell_shifts[_OWNER]),
        owner_swap=3 << int(cell_shifts[_OWNER]),
        fold_width=sum(planes[:_TERRAIN]) - _TERRAIN,
        fold_offsets=np.cumsum((0, *planes[: _TERRAIN - 1]), dtype=np.int32)
        - np.arange(_TERRAIN, dtype=np.int32),
        action_shifts=action_shifts,
        action_masks=(np.uint32(1) << action_bits) - np.uint32(1),
        byte_shifts=np.arange(0, action_bits.sum(), 8, dtype=np.uint32),
    )


def layout_widths(layout: jaxmarl.JaxMARLLayout) -> Widths:
    widths = derived_widths(
        int(layout.observation.bound["unit_type"]), int(layout.action_widths[-1])
    )
    if tuple(layout.action_widths) != widths.actions:
        raise ConfigError(
            f"the environment's action widths are {layout.action_widths}, not "
            f"{widths.actions}"
        )
    return widths


@dataclasses.dataclass(frozen=True)
class GroupSpec:
    opponent: str
    share: int

    @property
    def agents(self) -> int:
        return 2 if self.opponent == SELF_PLAY else 1


@dataclasses.dataclass(frozen=True)
class Config:
    run_name: str = ""
    output_dir: str = "runs"

    map: str = "basesWorkers8x8"
    utt: str = "VERSION_ORIGINAL_FINETUNED"
    groups: tuple[GroupSpec, ...] = tuple(
        GroupSpec(opponent, 1)
        for opponent in (
            "randomAI",
            "randomBiasedAI",
            "workerRushAI",
            "lightRushAI",
            SELF_PLAY,
        )
    )
    lanes: int = 4100
    seat: str = "drawn"
    max_cycles: int = 5000
    reward_weights: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    seed: int = 1
    init_params: str = ""

    total_timesteps: int = 1_000_000_000
    num_steps: int = 128
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    adam_eps: float = 1e-5
    gamma: float = 0.999
    gae_lambda: float = 0.99
    update_epochs: int = 4
    num_minibatches: int = 8
    microbatch_rows: int = 8192
    clip_coef: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    hidden: int = 512
    layers: int = 2
    shared_first_layer: bool = False
    head_width: int = 128
    window: int = 3
    slot_limit: int = 16
    chunk_slots: int = 1
    dtype: str = "bfloat16"
    sparse_inputs: bool | None = None

    eval_every: int = 10_000_000
    eval_opponents: tuple[str, ...] = (
        "randomAI",
        "randomBiasedAI",
        "workerRushAI",
        "lightRushAI",
    )
    required_opponents: tuple[str, ...] = ("randomAI", "randomBiasedAI", "workerRushAI")
    eval_seats: tuple[str, ...] = ("player_0", "player_1")
    eval_games: int = 20
    roster_every: int = 5
    stop_at_criterion: bool = False
    videos: bool = True
    video_cycles_per_second: float = 20.0
    video_frames_per_cycle: int = 1
    video_container: str = "gif"
    video_zoom: int = 0
    video_asset_set: str = "medieval"

    wandb_mode: str = "offline"
    wandb_project: str = "nanorts-baselines"
    wandb_entity: str = ""
    wandb_group: str = ""

    @property
    def share_total(self) -> int:
        return sum(group.share for group in self.groups)

    @property
    def group_lanes(self) -> tuple[int, ...]:
        multiple = self.lanes // self.share_total
        return tuple(group.share * multiple for group in self.groups)

    @property
    def rows(self) -> int:
        return sum(
            lanes * group.agents
            for group, lanes in zip(self.groups, self.group_lanes, strict=True)
        )

    @property
    def batch_size(self) -> int:
        return self.rows * self.num_steps

    @property
    def updates(self) -> int:
        return max(1, round(self.total_timesteps / self.batch_size))

    @property
    def eval_period(self) -> int:
        return max(1, self.eval_every // self.batch_size) if self.eval_every else 0

    @property
    def minibatch_rows(self) -> int:
        return self.batch_size // self.num_minibatches

    @property
    def microbatch(self) -> int:
        minibatch, limit = self.minibatch_rows, self.microbatch_rows
        if limit < 1 or minibatch <= limit:
            return minibatch
        return max(rows for rows in range(1, limit + 1) if minibatch % rows == 0)


def load_config(overrides: Sequence[str] = ()) -> Config:
    return override(Config(), overrides)


def override(config: Config, overrides: Sequence[str]) -> Config:
    values: dict[str, Any] = {}
    for item in overrides:
        key, separator, text = item.partition("=")
        if not separator or not key:
            raise ConfigError(f"an override is key=value, not {item!r}")
        values[key] = yaml.safe_load(text)
    return _replaced(config, values)


def _replaced(config: Config, values: Mapping[str, Any]) -> Config:
    removed = sorted(set(values) & set(REMOVED_VIDEO_KEYS))
    if removed:
        raise ConfigError(
            f"removed config keys {removed}: a video shows every cycle of its "
            f"game, and the keys that set it are {list(VIDEO_KEYS)}"
        )
    unknown = sorted(set(values) - {field.name for field in dataclasses.fields(Config)})
    if unknown:
        raise ConfigError(f"unknown config keys {unknown}")
    coerced = {
        name: _coerce(name, getattr(config, name), value)
        for name, value in values.items()
    }
    return _checked(dataclasses.replace(config, **coerced))


def _coerce(name: str, default: Any, value: Any) -> Any:
    if name == "sparse_inputs":
        if value is not None and not isinstance(value, bool):
            raise ConfigError(f"{name}={value!r} is not a bool or null")
        return value
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{name}={value!r} is not a bool")
        return value
    if isinstance(default, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{name}={value!r} is not a number") from None
        if isinstance(default, float):
            return number
        if number != int(number):
            raise ConfigError(f"{name}={value!r} is not an int")
        return int(number)
    if isinstance(default, str):
        return "" if value is None else str(value)
    if name == "groups":
        if not isinstance(value, list | tuple) or not value:
            raise ConfigError(f"groups={value!r} is not a list of groups")
        groups = []
        for group in value:
            if isinstance(group, GroupSpec):
                groups.append(group)
            elif isinstance(group, dict) and set(group) == {"opponent", "share"}:
                share = _coerce("share", 1, group["share"])
                groups.append(GroupSpec(str(group["opponent"]), share))
            else:
                raise ConfigError(f"a group is {{opponent, share}}, not {group!r}")
        return tuple(groups)
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{name}={value!r} is not a list")
    element = default[0] if default else ""
    return tuple(_coerce(name, element, item) for item in value)


def _checked(config: Config) -> Config:
    if config.map not in jaxmarl.scenario_names():
        raise ConfigError(f"map={config.map!r}; one of {jaxmarl.scenario_names()}")
    if config.init_params and not Path(config.init_params).is_file():
        raise ConfigError(f"init_params={config.init_params!r} is no file")
    for group in config.groups:
        if group.opponent != SELF_PLAY and group.opponent not in bots.ROSTER:
            raise ConfigError(f"opponent {group.opponent!r} is not a bot of {EDITION}")
        if group.share < 1:
            raise ConfigError(f"group {group.opponent!r} has share {group.share}")
    positive = (
        "lanes",
        "max_cycles",
        "total_timesteps",
        "num_steps",
        "update_epochs",
        "num_minibatches",
        "hidden",
        "layers",
        "head_width",
        "chunk_slots",
        "eval_games",
        "video_frames_per_cycle",
    )
    for name in positive:
        if getattr(config, name) < 1:
            raise ConfigError(f"{name}={getattr(config, name)} must be positive")
    if not config.video_cycles_per_second > 0:
        raise ConfigError(
            f"video_cycles_per_second={config.video_cycles_per_second} must be positive"
        )
    for name in ("microbatch_rows", "eval_every", "roster_every", "slot_limit", "video_zoom"):
        if getattr(config, name) < 0:
            raise ConfigError(f"{name}={getattr(config, name)} is negative")
    if config.window not in (1, 3, 5, 7):
        raise ConfigError(f"window={config.window}; an odd side of at most 7")
    for name, allowed in (
        ("dtype", tuple(DTYPES)),
        ("utt", tuple(member.value for member in UnitTypeTableVersion)),
        ("seat", bots.SEAT_RULES),
        ("wandb_mode", WANDB_MODES),
        ("video_container", video_files.CONTAINERS),
    ):
        if getattr(config, name) not in allowed:
            raise ConfigError(f"{name}={getattr(config, name)!r}; one of {allowed}")
    frame_ms = video_files.frame_ms(
        config.video_cycles_per_second, config.video_frames_per_cycle
    )
    if config.video_container == "gif" and not video_files.gif_stores(frame_ms):
        raise ConfigError(
            f"video_cycles_per_second={config.video_cycles_per_second} with "
            f"video_frames_per_cycle={config.video_frames_per_cycle} gives "
            f"{frame_ms:.4g} ms a frame, which a GIF cannot store: a GIF frame lasts "
            f"a whole multiple of {video_files.GIF_TICK_MS} ms, from "
            f"{video_files.GIF_SHORTEST_FRAME_MS} ms up"
        )
    if config.lanes % config.share_total:
        raise ConfigError(f"lanes={config.lanes} is no multiple of the share total")
    if config.batch_size % config.num_minibatches:
        raise ConfigError(
            f"the batch of {config.rows} rows x {config.num_steps} steps does not "
            f"split into {config.num_minibatches} equal minibatches"
        )
    if config.microbatch < min(config.minibatch_rows, config.microbatch_rows // 8):
        raise ConfigError(
            f"the {config.minibatch_rows}-row minibatch has no divisor near "
            f"microbatch_rows={config.microbatch_rows}"
        )
    if len(config.reward_weights) != len(jaxmarl.REWARD_COMPONENTS):
        raise ConfigError(f"reward_weights weighs {jaxmarl.REWARD_COMPONENTS}")
    for opponent in config.eval_opponents:
        if opponent not in bots.ROSTER:
            raise ConfigError(
                f"evaluation opponent {opponent!r} is not a bot of {EDITION}"
            )
    for opponent in config.required_opponents:
        if opponent not in config.eval_opponents:
            raise ConfigError(f"required {opponent!r} is no evaluation opponent")
    for seat in config.eval_seats:
        if seat not in jaxmarl.AGENTS:
            raise ConfigError(f"evaluation seat {seat!r}; one of {jaxmarl.AGENTS}")
    return config


def plain(config: Config) -> dict[str, Any]:
    values = dataclasses.asdict(config)
    values["groups"] = [dict(group) for group in values["groups"]]
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in values.items()
    }


def _planes(widths: Widths, values: Array, dtype: Any = jnp.float32) -> Array:
    return jnp.concatenate(
        [
            jax.nn.one_hot(
                jnp.where(
                    values[..., index] < 0,
                    -1,
                    jnp.clip(values[..., index], 0, width - 1),
                ),
                width,
                dtype=dtype,
            )
            for index, width in enumerate(widths.planes)
        ],
        axis=-1,
    )


def flat_planes(widths: Widths, feature_maps: Array) -> Array:
    return _planes(widths, feature_maps.astype(jnp.int32)).reshape(
        feature_maps.shape[0], -1
    )


def pack_maps(widths: Widths, feature_maps: Array) -> Array:
    values = jnp.clip(
        feature_maps[..., : len(widths.planes)].astype(jnp.int32), 0, widths.cell_limits
    )
    return jnp.sum(values << widths.cell_shifts, axis=-1).astype(widths.cell_code)


def unpack_maps(widths: Widths, codes: Array) -> Array:
    return (
        codes[..., None].astype(jnp.int32) >> widths.cell_shifts
    ) & widths.cell_masks


def swap_owners(widths: Widths, codes: Array, swapped: Array) -> Array:
    flip = swapped[:, None] & ((codes & widths.owner_field) != 0)
    return codes ^ jnp.where(flip, widths.owner_swap, 0).astype(codes.dtype)


def lists_boards(cells: int, capacity: int) -> bool:
    return cells > 2 * capacity


def occupied_cells(codes: Array, empty: Array, capacity: int, dtype: Any) -> tuple[Array, Array]:
    rows, count = codes.shape
    occupied = codes != empty
    cell = jnp.arange(count, dtype=jnp.int32)
    target = jnp.where(
        occupied, jnp.cumsum(occupied, axis=-1, dtype=jnp.int32) - 1, capacity + cell
    )
    index = (jnp.arange(rows, dtype=jnp.int32)[:, None], target)
    padding = count + jnp.arange(capacity, dtype=dtype)
    cells = jnp.broadcast_to(padding, (rows, capacity)).at[index].set(
        jnp.broadcast_to(cell.astype(dtype), codes.shape),
        mode="drop",
        unique_indices=True,
    )
    values = jnp.zeros((rows, capacity), codes.dtype).at[index].set(
        codes, mode="drop", unique_indices=True
    )
    return cells, values


def placed_cells(empty: Array, cells: Array, values: Array) -> Array:
    rows = jnp.arange(len(cells), dtype=jnp.int32)[:, None]
    return empty.at[rows, cells.astype(jnp.int32)].set(
        values, mode="drop", unique_indices=True
    )


def pack_actions(widths: Widths, actions: Array) -> Array:
    code = jnp.sum(
        actions.astype(jnp.uint32) << widths.action_shifts, axis=-1, dtype=jnp.uint32
    )
    return ((code[..., None] >> widths.byte_shifts) & np.uint32(255)).astype(jnp.uint8)


def unpack_actions(widths: Widths, packed: Array) -> Array:
    code = jnp.sum(
        packed.astype(jnp.uint32) << widths.byte_shifts, axis=-1, dtype=jnp.uint32
    )
    return ((code[..., None] >> widths.action_shifts) & widths.action_masks).astype(
        jnp.uint8
    )


@dataclasses.dataclass(frozen=True)
class Fold:
    widths: Widths
    cells: int
    free: tuple[int, ...]
    capacity: int = 0

    @property
    def columns(self) -> int:
        entries = self.null + bool(self.capacity)
        return -(-entries // FOLD_ALIGNMENT) * FOLD_ALIGNMENT

    @property
    def null(self) -> int:
        return len(self.free) * self.widths.fold_width

    @property
    def walled(self) -> bool:
        return len(self.free) < self.cells

    def inputs(self, feature_maps: Array, dtype: Any) -> Array:
        values = feature_maps.reshape(len(feature_maps), self.cells, -1)
        if self.walled:
            values = values[:, np.asarray(self.free)]
        values = values.astype(jnp.int32)
        entries = jnp.concatenate(
            [
                jnp.clip(values[..., index, None], 0, width - 1) == np.arange(1, width)
                for index, width in enumerate(self.widths.planes[:_TERRAIN])
            ],
            axis=-1,
        ).reshape(len(feature_maps), -1)
        padding = self.columns - entries.shape[-1]
        return jnp.pad(entries, ((0, 0), (0, padding))).astype(dtype)

    def prepare(self, kernel: Array) -> tuple[Array, Array]:
        starts, plane_widths = self.widths.plane_starts, self.widths.planes
        planes = kernel.reshape(self.cells, sum(plane_widths), -1)
        zero = planes[:, starts[:_TERRAIN]]
        folded = jnp.concatenate(
            [
                planes[:, start + 1 : start + width] - zero[:, index, None]
                for index, (start, width) in enumerate(
                    zip(starts[:_TERRAIN], plane_widths[:_TERRAIN], strict=True)
                )
            ],
            axis=1,
        )
        if self.walled:
            folded = folded[np.asarray(self.free)]
        folded = folded.reshape(-1, planes.shape[-1])
        wall = np.ones(self.cells, bool)
        wall[np.asarray(self.free)] = False
        terrain = np.stack([~wall, wall], axis=-1)[..., None]
        constant = zero.sum((0, 1)) + jnp.where(
            terrain, planes[:, starts[_TERRAIN] :], 0.0
        ).sum((0, 1))
        padding = self.columns - len(folded)
        return jnp.pad(folded, ((0, padding), (0, 0))), constant

    def occupied(self, codes: Array) -> tuple[Array, Array]:
        wall = np.ones(self.cells, np.int32)
        wall[np.asarray(self.free)] = 0
        empty = (wall << self.widths.cell_shifts[_TERRAIN]).astype(
            self.widths.cell_code
        )
        return occupied_cells(
            codes.reshape(len(codes), -1), jnp.asarray(empty), self.capacity, jnp.int32
        )

    def listed_columns(self, cells: Array, codes: Array) -> tuple[Array, Array]:
        table = np.full(self.cells + self.capacity, -1, np.int32)
        table[np.asarray(self.free)] = np.arange(len(self.free), dtype=np.int32)
        rank = jnp.asarray(table)[cells.astype(jnp.int32)][..., None]
        values = unpack_maps(self.widths, codes)[..., :_TERRAIN]
        columns = jnp.where(
            (rank >= 0) & (values > 0),
            rank * self.widths.fold_width + self.widths.fold_offsets + values - 1,
            self.null,
        )
        padding = -columns.shape[1] % SPARSE_CELLS
        columns = jnp.pad(
            columns, ((0, 0), (0, padding), (0, 0)), constant_values=self.null
        )
        depth = jnp.max(jnp.sum(cells < self.cells, axis=-1, dtype=jnp.int32))
        return columns, depth

    def products(self, kernel: Array, columns: Array, depth: Array) -> Array:
        def body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            index, total = carry
            part = jax.lax.dynamic_slice_in_dim(
                columns, index * SPARSE_CELLS, SPARSE_CELLS, axis=1
            )
            picked = kernel.at[part].get(mode="promise_in_bounds")
            return index + 1, total + jnp.sum(picked, axis=(1, 2), dtype=jnp.float32)

        _, total = jax.lax.while_loop(
            lambda carry: carry[0] * SPARSE_CELLS < depth,
            body,
            (
                jnp.int32(0),
                jnp.zeros((len(columns), kernel.shape[-1]), jnp.float32),
            ),
        )
        return total

    def gradient(self, columns: Array, depth: Array, cotangent: Array, total: Array) -> Array:
        rows = len(columns)

        def sliced(index: Array) -> Array:
            part = jax.lax.dynamic_slice_in_dim(
                columns, index * SPARSE_CELLS, SPARSE_CELLS, axis=1
            ).reshape(rows, -1)
            return jnp.where(part < self.null, part, self.columns)

        def marked(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            index, mark = carry
            return index + 1, mark.at[sliced(index)].set(True, mode="drop")

        _, mark = jax.lax.while_loop(
            lambda carry: carry[0] * SPARSE_CELLS < depth,
            marked,
            (jnp.int32(0), jnp.zeros(self.columns, bool)),
        )
        position = jnp.cumsum(mark, dtype=jnp.int32) - 1
        span = self.columns + SPARSE_COLUMNS
        listed = jnp.full(span, self.columns, jnp.int32).at[
            jnp.where(mark, position, span)
        ].set(jnp.arange(self.columns, dtype=jnp.int32), mode="drop", unique_indices=True)
        rank = jnp.append(jnp.where(mark, position, _UNTOUCHED), _UNTOUCHED)
        owner = jnp.broadcast_to(
            jnp.arange(rows, dtype=jnp.int32)[:, None],
            (rows, SPARSE_CELLS * _TERRAIN),
        )

        def tile(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            index, total = carry
            start = index * SPARSE_COLUMNS

            def placed(carry: tuple[Array, Array]) -> tuple[Array, Array]:
                cell, block = carry
                local = rank[sliced(cell)] - start
                local = jnp.where(
                    (local >= 0) & (local < SPARSE_COLUMNS), local, SPARSE_COLUMNS
                )
                return cell + 1, block.at[owner, local].set(
                    1, mode="drop", unique_indices=True
                )

            _, block = jax.lax.while_loop(
                lambda carry: carry[0] * SPARSE_CELLS < depth,
                placed,
                (jnp.int32(0), jnp.zeros((rows, SPARSE_COLUMNS), cotangent.dtype)),
            )
            part = jax.lax.dot_general(
                block,
                cotangent,
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            at = jax.lax.dynamic_slice_in_dim(listed, start, SPARSE_COLUMNS)
            return index + 1, total.at[at].add(part, mode="drop", unique_indices=True)

        _, total = jax.lax.while_loop(
            lambda carry: carry[0] * SPARSE_COLUMNS < position[-1] + 1,
            tile,
            (jnp.int32(0), total),
        )
        return total


def fold_for(config: Config) -> Fold:
    scenario = _scenario(config)
    wall = np.asarray(scenario.terrain).reshape(-1)
    started = np.asarray(scenario.initial_state.entity_at).reshape(-1)
    if np.any(wall & (started != ABSENT)):
        raise ConfigError(
            f"map {config.map!r} starts a unit on a wall cell, so layer 0 can't fold "
            "its wall cells into a constant"
        )
    capacity = int(scenario.bucket.entity_capacity)
    sparse = config.sparse_inputs
    if sparse is None:
        sparse = wall.size >= SPARSE_DEFAULT_CELLS and lists_boards(
            wall.size, capacity
        )
    return Fold(
        widths=layout_widths(jaxmarl.prepare(scenario)),
        cells=wall.size,
        free=tuple(np.flatnonzero(~wall).tolist()),
        capacity=capacity if sparse else 0,
    )


@functools.cache
def _window_table(height: int, width: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    radius = window // 2
    y, x = np.divmod(np.arange(height * width), width)
    dy, dx = np.divmod(np.arange(window * window), window)
    row, column = y[:, None] + dy - radius, x[:, None] + dx - radius
    outside = (row < 0) | (row >= height) | (column < 0) | (column >= width)
    clamped = np.clip(row, 0, height - 1) * width + np.clip(column, 0, width - 1)
    return clamped.astype(np.int32), outside


def _cell_grid(feature_maps: Array) -> Array:
    batch, _, _, maps = feature_maps.shape
    return feature_maps.reshape(batch, -1, maps)


def _encoded_slots(widths: Widths, values: Array, outside: Array, cells: Array, mask: Array, *, cell_count: int, dtype: Any) -> Array:
    values = jnp.where(outside[..., None], -1, values)
    planes = _planes(widths, values, dtype).reshape(*cells.shape, -1)
    position = cells[..., None] == jnp.arange(cell_count, dtype=cells.dtype)
    return jnp.concatenate(
        [planes, mask.astype(dtype), position.astype(dtype)], axis=-1
    )


def slot_features(widths: Widths, feature_maps: Array, cells: Array, mask: Array, *, window: int, dtype: Any) -> Array:
    batch, height, width, _ = feature_maps.shape
    grid = _cell_grid(feature_maps)
    table, outside = _window_table(height, width, window)
    cell = jnp.maximum(cells, 0)
    index = jnp.asarray(table)[cell].reshape(batch, -1)
    values = jax.vmap(lambda rows, at: rows[at])(grid, index).astype(jnp.int32)
    return _encoded_slots(
        widths,
        values,
        jnp.asarray(outside)[cell].reshape(batch, -1),
        cells,
        mask,
        cell_count=height * width,
        dtype=dtype,
    )


def _listed_slot_features(widths: Widths, grid: Array, entry_rows: Array, cells: Array, mask: Array, *, height: int, width: int, window: int, dtype: Any) -> Array:
    table, outside = _window_table(height, width, window)
    cell = jnp.maximum(cells, 0)
    values = grid[entry_rows[:, None], jnp.asarray(table)[cell]]
    return _encoded_slots(
        widths,
        unpack_maps(widths, values) if grid.ndim == 2 else values.astype(jnp.int32),
        jnp.asarray(outside)[cell],
        cells,
        mask,
        cell_count=height * width,
        dtype=dtype,
    )


class SlotActorCritic(nn.Module):
    fold: Fold
    hidden: int = 512
    layers: int = 2
    shared_first_layer: bool = False
    head_width: int = 128
    window: int = 3
    dtype: str = "bfloat16"

    def setup(self) -> None:
        gain = nn.initializers.orthogonal(math.sqrt(2))
        dense = functools.partial(
            nn.Dense,
            dtype=DTYPES[self.dtype],
            param_dtype=jnp.float32,
            kernel_init=gain,
        )
        exact = functools.partial(nn.Dense, dtype=jnp.float32)
        self.actor = [dense(self.hidden) for _ in range(self.layers)]
        self.critic = [dense(self.hidden) for _ in range(self.layers)]
        if self.shared_first_layer:
            self.shared = dense(self.hidden)
        self.value_head = exact(1, kernel_init=nn.initializers.orthogonal(1.0))
        self.slot_input = dense(self.head_width)
        self.slot_context = dense(self.head_width, use_bias=False)
        self.slot_logits = exact(
            self.widths.padded, kernel_init=nn.initializers.orthogonal(0.01)
        )

    @property
    def widths(self) -> Widths:
        return self.fold.widths

    def __call__(self, feature_maps: Array, cells: Array, mask: Array) -> tuple[Array, Array]:
        inputs = flat_planes(self.widths, feature_maps).astype(DTYPES[self.dtype])
        if self.shared_first_layer:
            first = self.shared(inputs)
            firsts = first, first
        else:
            firsts = self.actor[0](inputs), self.critic[0](inputs)
        return self.deep(firsts, feature_maps, cells, mask)

    def deep(self, firsts: Sequence[Array], feature_maps: Array, cells: Array, mask: Array) -> tuple[Array, Array]:
        slots = slot_features(
            self.widths, feature_maps, cells, mask, window=self.window, dtype=jnp.int8
        )
        context, value = self.context(firsts)
        hidden = nn.relu(self.slot_input(slots) + context[:, None, :])
        return self.slot_logits(hidden), value

    def value(self, critic: Array) -> Array:
        return self.value_head(self._trunk(self.critic[1:], nn.relu(critic)))[..., 0]

    def context(self, firsts: Sequence[Array]) -> tuple[Array, Array]:
        actor, critic = firsts
        trunk = self._trunk(self.actor[1:], nn.relu(actor))
        return self.slot_context(trunk), self.value(critic)

    def head(self, slots: Array, context: Array) -> Array:
        return self.slot_logits(nn.relu(self.slot_input(slots) + context))

    def _trunk(self, layers: Sequence[nn.Dense], x: Array) -> Array:
        for layer in layers:
            x = nn.relu(layer(x))
        return x


def network(config: Config) -> SlotActorCritic:
    return SlotActorCritic(
        fold=fold_for(config),
        hidden=config.hidden,
        layers=config.layers,
        shared_first_layer=config.shared_first_layer,
        head_width=config.head_width,
        window=config.window,
        dtype=config.dtype,
    )


def first_layer_names(model: SlotActorCritic) -> tuple[str, ...]:
    return SHARED_FIRST_LAYERS if model.shared_first_layer else FIRST_LAYERS


def cast_params(model: SlotActorCritic, params: Any, exact: Sequence[str] = EXACT_LAYERS) -> Any:
    dtype = DTYPES[model.dtype]
    return {
        "params": {
            name: layer
            if name in exact
            else {**layer, "kernel": layer["kernel"].astype(dtype)}
            for name, layer in params["params"].items()
        }
    }


def folded_params(model: SlotActorCritic, params: Any, exact: Sequence[str] = EXACT_LAYERS) -> Any:
    layers = cast_params(model, params, exact)["params"]
    names = first_layer_names(model)
    kernel, constant = model.fold.prepare(
        jnp.concatenate([params["params"][name]["kernel"] for name in names], axis=-1)
    )
    return {
        "params": {
            name: {"bias": layer["bias"]} if name in names else layer
            for name, layer in layers.items()
        },
        "first": {"kernel": kernel.astype(DTYPES[model.dtype]), "constant": constant},
    }


def unfolded_grads(model: SlotActorCritic, params: Any, grads: Any) -> Any:
    names = first_layer_names(model)
    _, pullback = jax.vjp(
        model.fold.prepare,
        jnp.concatenate([params["params"][name]["kernel"] for name in names], axis=-1),
    )
    (kernel,) = pullback((grads["first"]["kernel"], grads["first"]["constant"]))
    layers = grads["params"]
    return {
        "params": {
            **layers,
            **{
                name: {**layers[name], "kernel": part}
                for name, part in zip(
                    names, jnp.split(kernel, len(names), axis=-1), strict=True
                )
            },
        }
    }


def first_products(model: SlotActorCritic, params: Any, inputs: Array) -> list[Array]:
    first = params["first"]
    product = jax.lax.dot_general(
        inputs,
        first["kernel"],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    total = (product + first["constant"]).astype(DTYPES[model.dtype])
    return jnp.split(total, len(first_layer_names(model)), axis=-1)


def biased(model: SlotActorCritic, params: Any, products: Sequence[Array]) -> tuple[Array, ...]:
    firsts = tuple(
        product + params["params"][name]["bias"].astype(product.dtype)
        for product, name in zip(products, first_layer_names(model), strict=True)
    )
    return firsts * len(FIRST_LAYERS) if model.shared_first_layer else firsts


def gathered_products(model: SlotActorCritic, params: Any, columns: Array, depth: Array) -> list[Array]:
    first = params["first"]
    total = model.fold.products(first["kernel"], columns, depth) + first["constant"]
    return jnp.split(
        total.astype(DTYPES[model.dtype]), len(first_layer_names(model)), axis=-1
    )


def first_outputs(model: SlotActorCritic, params: Any, feature_maps: Array) -> tuple[Array, ...]:
    if model.fold.capacity:
        columns, depth = model.fold.listed_columns(
            *model.fold.occupied(pack_maps(model.widths, feature_maps))
        )
        return biased(model, params, gathered_products(model, params, columns, depth))
    inputs = model.fold.inputs(feature_maps, DTYPES[model.dtype])
    return biased(model, params, first_products(model, params, inputs))


def policy(model: SlotActorCritic, params: Any, feature_maps: Array, cells: Array, mask: Array) -> tuple[Array, Array]:
    firsts = first_outputs(model, params, feature_maps)
    return cast(
        tuple[Array, Array],
        model.apply(
            params, firsts, feature_maps, cells, mask, method=SlotActorCritic.deep
        ),
    )


def critic(model: SlotActorCritic, params: Any, feature_maps: Array) -> Array:
    _, firsts = first_outputs(model, params, feature_maps)
    return cast(Array, model.apply(params, firsts, method=SlotActorCritic.value))


def pad_rows(widths: Widths, rows: Array, fill: Any) -> Array:
    gathered = rows[..., np.maximum(widths.source, 0)]
    return jnp.where(widths.real, gathered, jnp.asarray(fill, rows.dtype))


def pack_mask(widths: Widths, rows: Array) -> Array:
    head = widths.head
    middle = head + min(widths.actions[-1], 32)
    words = []
    for start, stop in ((0, head), (head, middle), (middle, sum(widths.actions))):
        shifts = np.arange(stop - start, dtype=np.uint32)
        words.append(
            jnp.sum(
                rows[..., start:stop].astype(jnp.uint32) << shifts,
                axis=-1,
                dtype=jnp.uint32,
            )
        )
    return jnp.stack(words, axis=-1)


def unpack_padded(widths: Widths, words: Array) -> Array:
    bits = (words[..., widths.word] >> widths.shift) & np.uint32(1)
    return (bits != 0) & widths.real


def live_slots(widths: Widths, mask: Array) -> Array:
    return jnp.any(mask[..., 1 : widths.actions[0]], axis=-1)


def select_slots(live: Array, limit: int) -> tuple[Array, Array]:
    before = jnp.cumsum(live, axis=-1, dtype=jnp.int32) - live
    count = jnp.sum(live, axis=-1, keepdims=True, dtype=jnp.int32)
    slot = jnp.arange(live.shape[-1], dtype=jnp.int32)
    rank = jnp.where(live, before, count + slot - before)
    if limit <= _COMPARED_SLOTS:
        kept = jnp.arange(limit, dtype=jnp.int32)
        order = jnp.sum(
            jnp.where(rank[..., None] == kept, slot[:, None], 0),
            axis=-2,
            dtype=jnp.int32,
        )
        return order, rank
    rows = jnp.arange(len(live), dtype=jnp.int32)[:, None]
    order = jnp.zeros_like(rank).at[rows, rank].set(
        jnp.broadcast_to(slot, rank.shape), unique_indices=True
    )
    return order[:, :limit], rank


def _taken(values: Array, slots: Array) -> Array:
    index = slots.reshape(slots.shape + (1,) * (values.ndim - slots.ndim))
    return jnp.take_along_axis(values, index, axis=slots.ndim - 1)


def _blocks(widths: Widths, row: Array) -> tuple[Array, Array]:
    cut = widths.small * widths.block
    small = row[..., :cut].reshape(*row.shape[:-1], widths.small, widths.block)
    return small, row[..., cut:]


def sample_actions(widths: Widths, key: Array, logits: Array, mask: Array) -> tuple[Array, Array]:
    small, attack = _blocks(widths, jnp.where(mask, logits, widths.floor))
    small_key, attack_key = jax.random.split(key)
    actions = jnp.concatenate(
        [
            jax.random.categorical(small_key, small, axis=-1),
            jax.random.categorical(attack_key, attack, axis=-1)[..., None],
        ],
        axis=-1,
    ).astype(jnp.int32)
    return actions, evaluate_actions(widths, logits, mask, actions)[0]


def _block_terms(widths: Widths, logits: Array, mask: Array, actions: Array) -> Iterator[tuple[Array, Array, Array]]:
    parts = zip(
        _blocks(widths, jnp.where(mask, logits, widths.floor)),
        _blocks(widths, mask),
        (actions[..., : widths.small], actions[..., widths.small]),
        strict=True,
    )
    for masked, allowed, chosen in parts:
        normalized = jax.nn.log_softmax(masked, axis=-1)
        live = jnp.any(allowed, axis=-1)
        entries = jnp.arange(masked.shape[-1], dtype=jnp.int32)
        drawn = jnp.sum(
            jnp.where(chosen[..., None] == entries, normalized, 0.0), axis=-1
        )
        yield normalized, live, drawn


def evaluate_actions(widths: Widths, logits: Array, mask: Array, actions: Array) -> tuple[Array, Array]:
    actions = actions.astype(jnp.int32)
    log_prob = jnp.zeros(logits.shape[:-2], jnp.float32)
    entropy = jnp.zeros(logits.shape[:-2], jnp.float32)
    for normalized, live, drawn in _block_terms(widths, logits, mask, actions):
        spread = -jnp.sum(jnp.exp(normalized) * normalized, axis=-1)
        axes = tuple(range(logits.ndim - 2, live.ndim))
        log_prob += jnp.sum(jnp.where(live, drawn, 0.0), axis=axes)
        entropy += jnp.sum(jnp.where(live, spread, 0.0), axis=axes)
    return log_prob, entropy


def _indexed_draws_valid(key: Array) -> bool:
    return (
        jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
        and str(jax.random.key_impl(key)) == "threefry2x32"
        and bool(jax.config.jax_threefry_partitionable)
        and not jax.config.jax_high_dynamic_range_gumbel
        and not jax.config.jax_enable_x64
    )


def _gumbel_at(key: Array, index: Array) -> Array:
    data = jax.random.key_data(key)
    high, low = threefry2x32_p.bind(
        data[0], data[1], jnp.zeros(index.shape, jnp.uint32), index
    )
    mantissa = ((high ^ low) >> np.uint32(9)) | np.uint32(0x3F800000)
    floats = jax.lax.bitcast_convert_type(mantissa, jnp.float32) - np.float32(1.0)
    return -jnp.log(-jnp.log(jnp.maximum(_TINY, floats + _TINY)))


def _indexed_draws(widths: Widths, keys: Array, logits: Array, mask: Array, dense_index: Array) -> Array:
    small, attack = _blocks(widths, jnp.where(mask, logits, widths.floor))
    flat = dense_index.astype(jnp.uint32)[:, None]
    small_noise = _gumbel_at(
        keys[0],
        flat[..., None] * np.uint32(widths.small * widths.block) + widths.small_entries,
    )
    attack_noise = _gumbel_at(
        keys[1], flat * np.uint32(widths.actions[-1]) + widths.attack_entries
    )
    return jnp.concatenate(
        [
            jnp.argmax(small_noise + small, axis=-1),
            jnp.argmax(attack_noise + attack, axis=-1)[..., None],
        ],
        axis=-1,
    ).astype(jnp.int32)


def _drawn_log_probs(widths: Widths, logits: Array, mask: Array, actions: Array) -> Array:
    small, attack = (
        jnp.where(live, drawn, 0.0)
        for _, live, drawn in _block_terms(widths, logits, mask, actions)
    )
    return jnp.concatenate([small, attack[..., None]], axis=-1)


KIND_PARAMETERS = ((), (1,), (2,), (3,), (4, 5), (6,))


def invalid_draws(widths: Widths, mask: Array, actions: Array) -> Array:
    def drawn(factor: int) -> Array:
        start = int(widths.starts[factor])
        bits = mask[..., start : start + widths.actions[factor]]
        index = actions[..., factor, None].astype(jnp.int32)
        return jnp.take_along_axis(bits, index, axis=-1)[..., 0]

    kind = actions[..., 0]
    valid = drawn(0)
    for code, parameters in enumerate(KIND_PARAMETERS):
        for factor in parameters:
            valid &= (kind != code) | drawn(factor)
    return jnp.sum(~valid, axis=-1, dtype=jnp.int32)


class _SlotList(NamedTuple):
    grid: Array
    cells: Array
    mask: Array
    actions: Array
    order: Array
    counts: Array
    starts: Array


class _SlotChunk(NamedTuple):
    start: Array
    entry_rows: Array
    valid: Array
    features: Array
    mask: Array
    actions: Array


def _slot_list(widths: Widths, trajectory: Trajectory) -> _SlotList:
    live = live_slots(widths, unpack_padded(widths, trajectory.mask))
    counts = jnp.sum(live, axis=-1, dtype=jnp.int32)
    return _SlotList(
        grid=trajectory.boards.reshape(len(trajectory.cells), -1),
        cells=trajectory.cells.astype(jnp.int32),
        mask=trajectory.mask,
        actions=unpack_actions(widths, trajectory.actions),
        order=select_slots(live, live.shape[-1])[0],
        counts=counts,
        starts=jnp.cumsum(counts) - counts,
    )


def _entry_rows(ends: Array, position: Array) -> Array:
    return jnp.minimum(
        jnp.searchsorted(ends, position, side="right", method="scan_unrolled"),
        len(ends) - 1,
    ).astype(jnp.int32)


def _row_sums(values: Array, start: Array, listed: _SlotList) -> Array:
    rank = jnp.arange(listed.order.shape[-1], dtype=jnp.int32)
    offset = listed.starts[:, None] + rank - start
    taken = (rank < listed.counts[:, None]) & (offset >= 0) & (offset < len(values))
    gathered = values[jnp.clip(offset, 0, len(values) - 1)]
    taken = taken.reshape(taken.shape + (1,) * (gathered.ndim - taken.ndim))
    return jnp.sum(jnp.where(taken, gathered, 0), axis=1, dtype=jnp.float32)


@dataclasses.dataclass(frozen=True)
class _ChunkedHead:
    model: SlotActorCritic
    size: int
    height: int
    width: int

    def trips(self, listed: _SlotList) -> Array:
        return (listed.starts[-1] + listed.counts[-1] + self.size - 1) // self.size

    def chunk(self, listed: _SlotList, index: Array) -> _SlotChunk:
        capacity = listed.order.shape[-1]
        start = index * self.size
        position = start + jnp.arange(self.size, dtype=jnp.int32)
        ends = listed.starts + listed.counts
        row = _entry_rows(ends, position)
        slot = listed.order[
            row, jnp.clip(position - listed.starts[row], 0, capacity - 1)
        ]
        cells = listed.cells[row, slot]
        mask = unpack_padded(self.model.widths, listed.mask[row, slot])
        return _SlotChunk(
            start=start,
            entry_rows=row,
            valid=position < ends[-1],
            features=_listed_slot_features(
                self.model.widths,
                listed.grid,
                row,
                cells,
                mask,
                height=self.height,
                width=self.width,
                window=self.model.window,
                dtype=jnp.int8,
            ),
            mask=mask,
            actions=listed.actions[row, slot],
        )

    def terms(self, params: Any, context: Array, chunk: _SlotChunk) -> tuple[Array, Array]:
        logits = self.model.apply(
            params, chunk.features, context, method=SlotActorCritic.head
        )
        return evaluate_actions(
            self.model.widths,
            logits[:, None],
            chunk.mask[:, None],
            chunk.actions[:, None],
        )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _head_terms(head: _ChunkedHead, params: Any, context: Array, listed: _SlotList) -> tuple[Array, Array]:
    return _head_terms_forward(head, params, context, listed)[0]


def _head_terms_forward(head: _ChunkedHead, params: Any, context: Array, listed: _SlotList) -> Any:
    compute_params = cast_params(head.model, params)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        index, log_prob, entropy = carry
        chunk = head.chunk(listed, index)
        drawn, spread = head.terms(compute_params, context[chunk.entry_rows], chunk)
        return (
            index + 1,
            log_prob + _row_sums(drawn, chunk.start, listed),
            entropy + _row_sums(spread, chunk.start, listed),
        )

    zeros = jnp.zeros(len(context), jnp.float32)
    _, log_prob, entropy = jax.lax.while_loop(
        lambda carry: carry[0] < head.trips(listed), body, (jnp.int32(0), zeros, zeros)
    )
    return (log_prob, entropy), (params, context, listed)


def _head_terms_backward(head: _ChunkedHead, residuals: Any, cotangents: tuple[Array, Array]) -> Any:
    params, context, listed = residuals
    d_log_prob, d_entropy = cotangents
    compute_params = cast_params(head.model, params)

    def body(carry: Any) -> Any:
        index, d_params, d_context = carry
        chunk = head.chunk(listed, index)
        _, pullback = jax.vjp(
            lambda params, entry_context: head.terms(params, entry_context, chunk),
            compute_params,
            context[chunk.entry_rows],
        )
        part_params, part_context = pullback(
            (
                jnp.where(chunk.valid, d_log_prob[chunk.entry_rows], 0.0),
                jnp.where(chunk.valid, d_entropy[chunk.entry_rows], 0.0),
            )
        )
        return (
            index + 1,
            jax.tree.map(
                lambda total, part: total + part.astype(total.dtype),
                d_params,
                part_params,
            ),
            d_context + _row_sums(part_context, chunk.start, listed),
        )

    _, d_params, d_context = jax.lax.while_loop(
        lambda carry: carry[0] < head.trips(listed),
        body,
        (
            jnp.int32(0),
            jax.tree.map(jnp.zeros_like, params),
            jnp.zeros(context.shape, jnp.float32),
        ),
    )
    listed_cotangent = jax.tree.map(
        lambda leaf: np.zeros(leaf.shape, jax.dtypes.float0), listed
    )
    return d_params, d_context.astype(context.dtype), listed_cotangent


_head_terms.defvjp(_head_terms_forward, _head_terms_backward)


def live_slot_terms(model: SlotActorCritic, params: Any, context: Array, trajectory: Trajectory, chunk_slots: int) -> tuple[Array, Array]:
    rows, capacity = trajectory.cells.shape
    _, height, width = trajectory.boards.shape
    head = _ChunkedHead(model, rows * min(chunk_slots, capacity), height, width)
    head_params = {"params": {name: params["params"][name] for name in HEAD_LAYERS}}
    return _head_terms(head, head_params, context, _slot_list(model.widths, trajectory))


def gae(rewards: Array, values: Array, dones: Array, last_value: Array, *, gamma: float, gae_lambda: float) -> tuple[Array, Array]:
    def backward(carry: tuple[Array, Array], step: tuple[Array, ...]) -> Any:
        following, next_value = carry
        reward, value, done = step
        nonterminal = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * next_value * nonterminal - value
        following = delta + gamma * gae_lambda * nonterminal * following
        return (following, value), following

    _, advantages = jax.lax.scan(
        backward,
        (jnp.zeros_like(last_value), last_value),
        (rewards, values, dones),
        reverse=True,
    )
    return advantages, advantages + values


def normalized_advantages(advantages: Array) -> Array:
    return (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)


class LossInfo(NamedTuple):
    policy_loss: Array
    value_loss: Array
    entropy: Array
    approx_kl: Array
    clip_fraction: Array


def ppo_loss(new_log_prob: Array, new_value: Array, entropy: Array, old_log_prob: Array, old_value: Array, advantages: Array, returns: Array, *, clip_coef: float, ent_coef: float, vf_coef: float) -> tuple[Array, LossInfo]:
    ratio = jnp.exp(new_log_prob - old_log_prob)
    clipped_ratio = jnp.clip(ratio, 1 - clip_coef, 1 + clip_coef)
    policy_loss = jnp.maximum(-advantages * ratio, -advantages * clipped_ratio).mean()
    clipped_value = old_value + jnp.clip(new_value - old_value, -clip_coef, clip_coef)
    value_loss = (
        0.5
        * jnp.maximum((new_value - returns) ** 2, (clipped_value - returns) ** 2).mean()
    )
    loss = policy_loss - ent_coef * entropy.mean() + vf_coef * value_loss
    return loss, LossInfo(
        policy_loss=policy_loss,
        value_loss=value_loss,
        entropy=entropy.mean(),
        approx_kl=(old_log_prob - new_log_prob).mean(),
        clip_fraction=(jnp.abs(ratio - 1.0) > clip_coef).mean(),
    )


class GradientInfo(NamedTuple):
    grad_norm: Array
    actor_grad_norm: Array
    critic_grad_norm: Array
    clip_scale: Array
    actor_below_eps: Array


def gradient_info(grads: Any, *, max_grad_norm: float, adam_eps: float) -> GradientInfo:
    layers = grads["params"]
    critic = {name: leaf for name, leaf in layers.items() if name.startswith(CRITIC_LAYERS)}
    actor = {name: leaf for name, leaf in layers.items() if name not in critic}
    norm = optax.global_norm(grads)
    scale = jnp.where(norm < max_grad_norm, 1.0, max_grad_norm / norm)
    leaves = jax.tree.leaves(actor)
    below = sum(
        ((leaf != 0) & (jnp.abs(leaf) * scale < adam_eps)).sum(dtype=jnp.int32)
        for leaf in leaves
    )
    nonzero = sum((leaf != 0).sum(dtype=jnp.int32) for leaf in leaves)
    return GradientInfo(
        grad_norm=norm,
        actor_grad_norm=optax.global_norm(actor),
        critic_grad_norm=optax.global_norm(critic),
        clip_scale=scale,
        actor_below_eps=below / jnp.maximum(nonzero, 1),
    )


def wilson_lower(wins: int, games: int) -> float:
    share, z2 = wins / games, WILSON_Z**2
    centre = share + z2 / (2 * games)
    margin = WILSON_Z * math.sqrt(share * (1 - share) / games + z2 / (4 * games**2))
    return (centre - margin) / (1 + z2 / games)


def criterion_wins(games: int) -> int:
    return next(wins for wins in range(games + 1) if wilson_lower(wins, games) > 0.5)


def _scenario(config: Config) -> Any:
    return jaxmarl.map_name_to_scenario(
        config.map,
        utt=UnitTypeTableVersion(config.utt),
        max_cycles=config.max_cycles,
    )


def _mix(groups: Sequence[tuple[str, str, int]], config: Config, *, autoreset: str = "same_step", reward_components: bool = False) -> Any:
    scenario = _scenario(config)
    flags = {
        "final_observation": False,
        "autoreset": autoreset,
        "reward_components": reward_components,
    }
    built = []
    for opponent, seat, lanes in groups:
        environment = (
            nanorts.make(EDITION, scenario=scenario, **flags)
            if opponent == SELF_PLAY
            else bots.SeatEnv(
                bots.ROSTER[opponent], scenario=scenario, seat=seat, **flags
            )
        )
        if tuple(environment.layout.observation.groups) != FEATURE_MAPS:
            raise ConfigError(
                f"the environment's Feature maps are "
                f"{environment.layout.observation.groups}, not {FEATURE_MAPS}"
            )
        built.append(bots.Group(environment, lanes))
    return bots.GroupMix(built)


def _group_counts(membership: np.ndarray, counts: Array) -> Array:
    return jnp.einsum(
        "rg,r...->g...",
        jnp.asarray(membership, jnp.float32),
        counts.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    ).astype(jnp.int32)


class _RowLayout:
    def __init__(self, mix: Any) -> None:
        self.mix = mix
        self.membership = np.zeros((mix.rows, len(mix.groups)), np.int32)
        self.lane_rows = np.zeros(mix.rows, bool)
        for index, (group, rows) in enumerate(
            zip(mix.groups, mix.slices(), strict=True)
        ):
            self.membership[rows, index] = 1
            self.lane_rows[rows.start : rows.start + group.lanes] = True
        environment = mix.groups[0].environment
        self.capacity = int(environment.action_space(environment.agents[0]).shape[0])

    def players(self, states: tuple[Any, ...]) -> Array:
        parts = []
        for group, state in zip(self.mix.groups, states, strict=True):
            if isinstance(group.environment, bots.SeatEnv):
                parts.append(state.seat.astype(jnp.int32))
            else:
                parts.append(jnp.repeat(jnp.arange(2, dtype=jnp.int32), group.lanes))
        return jnp.concatenate(parts)

    def per_group(self, counts: Array) -> Array:
        return _group_counts(self.membership, counts)


class _Boards:
    def __init__(self, mix: Any, widths: Widths) -> None:
        self.widths = widths
        self.rows = mix.rows
        self.height, self.width, _ = (
            mix.groups[0].environment.layout.observation.feature_maps_shape
        )
        self.cell_count = self.height * self.width
        swapped = np.zeros(mix.rows, bool)
        source = np.arange(mix.rows)
        terrains, group_rows = [], []
        for group, rows in zip(mix.groups, mix.slices(), strict=True):
            environment = group.environment
            if not (
                isinstance(environment, bots.SeatEnv)
                or environment.layout.observation.partial_observability
            ):
                mirrored = slice(rows.start + group.lanes, rows.stop)
                swapped[mirrored] = True
                source[mirrored] = source[rows.start : rows.start + group.lanes]
            terrain = np.asarray(environment.game.terrain, np.int32).reshape(-1)
            terrains.append(
                np.minimum(terrain, widths.cell_limits[_TERRAIN])
                << widths.cell_shifts[_TERRAIN]
            )
            group_rows.append(rows.stop - rows.start)
        self.board_rows = np.flatnonzero(~swapped)
        self.board_count = len(self.board_rows)
        self.board_of = (np.cumsum(~swapped) - 1)[source]
        self.swapped = swapped
        self.capacity = max(
            int(group.environment.game.bucket.entity_capacity) for group in mix.groups
        )
        self.listed = lists_boards(self.cell_count, self.capacity)
        self.cell_dtype = (
            jnp.int16
            if self.cell_count + self.capacity <= np.iinfo(np.int16).max
            else jnp.int32
        )
        self.terrains, kinds = np.unique(
            np.stack(terrains).astype(widths.cell_code), axis=0, return_inverse=True
        )
        self.terrain_of = np.repeat(kinds.reshape(-1), group_rows)[self.board_rows]

    def _empty(self, kinds: Any) -> Array:
        if len(self.terrains) == 1:
            return jnp.broadcast_to(self.terrains[0], (len(kinds), self.cell_count))
        return jnp.asarray(self.terrains)[kinds]

    def stored(self, feature_maps: Array) -> Any:
        codes = pack_maps(self.widths, feature_maps)
        if self.board_count < self.rows:
            codes = codes[self.board_rows]
        if not self.listed:
            return codes
        return occupied_cells(
            codes.reshape(self.board_count, -1),
            self._empty(self.terrain_of),
            self.capacity,
            self.cell_dtype,
        )

    def places(self, steps: int) -> Array | None:
        if self.board_count == self.rows and not self.listed:
            return None
        step, row = jnp.divmod(jnp.arange(steps * self.rows, dtype=jnp.int32), self.rows)
        board = jnp.asarray(self.board_of)[row]
        at = step * self.board_count + board
        swapped = jnp.asarray(self.swapped, jnp.int32)[row]
        return (at * 2 + swapped) * len(self.terrains) + jnp.asarray(self.terrain_of)[board]

    def entries(self, boards: Any, placed: Array) -> tuple[Array, Array]:
        at, swapped = jnp.divmod(placed // len(self.terrains), 2)
        cells, values = (leaf.reshape(-1, self.capacity)[at] for leaf in boards)
        if self.board_count < self.rows:
            values = swap_owners(self.widths, values, swapped == 1)
        return cells, values

    def taken(self, boards: Any, indices: Array, placed: Array | None) -> Array:
        shape = (len(indices), self.height, self.width)
        if placed is None:
            return boards.reshape(-1, self.cell_count)[indices].reshape(shape)
        place, kinds = jnp.divmod(placed, len(self.terrains))
        at, swapped = jnp.divmod(place, 2)
        if self.listed:
            cells, values = (leaf.reshape(-1, self.capacity)[at] for leaf in boards)
            codes = placed_cells(self._empty(kinds), cells, values)
        else:
            codes = boards.reshape(-1, self.cell_count)[at]
        if self.board_count < self.rows:
            codes = swap_owners(self.widths, codes, swapped == 1)
        return codes.reshape(shape)


def _outcomes(done: Array, winner: Array, players: Array) -> Array:
    return jnp.stack(
        [
            done & (winner == players),
            done & (winner < 0),
            done & (winner == 1 - players),
        ],
        axis=-1,
    ).astype(jnp.int32)


class Decision(NamedTuple):
    rows: Array
    cells: Array
    selected: Array
    actions: Array
    unselected: Array
    log_prob: Array
    value: Array


def _pairwise_sum(values: Array) -> Array:
    while values.shape[1] > 1:
        half = values.shape[1] // 2
        values = jnp.concatenate(
            [values[:, :half] + values[:, half : 2 * half], values[:, 2 * half :]],
            axis=1,
        )
    return values[:, 0]


def _live_decision(model: SlotActorCritic, params: Any, feature_maps: Array, cells: Array, mask: Array, live: Array, key: Array, chunk_slots: int) -> tuple[Array, Array, Array]:
    batch, height, width, _ = feature_maps.shape
    limit = cells.shape[-1]
    size = batch * min(chunk_slots, limit)
    length = -(-batch * limit // size) * size
    counts = jnp.sum(live, axis=-1, dtype=jnp.int32)
    ends = jnp.cumsum(counts)
    starts = ends - counts
    context, value = model.apply(
        params,
        first_outputs(model, params, feature_maps),
        method=SlotActorCritic.context,
    )
    grid = _cell_grid(feature_maps)
    keys = jax.random.split(key)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        index, actions, terms = carry
        start = index * size
        position = start + jnp.arange(size, dtype=jnp.int32)
        row = _entry_rows(ends, position)
        rank = jnp.clip(position - starts[row], 0, limit - 1)
        entry_mask = mask[row, rank]
        features = _listed_slot_features(
            model.widths,
            grid,
            row,
            cells[row, rank],
            entry_mask,
            height=height,
            width=width,
            window=model.window,
            dtype=jnp.int8,
        )
        logits = model.apply(
            params, features, context[row], method=SlotActorCritic.head
        )
        drawn = _indexed_draws(
            model.widths, keys, logits, entry_mask, row * limit + rank
        )
        return (
            index + 1,
            jax.lax.dynamic_update_slice(actions, drawn, (start, 0)),
            jax.lax.dynamic_update_slice(
                terms,
                _drawn_log_probs(model.widths, logits, entry_mask, drawn),
                (start, 0),
            ),
        )

    factors = model.widths.small + 1
    _, actions, terms = jax.lax.while_loop(
        lambda carry: carry[0] * size < ends[-1],
        body,
        (
            jnp.int32(0),
            jnp.zeros((length, factors), jnp.int32),
            jnp.zeros((length, factors), jnp.float32),
        ),
    )
    list_positions = jnp.minimum(
        starts[:, None] + jnp.arange(limit, dtype=jnp.int32), length - 1
    )
    selected = jnp.where(live[..., None], actions[list_positions], 0)
    slot_terms = jnp.where(live[..., None], terms[list_positions], 0.0)
    return selected, _pairwise_sum(_pairwise_sum(slot_terms)), value


def decide(model: SlotActorCritic, params: Any, feature_maps: Array, cells: Array, rows: Array, key: Array, limit: int, chunk_slots: int) -> Decision:
    capacity = cells.shape[-1]
    padded = pad_rows(model.widths, rows, False)
    live = live_slots(model.widths, padded)
    slots, rank = select_slots(live, min(limit or capacity, capacity))
    rows, cells, mask = (_taken(part, slots) for part in (rows, cells, padded))
    if (
        DENSE_DECISION_SLOTS <= slots.size < model.widths.indexed_slots
        and _indexed_draws_valid(key)
    ):
        selected, log_prob, value = _live_decision(
            model,
            params,
            feature_maps,
            cells,
            mask,
            _taken(live, slots),
            key,
            chunk_slots,
        )
    else:
        logits, value = policy(model, params, feature_maps, cells, mask)
        selected, log_prob = sample_actions(model.widths, key, logits, mask)
    kept = slots.shape[-1]
    actions = jnp.where(
        (rank < kept)[..., None],
        _taken(selected, jnp.minimum(rank, kept - 1)),
        0,
    ).astype(jnp.uint8)
    unselected = jnp.sum(live, -1, dtype=jnp.int32) - jnp.sum(
        _taken(live, slots), -1, dtype=jnp.int32
    )
    return Decision(rows, cells, selected, actions, unselected, log_prob, value)


class _Step(NamedTuple):
    decision: Decision
    invalid: Array
    players: Array
    observations: Any
    states: Any
    done: Array
    infos: dict[str, Any]


def _act(layout: _RowLayout, model: SlotActorCritic, params: Any, states: Any, feature_maps: Array, key: Array, limit: int, chunk_slots: int) -> _Step:
    mix = layout.mix
    step_key, sample_key = jax.random.split(key)
    rows = mix.get_avail_actions(states)
    decision = decide(
        model,
        params,
        feature_maps,
        mix.get_slot_cells(states),
        rows,
        sample_key,
        limit,
        chunk_slots,
    )
    observations, following, _, done, infos = mix.step(
        step_key, states, decision.actions
    )
    return _Step(
        decision=decision,
        invalid=invalid_draws(model.widths, rows, decision.actions),
        players=layout.players(states),
        observations=observations,
        states=following,
        done=done,
        infos=infos,
    )


def act(params: Any, feature_maps: Array, cells: Array, mask: Array, key: Array, *, config: Config) -> Array:
    batch = (feature_maps[None], cells[None], mask[None])
    model = network(config)
    return decide(
        model,
        folded_params(model, params),
        *batch,
        key,
        config.slot_limit,
        config.chunk_slots,
    ).actions[0]


def roster_runs() -> bool:
    return jax.default_backend() != "gpu" or kernels.selected()


def evaluation_opponents(config: Config, *, roster: bool) -> tuple[str, ...]:
    return tuple(bots.ROSTER) if roster else config.eval_opponents


def evaluation_cases(config: Config, *, roster: bool) -> tuple[tuple[str, str], ...]:
    return tuple(
        (opponent, seat)
        for opponent in evaluation_opponents(config, roster=roster)
        for seat in config.eval_seats
    )


def video_opponents(config: Config, *, roster: bool) -> tuple[str, ...]:
    return tuple(dict.fromkeys(evaluation_opponents(config, roster=roster)))


def _seated_reset(environment: Any, roots: Array, seats: Array) -> tuple[Any, Any]:
    return jax.vmap(
        lambda root, seat: bots.reset_seat(
            root,
            environment.game,
            bot=environment.bot,
            layout=environment.layout,
            assets=environment.assets,
            seat=seat,
        )
    )(roots, seats)


def _restarted(mix: Any, ended: Array, starts: tuple[Any, ...], states: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        _held(ended[rows].reshape(-1, group.lanes).any(0), start, state)
        for group, rows, start, state in zip(
            mix.groups, mix.slices(), starts, states, strict=True
        )
    )


def _core_state(state: Any) -> Any:
    return getattr(state, "environment_state", state).core_state


def _lane_seats(config: Config) -> np.ndarray:
    return np.repeat(
        np.asarray([jaxmarl.AGENTS.index(seat) for seat in config.eval_seats], np.int32),
        config.eval_games,
    )


def _held(ended: Array, start: Any, state: Any) -> Any:
    return jax.tree.map(
        lambda begun, stepped: jnp.where(
            ended.reshape(-1, *(1,) * (stepped.ndim - 1)), begun, stepped
        ),
        start,
        state,
    )


class Evaluation:
    def __init__(self, config: Config, *, roster: bool, videos: bool) -> None:
        self.config = config
        self.cases = evaluation_cases(config, roster=roster)
        opponents = evaluation_opponents(config, roster=roster)
        seats = config.eval_seats
        seat_rule = seats[0] if len(set(seats)) == 1 else "drawn"
        mix = _mix(
            [
                (opponent, seat_rule, len(seats) * config.eval_games)
                for opponent in opponents
            ],
            config,
            autoreset="next_step" if videos else "same_step",
        )
        self.lane_seats = _lane_seats(config)
        self.layout = _RowLayout(mix)
        self.model = network(config)
        self.videos = videos
        groups: dict[str, int] = {}
        for index, opponent in enumerate(opponents):
            groups.setdefault(opponent, index)
        self.video_groups = tuple(groups.values())
        self.video_rows = np.asarray(
            [mix.slices()[group].start for group in self.video_groups], np.int32
        )

    def play(self, params: Any, key: Array) -> tuple[Array, Any, Array]:
        mix = self.layout.mix
        key, environment_key = jax.random.split(key)
        roots = jax.random.split(environment_key, mix.lanes)
        lane_seats = jnp.asarray(self.lane_seats)
        states, observations = zip(
            *(
                _seated_reset(group.environment, roots[bounds], lane_seats)
                for group, bounds in zip(mix.groups, mix.slices(), strict=True)
            ),
            strict=True,
        )
        start = jnp.concatenate(
            [observation.feature_maps for observation in observations]
        )
        final = self._played(folded_params(self.model, params), key, states, start)
        outcomes = final.outcome.reshape(
            len(self.cases), self.config.eval_games, len(OUTCOMES)
        )
        return outcomes.sum(1, dtype=jnp.int32), final.recording, final.lengths

    def _snapshots(self, states: tuple[Any, ...]) -> Any:
        taken = [
            animation.snapshot(_core_state(states[group]))
            for group in self.video_groups
        ]
        return jax.tree.map(lambda *leaves: jnp.stack([leaf[0] for leaf in leaves]), *taken)

    def _played(self, params: Any, key: Array, start_states: tuple[Any, ...], start: Array) -> Any:
        mix, cycles = self.layout.mix, self.config.max_cycles
        video_rows = jnp.asarray(self.video_rows)
        recording = None
        if self.videos:
            recording = jax.tree.map(
                lambda leaf: jnp.zeros(
                    (leaf.shape[0], cycles + 1, *leaf.shape[1:]), leaf.dtype
                ).at[:, 0].set(leaf),
                self._snapshots(start_states),
            )

        class Carry(NamedTuple):
            cycle: Array
            states: Any
            maps: Array
            key: Array
            outcome: Array
            ended: Array
            lengths: Array
            recording: Any

        def going(carry: Carry) -> Array:
            return (carry.cycle < cycles) & jnp.any(~carry.ended)

        def cycle(carry: Carry) -> Carry:
            key, step_key = jax.random.split(carry.key)
            step_key, sample_key = jax.random.split(step_key)
            masks = mix.get_avail_actions(carry.states)
            decision = decide(
                self.model,
                params,
                carry.maps,
                mix.get_slot_cells(carry.states),
                masks,
                sample_key,
                self.config.slot_limit,
                self.config.chunk_slots,
            )
            observations, following, _, done, infos = mix.step(
                step_key, carry.states, decision.actions
            )
            players = self.layout.players(carry.states)
            first = done & ~carry.ended
            ended = carry.ended | done
            recording = carry.recording
            if recording is not None:
                recording = jax.tree.map(
                    lambda kept, leaf: jax.lax.dynamic_update_slice_in_dim(
                        kept, leaf[:, None], carry.cycle + 1, axis=1
                    ),
                    recording,
                    self._snapshots(following),
                )
            return Carry(
                cycle=carry.cycle + 1,
                states=_restarted(mix, ended, start_states, following),
                maps=observations.feature_maps,
                key=key,
                outcome=carry.outcome + _outcomes(first, infos["winner"], players),
                ended=ended,
                lengths=jnp.where(
                    carry.ended[video_rows], carry.lengths, carry.lengths + 1
                ),
                recording=recording,
            )

        return jax.lax.while_loop(
            going,
            cycle,
            Carry(
                cycle=jnp.int32(0),
                states=start_states,
                maps=start,
                key=key,
                outcome=jnp.zeros((mix.rows, len(OUTCOMES)), jnp.int32),
                ended=jnp.zeros(mix.rows, jnp.bool_),
                lengths=jnp.zeros(len(video_rows), jnp.int32),
                recording=recording,
            ),
        )


class Trajectory(NamedTuple):
    boards: Any
    cells: Array
    mask: Array
    actions: Array
    log_prob: Array
    value: Array
    reward: Array
    done: Array


class Runner(NamedTuple):
    params: Any
    opt_state: Any
    env_states: Any
    feature_maps: Array
    key: Array
    episode_return: Array
    episode_length: Array


class Result(NamedTuple):
    params: Any
    eval_key: Array
    metrics: dict[str, Array]


Host = Callable[[str, np.ndarray, np.ndarray, dict[str, Any]], None]


class Training:
    def __init__(self, config: Config, host: Host | None = None) -> None:
        self.config = config
        self.host: Host = host or (lambda *_: None)
        self.mix = _mix(
            [
                (group.opponent, config.seat, lanes)
                for group, lanes in zip(config.groups, config.group_lanes, strict=True)
            ],
            config,
            reward_components=True,
        )
        self.model = network(config)
        self.layout = _RowLayout(self.mix)
        self.boards = _Boards(self.mix, self.model.widths)
        self.rows, self.lanes = self.mix.rows, self.mix.lanes
        self.capacity = self.layout.capacity
        self.slots = min(config.slot_limit or self.capacity, self.capacity)
        self.batch_size, self.num_updates = config.batch_size, config.updates
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(learning_rate=self._learning_rate, eps=config.adam_eps),
        )
        evaluated = bool(config.eval_period)
        self.evaluation = (
            Evaluation(config, roster=False, videos=config.videos)
            if evaluated
            else None
        )
        self.roster = (
            Evaluation(config, roster=True, videos=config.videos)
            if evaluated and config.roster_every and roster_runs()
            else None
        )

    def describe(self) -> dict[str, Any]:
        config, bucket = self.config, _scenario(self.config).bucket
        params = jax.eval_shape(self.init, jax.random.key(0)).params
        return {
            "surface": "symbolic, full observation",
            "bucket": {
                "height": int(bucket.height),
                "width": int(bucket.width),
                "per_player_capacity": int(bucket.per_player_capacity),
            },
            "rows": self.rows,
            "lanes": self.lanes,
            "group_lanes": dict(
                zip(_group_names(config), config.group_lanes, strict=True)
            ),
            "batch_size": self.batch_size,
            "minibatch_rows": config.minibatch_rows,
            "microbatch_rows": config.microbatch,
            "updates": self.num_updates,
            "learner_steps": self.num_updates * self.batch_size,
            "eval_period_updates": config.eval_period,
            "roster_evaluation": self.roster is not None,
            "network": "SlotActorCritic (flax.linen)",
            "parameters": sum(int(leaf.size) for leaf in jax.tree.leaves(params)),
            "versions": {
                "python": sys.version.split()[0],
                "jax": jax.__version__,
                "flax": flax.__version__,
                "optax": optax.__version__,
            },
            "devices": [str(device) for device in jax.devices()],
        }

    def _learning_rate(self, count: Array) -> Array:
        config = self.config
        if not config.anneal_lr:
            return jnp.float32(config.learning_rate)
        update = count // (config.update_epochs * config.num_minibatches)
        return config.learning_rate * jnp.maximum(1.0 - update / self.num_updates, 0.0)

    def init(self, key: Array, params: Any = None) -> Runner:
        params_key, environment_key, key = jax.random.split(key, 3)
        observations, states = self.mix.reset(
            jax.random.split(environment_key, self.lanes)
        )
        maps = observations.feature_maps
        if params is None:
            params = self.model.init(
                params_key,
                maps[:1],
                jnp.zeros((1, self.capacity), jnp.int32),
                jnp.zeros((1, self.capacity, self.model.widths.padded), jnp.bool_),
            )
        return Runner(
            params=params,
            opt_state=self.optimizer.init(params),
            env_states=states,
            feature_maps=maps,
            key=key,
            episode_return=jnp.zeros(self.rows, jnp.float32),
            episode_length=jnp.zeros(self.rows, jnp.int32),
        )

    def collect(self, runner: Runner) -> tuple[Runner, Trajectory, dict[str, Array]]:
        lane_rows = jnp.asarray(self.layout.lane_rows)
        weights = jnp.asarray(self.config.reward_weights, jnp.float32)
        compute_params = folded_params(self.model, runner.params)

        def cycle(runner: Runner, _: None) -> tuple[Runner, Any]:
            key, step_key = jax.random.split(runner.key)
            step = _act(
                self.layout,
                self.model,
                compute_params,
                runner.env_states,
                runner.feature_maps,
                step_key,
                self.config.slot_limit,
                self.config.chunk_slots,
            )
            decision, done = step.decision, step.done
            reward = step.infos["reward_components"] @ weights
            episode_return = runner.episode_return + reward
            episode_length = runner.episode_length + 1
            stats = {
                "episodes": jnp.sum(done, dtype=jnp.int32),
                "episode_return_sum": jnp.sum(jnp.where(done, episode_return, 0.0)),
                "episode_length_sum": jnp.sum(
                    jnp.where(done, episode_length, 0), dtype=jnp.int32
                ),
                "outcomes": self.layout.per_group(
                    _outcomes(done, step.infos["winner"], step.players)
                ),
                "overflowed_episodes": jnp.sum(
                    done & step.infos["spawn_overflowed"] & lane_rows, dtype=jnp.int32
                ),
                "invalid_draws": jnp.sum(step.invalid, dtype=jnp.int32),
                "unselected_slots": jnp.sum(decision.unselected, dtype=jnp.int32),
            }
            transition = Trajectory(
                boards=self.boards.stored(runner.feature_maps),
                cells=decision.cells.astype(self.boards.cell_dtype),
                mask=pack_mask(self.model.widths, decision.rows),
                actions=pack_actions(self.model.widths, decision.selected),
                log_prob=decision.log_prob,
                value=decision.value,
                reward=reward,
                done=done,
            )
            following = runner._replace(
                env_states=step.states,
                feature_maps=step.observations.feature_maps,
                key=key,
                episode_return=jnp.where(done, 0.0, episode_return),
                episode_length=jnp.where(done, 0, episode_length),
            )
            return following, (transition, stats)

        runner, (trajectory, stats) = jax.lax.scan(
            cycle, runner, None, length=self.config.num_steps
        )
        return runner, trajectory, jax.tree.map(lambda leaf: leaf.sum(0), stats)

    def _loss(self, params: Any, products: Sequence[Array], batch: tuple[Trajectory, Array, Array]) -> Any:
        trajectory, advantages, returns = batch
        config = self.config
        context, value = self.model.apply(
            params, biased(self.model, params, products), method=SlotActorCritic.context
        )
        log_prob, entropy = live_slot_terms(
            self.model, params, context, trajectory, config.chunk_slots
        )
        return ppo_loss(
            log_prob,
            value,
            entropy,
            trajectory.log_prob,
            trajectory.value,
            advantages,
            returns,
            clip_coef=config.clip_coef,
            ent_coef=config.ent_coef,
            vf_coef=config.vf_coef,
        )

    def learn(self, runner: Runner, trajectory: Trajectory) -> tuple[Runner, dict[str, Array]]:
        config = self.config
        advantages, returns = gae(
            trajectory.reward,
            trajectory.value,
            trajectory.done,
            critic(
                self.model,
                folded_params(self.model, runner.params),
                runner.feature_maps,
            ),
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        steps, flat_advantages, flat_returns = jax.tree.map(
            lambda leaf: leaf.reshape((self.batch_size, *leaf.shape[2:])),
            (trajectory._replace(boards=None), advantages, returns),
        )
        microbatches = config.minibatch_rows // config.microbatch
        places = self.boards.places(config.num_steps)

        def gradient(compute_params: Any, indices: Array, normalized: Array, placed: Array | None, total: Array | None = None) -> Any:
            batch = (
                jax.tree.map(lambda leaf: leaf[indices], steps)._replace(
                    boards=self.boards.taken(trajectory.boards, indices, placed)
                ),
                normalized,
                flat_returns[indices],
            )
            fold = self.model.fold
            if fold.capacity:
                columns, depth = fold.listed_columns(
                    *(
                        self.boards.entries(trajectory.boards, placed)
                        if self.boards.listed
                        else fold.occupied(batch[0].boards)
                    )
                )
                products = gathered_products(
                    self.model, compute_params, columns, depth
                )
            else:
                inputs = fold.inputs(
                    unpack_maps(self.model.widths, batch[0].boards),
                    DTYPES[self.model.dtype],
                )
                products = first_products(self.model, compute_params, inputs)
            (grads, cotangents), info = jax.grad(
                self._loss, argnums=(0, 1), has_aux=True
            )(
                {"params": compute_params["params"]},
                products,
                batch,
            )
            cotangent = jnp.concatenate(cotangents, axis=-1)
            first = {
                "kernel": fold.gradient(
                    columns,
                    depth,
                    cotangent,
                    jnp.zeros((fold.columns, cotangent.shape[-1]), jnp.float32)
                    if total is None
                    else total,
                )
                if fold.capacity
                else jax.lax.dot_general(
                    inputs,
                    cotangent,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ),
                "constant": jnp.sum(cotangent, axis=0, dtype=jnp.float32),
            }
            grads = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), grads)
            return {**grads, "first": first}, info

        def minibatch(carry: Any, part: tuple[Array, Array | None]) -> tuple[Any, tuple[LossInfo, GradientInfo]]:
            params, opt_state = carry
            indices, placed = part
            compute_params = folded_params(self.model, params, LOSS_EXACT_LAYERS)
            normalized = normalized_advantages(flat_advantages[indices])
            if microbatches == 1:
                grads, info = gradient(compute_params, indices, normalized, placed)
            else:

                def accumulate(total: Any, part: tuple[Array, Array, Array | None]) -> Any:
                    if not self.model.fold.capacity:
                        grads, info = gradient(compute_params, *part)
                        return jax.tree.map(jnp.add, total, grads), info
                    grads, info = gradient(
                        compute_params, *part, total["first"]["kernel"]
                    )
                    summed = jax.tree.map(jnp.add, total, grads)
                    first = {**summed["first"], "kernel": grads["first"]["kernel"]}
                    return {**summed, "first": first}, info

                grads, parts = jax.lax.scan(
                    accumulate,
                    jax.tree.map(
                        lambda leaf: jnp.zeros(leaf.shape, jnp.float32), compute_params
                    ),
                    jax.tree.map(
                        lambda part: part.reshape(microbatches, -1),
                        (indices, normalized, placed),
                    ),
                )
                grads = jax.tree.map(lambda leaf: leaf / microbatches, grads)
                info = jax.tree.map(lambda leaf: leaf.mean(0), parts)
            grads = unfolded_grads(self.model, params, grads)
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            gradients = gradient_info(
                grads, max_grad_norm=config.max_grad_norm, adam_eps=config.adam_eps
            )
            return (optax.apply_updates(params, updates), opt_state), (info, gradients)

        def epoch(carry: Any, _: None) -> tuple[Any, tuple[LossInfo, GradientInfo]]:
            params, opt_state, key = carry
            key, order_key = jax.random.split(key)
            order = jax.random.permutation(order_key, self.batch_size).reshape(
                config.num_minibatches, config.minibatch_rows
            )
            (params, opt_state), info = jax.lax.scan(
                minibatch,
                (params, opt_state),
                (order, None if places is None else places[order]),
            )
            return (params, opt_state, key), info

        (params, opt_state, key), (info, gradients) = jax.lax.scan(
            epoch,
            (runner.params, runner.opt_state, runner.key),
            None,
            length=config.update_epochs,
        )
        target, predicted = returns.reshape(-1), trajectory.value.reshape(-1)
        spread = jnp.var(target)
        metrics = {
            name: leaf.mean()
            for name, leaf in {**info._asdict(), **gradients._asdict()}.items()
        }
        metrics["non_finite"] = sum(
            (~jnp.isfinite(leaf)).sum(dtype=jnp.int32) for leaf in jax.tree.leaves(info)
        )
        metrics["explained_variance"] = jnp.where(
            spread == 0, jnp.nan, 1.0 - jnp.var(target - predicted) / spread
        )
        return runner._replace(params=params, opt_state=opt_state, key=key), metrics

    def _evaluated(self, evaluation: Evaluation, roster: bool, run: Array, number: Array) -> Callable[[Any, Array], None]:
        def play(params: Any, key: Array) -> None:
            outcomes, recording, lengths = evaluation.play(params, key)
            flag = jnp.bool_(roster)
            jax.debug.callback(
                functools.partial(self.host, "evaluation"),
                run,
                number,
                {"outcomes": outcomes, "roster": flag},
            )
            if recording is not None:
                jax.debug.callback(
                    functools.partial(self.host, "recording"),
                    run,
                    number,
                    {"recording": recording, "lengths": lengths, "roster": flag},
                )

        return play

    def initial_params(self) -> Any:
        if not self.config.init_params:
            return None
        params = load_params(Path(self.config.init_params))[0]
        expected = jax.eval_shape(self.init, jax.random.key(0)).params
        if jax.tree.structure(params) != jax.tree.structure(expected) or any(
            np.shape(leaf) != spec.shape
            for leaf, spec in zip(
                jax.tree.leaves(params), jax.tree.leaves(expected), strict=True
            )
        ):
            raise ConfigError(
                f"init_params={self.config.init_params!r} does not fit this network and map"
            )
        return jax.tree.map(
            lambda leaf, spec: jnp.asarray(leaf, spec.dtype), params, expected
        )

    def train(self, key: Array, params: Any = None) -> Result:
        run = jax.random.key_data(key)
        key, eval_root, roster_root = jax.random.split(key, 3)
        runner = self.init(key, params)
        period, last = self.config.eval_period, self.num_updates

        def update(runner: Runner, index: Array) -> tuple[Runner, dict[str, Array]]:
            runner, trajectory, stats = self.collect(runner)
            runner, metrics = self.learn(runner, trajectory)
            config = self.config
            schedule = index * config.update_epochs * config.num_minibatches
            metrics = {
                **metrics,
                **stats,
                "learning_rate": jnp.asarray(
                    self._learning_rate(schedule), jnp.float32
                ),
            }
            number = index + 1
            jax.debug.callback(
                functools.partial(self.host, "update"), run, number, metrics
            )
            if self.evaluation is not None:
                due = (number % period == 0) | (number == last)
                jax.lax.cond(
                    due,
                    self._evaluated(self.evaluation, False, run, number),
                    lambda *_: None,
                    runner.params,
                    jax.random.fold_in(eval_root, number),
                )
                if self.roster is not None:
                    due &= ((number // period) % self.config.roster_every == 0) | (
                        number == last
                    )
                    jax.lax.cond(
                        due,
                        self._evaluated(self.roster, True, run, number),
                        lambda *_: None,
                        runner.params,
                        jax.random.fold_in(roster_root, number),
                    )
            return runner, metrics

        runner, metrics = jax.lax.scan(
            update, runner, jnp.arange(self.num_updates, dtype=jnp.int32)
        )
        final = jax.random.key_data(jax.random.fold_in(eval_root, self.num_updates))
        return Result(params=runner.params, eval_key=final, metrics=metrics)


def make_train(config: Config, host: Host | None = None) -> Callable[..., Result]:
    return Training(config, host).train


def compiled(function: Callable[..., Any]) -> Any:
    return jax.jit(
        function, compiler_options=dict(nanorts.RECOMMENDED_COMPILER_OPTIONS)
    )


def save_params(path: Path, params: Any, config: Config, update: int, key: np.ndarray) -> Path:
    payload = {
        "params": flax.serialization.to_state_dict(jax.device_get(params)),
        "config": plain(config),
        "update": int(update),
        "key": np.asarray(key, np.uint32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(flax.serialization.msgpack_serialize(payload))
    return path


def load_params(path: Path) -> tuple[Any, Config, int, np.ndarray]:
    payload = flax.serialization.msgpack_restore(Path(path).read_bytes())
    stored = {
        name: value
        for name, value in payload["config"].items()
        if name not in REMOVED_VIDEO_KEYS
    }
    config = _replaced(Config(), stored)
    return payload["params"], config, int(payload["update"]), np.asarray(payload["key"])


def _group_names(config: Config) -> list[str]:
    names: list[str] = []
    for group in config.groups:
        name = group.opponent
        names.append(name if name not in names else f"{name}-{len(names)}")
    return names


def _case_rows(cases: Sequence[tuple[str, str]], counts: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "opponent": opponent,
            "seat": seat,
            "games": int(row.sum()),
            **{name: int(value) for name, value in zip(OUTCOMES, row, strict=True)},
        }
        for (opponent, seat), row in zip(cases, counts, strict=True)
    ]


def _pooled(rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    pooled: dict[str, tuple[int, int]] = {}
    for row in rows:
        wins, games = pooled.get(row["opponent"], (0, 0))
        pooled[row["opponent"]] = (wins + row["wins"], games + row["games"])
    return pooled


def beats_required(config: Config, rows: Sequence[Mapping[str, Any]]) -> bool:
    pooled = _pooled(rows)
    return all(
        opponent in pooled
        and pooled[opponent][0] >= criterion_wins(pooled[opponent][1])
        for opponent in config.required_opponents
    )


def _wandb_run(config: Config, directory: Path, name: str, job_type: str) -> Any:
    import wandb

    return wandb.init(
        project=config.wandb_project,
        entity=config.wandb_entity or os.environ.get("WANDB_ENTITY") or None,
        mode=cast(Literal["online", "offline", "disabled"], config.wandb_mode),
        name=name,
        group=config.wandb_group or None,
        job_type=job_type,
        config=plain(config),
        dir=str(directory),
    )


class _Host:
    def __init__(self, config: Config, directory: Path) -> None:
        self.config = config
        self.directory = directory
        self.names = _group_names(config)
        self.lock = threading.Lock()
        self.file = (directory / "metrics.jsonl").open("w")
        self.previous: float | None = None
        self.criterion: float | None = None
        self.printed = 0.0
        self.worker = video_files.Worker() if config.videos else None
        self.game = _video_game(config)
        self.look = video_files.Look(*(getattr(config, key) for key in VIDEO_KEYS))
        self.seat = int(_lane_seats(config)[0])
        self.run: Any = None
        if config.wandb_mode != "disabled":
            self.run = _wandb_run(config, directory, config.run_name, "train")
            self.run.define_metric("learner_steps")
            self.run.define_metric("*", step_metric="learner_steps")

    def __call__(self, event: str, run: Any, update: Any, values: Any) -> None:
        del run
        if event == "update":
            self._update(int(update), values)
        elif event == "evaluation":
            self._evaluation(int(update), values)
        else:
            self._hand_over(int(update), values)
        if self.worker is not None:
            self._log_answers(self.worker.answers())

    def _log(self, update: int, logged: Mapping[str, Any]) -> None:
        if self.run is not None:
            with self.lock:
                steps = update * self.config.batch_size
                self.run.log({"learner_steps": steps, **logged})

    def _record(self, record: dict[str, Any], logged: Mapping[str, Any]) -> None:
        with self.lock:
            self.file.write(json.dumps(record) + "\n")
            self.file.flush()
        self._log(record["update"], logged)

    def _update(self, update: int, values: Mapping[str, np.ndarray]) -> None:
        now = time.monotonic()
        previous, self.previous = self.previous, now
        logged: dict[str, Any] = {
            f"losses/{name}": float(values[name])
            for name in (*LOSSES, "explained_variance")
        }
        for name in GRADIENTS:
            logged[f"gradients/{name}"] = float(values[name])
        logged["charts/learning_rate"] = float(values["learning_rate"])
        for name in (
            "episodes",
            "invalid_draws",
            "unselected_slots",
            "overflowed_episodes",
            "non_finite",
        ):
            logged[f"charts/{name}"] = int(values[name])
        if episodes := int(values["episodes"]):
            returns = float(values["episode_return_sum"])
            logged["charts/episodic_return"] = returns / episodes
            logged["charts/episodic_length"] = (
                int(values["episode_length_sum"]) / episodes
            )
        if previous is not None:
            logged["charts/sps"] = self.config.batch_size / (now - previous)
            cycles = self.config.lanes * self.config.num_steps
            logged["charts/env_cycles_per_second"] = cycles / (now - previous)
        for name, row in zip(self.names, values["outcomes"], strict=True):
            for outcome, count in zip(OUTCOMES, row, strict=True):
                logged[f"train/{name}/{outcome}"] = int(count)
            if ended := int(row.sum()):
                logged[f"train/{name}/win_rate"] = int(row[0]) / ended
        record = {
            "event": "update",
            "update": update,
            "learner_steps": update * self.config.batch_size,
            "time": now - PROCESS_START,
            **logged,
        }
        self._record(record, logged)
        if now - self.printed > 10 or update == self.config.updates:
            self.printed = now
            print(
                f"update {update}/{self.config.updates} "
                f"steps {record['learner_steps']} "
                f"{logged.get('charts/sps', float('nan')):.0f} sps "
                f"return {logged.get('charts/episodic_return', float('nan')):.2f}",
                flush=True,
            )

    def _evaluation(self, update: int, values: Mapping[str, Any]) -> None:
        now = time.monotonic()
        roster = bool(values["roster"])
        cases = evaluation_cases(self.config, roster=roster)
        rows = _case_rows(cases, np.asarray(values["outcomes"]))
        record: dict[str, Any] = {
            "event": "evaluation",
            "update": update,
            "learner_steps": update * self.config.batch_size,
            "time": now - PROCESS_START,
            "roster": roster,
            "cases": rows,
            "beats_required": False if roster else beats_required(self.config, rows),
        }
        scope = "roster" if roster else "eval"
        logged: dict[str, Any] = {f"{scope}/beats_required": record["beats_required"]}
        for row in rows:
            win_rate = row["wins"] / row["games"]
            logged[f"{scope}/{row['opponent']}/{row['seat']}/win_rate"] = win_rate
        for opponent, (wins, games) in _pooled(rows).items():
            logged[f"{scope}/{opponent}/win_rate"] = wins / games
        if record["beats_required"] and self.criterion is None:
            self.criterion = record["time_to_criterion"] = record["time"]
            logged["eval/time_to_criterion"] = record["time"]
        self._record(record, logged)
        summary = " ".join(
            f"{opponent} {wins}/{games}"
            for opponent, (wins, games) in _pooled(rows).items()
        )
        print(f"{scope} after update {update}: {summary}", flush=True)
        if self.config.stop_at_criterion and record["beats_required"]:
            print("every required opponent beaten; stopping", flush=True)
            self.close({"stopped_at_criterion": True})
            os._exit(0)

    def _hand_over(self, update: int, values: Mapping[str, Any]) -> None:
        if self.worker is None:
            return
        roster = bool(values["roster"])
        opponents = video_opponents(self.config, roster=roster)
        directory = self.directory / "videos"
        directory.mkdir(parents=True, exist_ok=True)
        clips = tuple(
            video_files.Video(
                opponent,
                int(length),
                directory
                / f"{update:06d}-{'roster-' if roster else ''}{opponent}.{self.look.container}",
            )
            for opponent, length in zip(opponents, np.asarray(values["lengths"]), strict=True)
        )
        self._log_answers(
            self.worker.submit(
                values["recording"]._asdict(),
                update=update,
                roster=roster,
                seat=self.seat,
                game=self.game,
                look=self.look,
                videos=clips,
            )
        )

    def _log_answers(self, answers: Sequence[video_files.Answer]) -> None:
        for job, error in answers:
            scope = "videos/roster" if job.roster else "videos"
            if error is not None:
                print(f"warning: no {scope} of update {job.update}: {error}", flush=True)
            elif self.run is not None:
                import wandb

                self._log(
                    job.update,
                    {
                        f"{scope}/{video.opponent}": wandb.Video(
                            str(video.path),
                            caption=f"update {job.update}",
                            format=job.look.container,
                        )
                        for video in job.videos
                    },
                )

    def close(self, summary: Mapping[str, Any]) -> None:
        if self.worker is not None:
            self._log_answers(self.worker.close())
        self.file.close()
        if self.run is not None:
            for name, value in summary.items():
                self.run.summary[name] = value
            if self.criterion is not None:
                self.run.summary["time_to_criterion"] = self.criterion
            self.run.finish()


def _video_game(config: Config) -> video_files.Game:
    return video_files.Game(PACKAGE, config.map, config.utt, config.max_cycles)


def train(config: Config) -> Path:
    draws_videos = config.videos and config.eval_every > 0
    if draws_videos and (refusal := video_files.encoder_refusal(config.video_container)):
        raise ConfigError(refusal)
    check = (
        video_files.AssetSetCheck(_video_game(config), config.video_asset_set)
        if draws_videos
        else None
    )
    if jax.default_backend() == "gpu":
        kernels.only()
    if check is not None and (refusal := check.refusal()):
        raise ConfigError(f"video_asset_set={config.video_asset_set!r} is refused: {refusal}")
    if config.eval_every and config.roster_every and not roster_runs():
        print(
            "the roster evaluation runs on CUDA's Kernel path only and is "
            "skipped: the kernels are off or unavailable",
            flush=True,
        )
    if not config.run_name:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        config = dataclasses.replace(
            config,
            run_name=f"nanorts-{config.lanes}-s{config.seed}-{stamp}",
        )
    directory = Path(config.output_dir) / config.run_name
    directory.mkdir(parents=True, exist_ok=True)
    host = _Host(config, directory)
    training = Training(config, host)
    for name, values in (("config", plain(config)), ("derived", training.describe())):
        (directory / f"{name}.yaml").write_text(yaml.safe_dump(values, sort_keys=False))
    started = time.monotonic()
    initial = training.initial_params()
    result = jax.device_get(
        compiled(training.train)(jax.random.key(config.seed), initial)
    )
    seconds = time.monotonic() - started
    save_params(
        directory / "params.msgpack",
        result.params,
        config,
        training.num_updates,
        result.eval_key,
    )
    peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    host.close({"run_seconds": seconds, "peak_device_bytes": peak})
    print(f"trained {training.num_updates} updates in {seconds:.0f} s: {directory}")
    return directory


def evaluate_params(path: Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    if jax.default_backend() == "gpu":
        kernels.only()
    params, config, update, key = load_params(path)
    config = override(config, overrides)
    evaluation = Evaluation(config, roster=False, videos=False)
    counts = compiled(lambda params, key: evaluation.play(params, key)[0])(
        params, jax.random.wrap_key_data(jnp.asarray(key))
    )
    rows = _case_rows(evaluation.cases, np.asarray(counts))
    table = {"params": str(path), "update": update, "rows": rows}
    Path(path).with_suffix(".evaluation.json").write_text(json.dumps(table, indent=2))
    if config.wandb_mode != "disabled":
        import wandb

        run = _wandb_run(
            config, Path(path).parent, f"{config.run_name}-evaluate", "evaluate"
        )
        columns: list[str | int] = list(rows[0])
        data = [[row[str(column)] for column in columns] for row in rows]
        run.log({"evaluation": wandb.Table(columns=columns, data=data)})
        run.finish()
    for row in rows:
        print(
            f"{row['opponent']:>16} {row['seat']}: {row['wins']} won, "
            f"{row['draws']} drawn, {row['losses']} lost of {row['games']}"
        )
    return table


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m baselines.ppo_nanorts")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train from the defaults")
    training.add_argument("overrides", nargs="*", metavar="key=value")
    evaluation = commands.add_parser("evaluate", help="evaluate saved parameters")
    evaluation.add_argument("params", type=Path)
    evaluation.add_argument("overrides", nargs="*", metavar="key=value")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "train":
            train(load_config(arguments.overrides))
        else:
            evaluate_params(arguments.params, arguments.overrides)
    except ConfigError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
