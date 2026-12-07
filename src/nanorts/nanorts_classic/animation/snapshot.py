from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from nanorts.nanorts_classic.model import KIND_ABSENT, State

if TYPE_CHECKING:
    from jax import Array


class Snapshot(NamedTuple):
    birth: Array | np.ndarray
    unit_type: Array | np.ndarray
    owner: Array | np.ndarray
    cell: Array | np.ndarray
    hit_points: Array | np.ndarray
    carried_resources: Array | np.ndarray
    pending_kind: Array | np.ndarray
    pending_direction: Array | np.ndarray
    pending_target_cell: Array | np.ndarray
    pending_produced_type: Array | np.ndarray
    pending_issued_at: Array | np.ndarray
    pending_completes_at: Array | np.ndarray
    time: Array | np.ndarray
    next_birth: Array | np.ndarray


class Unit(NamedTuple):
    birth: int
    unit_type: int
    owner: int
    cell: int
    hit_points: int
    carried_resources: int
    pending_kind: int
    pending_direction: int
    pending_target_cell: int
    pending_produced_type: int
    pending_issued_at: int
    pending_completes_at: int


def snapshot(state: State) -> Snapshot:
    return Snapshot(*(getattr(state, name) for name in Snapshot._fields))


def consecutive(was: Snapshot | None, now: Snapshot) -> bool:
    return was is not None and int(now.time) == int(was.time) + 1


def finished(was: Snapshot, now: Snapshot) -> Snapshot:
    done = np.asarray(was.pending_completes_at) == np.asarray(now.time)
    return was._replace(pending_kind=np.where(done, KIND_ABSENT, np.asarray(was.pending_kind)))


def units(leaves: Snapshot) -> dict[int, Unit]:
    live = np.flatnonzero(np.asarray(leaves.birth) >= 0)
    columns = (np.asarray(getattr(leaves, name))[live].tolist() for name in Unit._fields)
    return {row[0]: Unit(*row) for row in zip(*columns, strict=True)}
