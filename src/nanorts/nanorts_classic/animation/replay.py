from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Final

import numpy as np

from nanorts.nanorts_classic.animation.assets import AnimationAssets
from nanorts.nanorts_classic.animation.frame import draw, whole_number
from nanorts.nanorts_classic.animation.scene import Scene, advance, settled_at
from nanorts.nanorts_classic.animation.snapshot import Snapshot, finished

_LONGEST_HOLD_MS: Final[int] = 500


def replay(assets: AnimationAssets, snapshots: Snapshot, cycles_per_second: float = 20, frames_per_cycle: int = 1, zoom: int = 1) -> Iterator[np.ndarray]:
    frames_per_cycle, zoom = whole_number(frames_per_cycle, "frames_per_cycle"), whole_number(zoom, "zoom")
    if not cycles_per_second > 0:
        raise ValueError(f"cycles_per_second must be positive, got {cycles_per_second!r}")
    return _frames(assets, Snapshot(*(np.asarray(leaf) for leaf in snapshots)), cycles_per_second * frames_per_cycle, frames_per_cycle, zoom)


def _frames(assets: AnimationAssets, recording: Snapshot, frames_per_second: float, frames_per_cycle: int, zoom: int) -> Iterator[np.ndarray]:
    scene = Scene()
    was, now = None, _cycle(recording, 0)
    yield draw(assets, was, now, 1.0, 0.0, scene, zoom=zoom)
    last = (len(recording.time) - 1) * frames_per_cycle
    for index in range(1, last + 1):
        before, step = divmod(index - 1, frames_per_cycle)
        was, now = _cycle(recording, before), _cycle(recording, before + 1)
        presentation_ms = index * 1000 / frames_per_second
        if step + 1 == frames_per_cycle:
            scene = advance(assets, was, now, presentation_ms, scene)
        yield draw(assets, was, now, (step + 1) / frames_per_cycle, presentation_ms, scene, zoom=zoom)
    for index in range(last + 1, last + 1 + _held_frames(assets, scene, last * 1000 / frames_per_second, frames_per_second)):
        yield draw(assets, finished(was, now), now, 1.0, index * 1000 / frames_per_second, scene, zoom=zoom)


def _held_frames(assets: AnimationAssets, scene: Scene, ending_ms: float, frames_per_second: float) -> int:
    running_ms = settled_at(assets, scene) - ending_ms
    if running_ms <= 0:
        return 0
    return min(math.ceil(running_ms * frames_per_second / 1000), math.floor(_LONGEST_HOLD_MS * frames_per_second / 1000))


def _cycle(recording: Snapshot, index: int) -> Snapshot:
    return Snapshot(*(leaf[index] for leaf in recording))
