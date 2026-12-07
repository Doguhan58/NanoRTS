from __future__ import annotations

import atexit
import importlib
import importlib.util
import itertools
import math
import multiprocessing
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np

CONTAINERS: Final[tuple[str, ...]] = ("gif", "mp4")
GIF_TICK_MS: Final[int] = 10
GIF_SHORTEST_FRAME_MS: Final[int] = 20
_MP4_EXTRA: Final[str] = "video"
_MP4_LEAST_WIDTH: Final[int] = 512
_MP4_LEAST_ZOOM: Final[int] = 2

_MP4_CODEC: Final[str] = "libx264"
_MP4_OPTIONS: Final[Mapping[str, str]] = {"crf": "23", "preset": "fast"}
_MP4_PIXEL_FORMAT: Final[str] = "yuv420p"
_MP4_COLOUR_SPACE_SMPTE_170M: Final[int] = 6
_MP4_COLOUR_RANGE_LIMITED: Final[int] = 1
_MP4_RATE_DENOMINATOR: Final[int] = 1000

_JOB_FAILURES: Final[tuple[type[Exception], ...]] = (
    OSError,
    ValueError,
    LookupError,
    RuntimeError,
    TypeError,
    ArithmeticError,
    AssertionError,
    MemoryError,
)
_WORKER_ENVIRONMENT: Final[Mapping[str, str]] = {
    "JAX_PLATFORMS": "cpu",
    "CUDA_VISIBLE_DEVICES": "",
    "PYGAME_HIDE_SUPPORT_PROMPT": "1",
}


class Game(NamedTuple):
    edition: str
    map: str
    utt: str
    max_cycles: int


class Look(NamedTuple):
    cycles_per_second: float
    frames_per_cycle: int
    container: str
    zoom: int
    asset_set: str


class Video(NamedTuple):
    opponent: str
    length: int
    path: Path


class Job(NamedTuple):
    number: int
    record: Path
    update: int
    roster: bool
    seat: int
    game: Game
    look: Look
    videos: tuple[Video, ...]


class Answer(NamedTuple):
    job: Job
    error: str | None


def frame_ms(cycles_per_second: float, frames_per_cycle: int) -> float:
    return 1000 / (cycles_per_second * frames_per_cycle)


def gif_stores(milliseconds: float) -> bool:
    ticks = milliseconds / GIF_TICK_MS
    return milliseconds >= GIF_SHORTEST_FRAME_MS and math.isclose(ticks, round(ticks))


def encoder_refusal(container: str) -> str | None:
    if container != "mp4" or importlib.util.find_spec("av") is not None:
        return None
    return (
        f"video_container='mp4' needs the av package, which the optional extra "
        f"{_MP4_EXTRA!r} installs: uv sync --extra {_MP4_EXTRA}"
    )


class AssetSetCheck:
    def __init__(self, game: Game, asset_set: str) -> None:
        self.connection, self.process = _spawned(
            _check_asset_set, (game, asset_set), "nanorts-asset-set-check"
        )

    def refusal(self) -> str | None:
        try:
            refusal = self.connection.recv()
        except EOFError:
            refusal = None
        self.process.join()
        self.connection.close()
        if refusal is None and self.process.exitcode:
            return f"the Asset set check ended with exit code {self.process.exitcode}"
        return refusal


class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: Any = None
        self.connection: Any = None
        self.directory: Path | None = None
        self.pending: dict[int, Job] = {}
        self.submitted = 0
        self.ended: str | None = None

    def submit(self, record: Mapping[str, Any], *, update: int, roster: bool, seat: int, game: Game, look: Look, videos: tuple[Video, ...]) -> list[Answer]:
        with self.lock:
            number, self.submitted = self.submitted, self.submitted + 1
            job = Job(number, Path(), update, roster, seat, game, look, videos)
            if self.ended is not None:
                return [Answer(job, self.ended)]
            try:
                if self.process is None:
                    self._start()
                job = job._replace(record=_saved(record, self.directory))
            except OSError as error:
                return [Answer(job, f"the record was not handed over: {error}")]
            self.pending[number] = job
            try:
                self.connection.send(job)
            except OSError:
                return self._lost()
            return self._received(wait=False)

    def answers(self) -> list[Answer]:
        with self.lock:
            return self._received(wait=False) if self.pending else []

    def close(self) -> list[Answer]:
        with self.lock:
            if self.process is None:
                return []
            answers = []
            if self.ended is None:
                try:
                    self.connection.send(None)
                except OSError:
                    answers = self._lost()
            answers += self._received(wait=True)
            self.process.join()
            self.connection.close()
            shutil.rmtree(self.directory, ignore_errors=True)
            return answers

    def _start(self) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="nanorts-videos-"))
        atexit.register(shutil.rmtree, self.directory, ignore_errors=True)
        self.connection, self.process = _spawned(_work, (), "nanorts-videos", duplex=True)

    def _received(self, *, wait: bool) -> list[Answer]:
        answers = []
        while self.pending:
            try:
                if not wait and not self.connection.poll():
                    break
                number, error = self.connection.recv()
            except (EOFError, OSError):
                return answers + self._lost()
            job = self.pending.pop(number)
            job.record.unlink(missing_ok=True)
            answers.append(Answer(job, error))
        return answers

    def _lost(self) -> list[Answer]:
        self.process.join(timeout=10)
        self.ended = f"the video worker ended with exit code {self.process.exitcode}"
        answers = [Answer(job, self.ended) for job in self.pending.values()]
        for job in self.pending.values():
            job.record.unlink(missing_ok=True)
        self.pending.clear()
        return answers


def _spawned(target: Callable[..., None], args: tuple[Any, ...], name: str, *, duplex: bool = False) -> tuple[Any, Any]:
    context = multiprocessing.get_context("spawn")
    connection, child = context.Pipe(duplex=duplex)
    process = context.Process(target=target, args=(*args, child), name=name, daemon=True)
    process.start()
    child.close()
    return connection, process


def _saved(record: Mapping[str, Any], directory: Path) -> Path:
    descriptor, name = tempfile.mkstemp(prefix="record-", suffix=".npz", dir=directory)
    path = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            np.savez(file, **{key: np.asarray(leaf) for key, leaf in record.items()})
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path


def _hide_card() -> None:
    os.environ.update(_WORKER_ENVIRONMENT)
    import jax

    jax.config.update("jax_platforms", _WORKER_ENVIRONMENT["JAX_PLATFORMS"])


def _check_asset_set(game: Game, asset_set: str, connection: Any) -> None:
    _hide_card()
    animation = importlib.import_module(f"{game.edition}.animation")
    try:
        _prepared(game, asset_set, swap=False)
    except animation.AssetSetError as error:
        connection.send(str(error))
    else:
        connection.send(None)
    connection.close()


def _work(connection: Any) -> None:
    _hide_card()
    prepared: dict[tuple[Game, str, bool], Any] = {}
    while True:
        try:
            job = connection.recv()
        except EOFError:
            return
        if job is None:
            return
        try:
            _draw(job, prepared)
        except _JOB_FAILURES as error:
            connection.send((job.number, f"{type(error).__name__}: {error}"))
        else:
            connection.send((job.number, None))


def _prepared(game: Game, asset_set: str, *, swap: bool) -> Any:
    content = importlib.import_module(f"{game.edition}.content")
    model = importlib.import_module(f"{game.edition}.model")
    animation = importlib.import_module(f"{game.edition}.animation")
    scenario = content.map_name_to_scenario(
        game.map, utt=model.UnitTypeTableVersion(game.utt), max_cycles=game.max_cycles
    )
    return animation.prepare_assets(scenario, asset_set, swap_owner_colours=swap)


def _draw(job: Job, prepared: dict[tuple[Game, str, bool], Any]) -> None:
    animation = importlib.import_module(f"{job.game.edition}.animation")
    look = job.look
    swap = job.seat == 1
    key = (job.game, look.asset_set, swap)
    if key not in prepared:
        prepared[key] = _prepared(job.game, look.asset_set, swap=swap)
    with np.load(job.record) as record:
        recording = animation.Snapshot(*(record[name] for name in animation.Snapshot._fields))
    zoom = look.zoom or _automatic_zoom(look.container, prepared[key])
    for row, video in enumerate(job.videos):
        game = animation.Snapshot(*(leaf[row, : video.length + 1] for leaf in recording))
        frames = animation.replay(
            prepared[key], game, look.cycles_per_second, look.frames_per_cycle, zoom
        )
        _WRITERS[look.container](video.path, frames, look)


def _automatic_zoom(container: str, assets: Any) -> int:
    if container == "mp4":
        return max(
            _MP4_LEAST_ZOOM, math.ceil(_MP4_LEAST_WIDTH / (assets.width * assets.cell))
        )
    return 1


def _write_gif(path: Path, frames: Iterator[np.ndarray], look: Look) -> None:
    from PIL import Image

    first = Image.fromarray(next(frames))
    first.save(
        path,
        format="GIF",
        save_all=True,
        append_images=(Image.fromarray(frame) for frame in frames),
        duration=round(frame_ms(look.cycles_per_second, look.frames_per_cycle)),
        loop=0,
    )


def _write_mp4(path: Path, frames: Iterator[np.ndarray], look: Look) -> None:
    import av

    rate = Fraction(look.cycles_per_second * look.frames_per_cycle).limit_denominator(
        _MP4_RATE_DENOMINATOR
    )
    first = next(frames)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(
            _MP4_CODEC,
            rate=rate,
            options=dict(_MP4_OPTIONS),
            width=first.shape[1],
            height=first.shape[0],
        )
        stream.pix_fmt = _MP4_PIXEL_FORMAT
        context = stream.codec_context
        context.time_base = 1 / rate
        context.thread_count = 1
        context.colorspace = _MP4_COLOUR_SPACE_SMPTE_170M
        context.color_range = _MP4_COLOUR_RANGE_LIMITED
        for index, frame in enumerate(itertools.chain((first,), frames)):
            picture = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(
                format=_MP4_PIXEL_FORMAT, interpolation="AREA", threads=1
            )
            picture.pts = index
            container.mux(stream.encode(picture))
        container.mux(stream.encode())


_WRITERS: Final[Mapping[str, Callable[[Path, Iterator[np.ndarray], Look], None]]] = {
    "gif": _write_gif,
    "mp4": _write_mp4,
}
