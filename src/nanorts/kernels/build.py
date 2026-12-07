from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

import jax

PACKAGE = Path(__file__).resolve().parents[1]

_NVCC_DISTRIBUTION = "nvidia-cuda-nvcc"
_NVCC = "nvidia/cu13/bin/nvcc"

_FLAGS = (
    "-std=c++17",
    "-O3",
    "-cudart",
    "static",
    "-shared",
    "-Xcompiler",
    "-fPIC",
    "--threads",
    "0",
    "--no-device-link",
)

_FORMAT = "nanorts-kernels/3"
_OBJECT_FORMAT = "nanorts-kernel-object/1"

_LIBRARY = "libnanorts_kernels.so"
_RECORD = "build.json"
_OBJECTS = "objects"

_CACHE_VARIABLE = "NANORTS_KERNEL_CACHE"

_BUILD_ID_HEADER = "nanorts_build_id.h"

_TIMEOUT_SECONDS = 600


class KernelBuildError(RuntimeError): ...


@dataclasses.dataclass(frozen=True)
class Toolchain:
    nvcc: Path
    host: Path
    versions: tuple[str, ...]
    architectures: tuple[str, ...]
    ptx: str | None


@dataclasses.dataclass(frozen=True)
class Build:
    library: Path
    digest: str
    architectures: tuple[str, ...]
    ptx: str | None


def _sources(package: Path) -> tuple[Path, ...]:
    found = [*package.glob("**/cuda/*.cu"), *package.glob("**/cuda/*.cuh")]
    return tuple(sorted(found, key=lambda path: path.relative_to(package).as_posix()))


def toolchain() -> Toolchain:
    try:
        distribution = importlib.metadata.distribution(_NVCC_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as error:
        raise KernelBuildError(f"{_NVCC_DISTRIBUTION} is not installed") from error
    nvcc = Path(str(distribution.locate_file(_NVCC)))
    if not nvcc.is_file():
        raise KernelBuildError(f"{_NVCC_DISTRIBUTION} holds no {_NVCC}")
    host = shutil.which("g++")
    if host is None:
        raise KernelBuildError("no host g++ on PATH")
    return Toolchain(
        nvcc=nvcc,
        host=Path(host),
        versions=(_first_line(nvcc, "Cuda compilation tools"), _first_line(Path(host))),
        architectures=_listed(nvcc, "--list-gpu-code", "sm_"),
        ptx=_listed(nvcc, "--list-gpu-arch", "compute_")[-1],
    )


def for_devices(compilers: Toolchain, capabilities: Iterable[str]) -> Toolchain:
    chosen = {
        capability: max(
            (name for name in compilers.architectures if serves(capability, (name,), None)),
            key=_version,
            default=None,
        )
        for capability in capabilities
    }
    unserved = sorted(capability for capability, name in chosen.items() if name is None)
    if unserved:
        raise KernelBuildError(
            f"nvcc targets no architecture that runs compute capability {unserved}; "
            f"it lists {list(compilers.architectures)}"
        )
    return dataclasses.replace(
        compilers,
        architectures=tuple(sorted({*chosen.values()}, key=_version)),
        ptx=None,
    )


def serves(capability: str, architectures: Iterable[str], ptx: str | None) -> bool:
    try:
        major, minor = (int(part) for part in capability.split("."))
    except ValueError:
        return False
    sass = any(
        image_major == major and image_minor <= minor
        for image_major, image_minor in map(_version, architectures)
    )
    return sass or (ptx is not None and _version(ptx) <= (major, minor))


def _version(architecture: str) -> tuple[int, int]:
    return divmod(int(architecture.rpartition("_")[2]), 10)


def _digest(package: Path, compilers: Toolchain) -> str:
    hashed = hashlib.sha256(_settings(_FORMAT, compilers))
    for source in _sources(package):
        hashed.update(source.relative_to(package).as_posix().encode() + b"\0")
        hashed.update(source.read_bytes() + b"\0")
    return hashed.hexdigest()


def _settings(tag: str, compilers: Toolchain) -> bytes:
    return b"".join(
        part.encode() + b"\0"
        for part in (
            tag,
            *_FLAGS,
            *_images(compilers),
            *compilers.versions,
            importlib.metadata.version("jaxlib"),
        )
    )


def cache() -> Path:
    named = os.environ.get(_CACHE_VARIABLE)
    if named:
        return Path(named)
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "nanorts" / "kernels"


def cached(package: Path, compilers: Toolchain, directory: Path) -> Build | None:
    name = _digest(package, compilers)
    return _held(directory / name, name)


def build(package: Path, compilers: Toolchain, directory: Path) -> Build:
    name = _digest(package, compilers)
    final = directory / name
    held = _held(final, name)
    if held is not None:
        return held
    directory.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".build-", dir=directory))
    try:
        (work / _BUILD_ID_HEADER).write_text(f'#define NANORTS_BUILD_ID "{name}"\n')
        objects = _objects(package, compilers, work, directory / _OBJECTS)
        command = _link_command(compilers, work, objects)
        _run_nvcc(command)
        _write_record(work, final, name, command, _unit_command(package, compilers, work), compilers, package, objects)
        _place(work, final, name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return Build(
        library=final / _LIBRARY,
        digest=name,
        architectures=compilers.architectures,
        ptx=compilers.ptx,
    )


def _images(compilers: Toolchain) -> tuple[str, ...]:
    sass = (
        flag
        for name in compilers.architectures
        for flag in ("-gencode", f"arch=compute_{name.removeprefix('sm_')},code={name}")
    )
    if compilers.ptx is None:
        return tuple(sass)
    return (*sass, "-gencode", f"arch={compilers.ptx},code={compilers.ptx}")


def _objects(package: Path, compilers: Toolchain, work: Path, store: Path) -> dict[str, Path]:
    store.mkdir(exist_ok=True)
    units = [path for path in _sources(package) if path.suffix == ".cu"]
    command = _unit_command(package, compilers, work)
    with concurrent.futures.ThreadPoolExecutor(_workers(compilers)) as pool:
        listed = list(pool.map(lambda unit: _dependencies(command, unit), units))
        keys = _keys(listed, _settings(_OBJECT_FORMAT, compilers), (work.resolve(), package.resolve()))
        objects = {unit: store / f"{key}.o" for unit, key in zip(units, keys, strict=True)}
        missing = sorted(
            (unit for unit, target in objects.items() if not target.is_file()),
            key=lambda unit: unit.stat().st_size,
            reverse=True,
        )
        compiling = [pool.submit(_compile, command, unit, objects[unit]) for unit in missing]
    for compiled in compiling:
        compiled.result()
    return {unit.relative_to(package).as_posix(): target for unit, target in objects.items()}


def _unit_command(package: Path, compilers: Toolchain, work: Path) -> list[str]:
    includes = sorted({str(path.parent) for path in _sources(package)})
    flags = [flag for flag in _FLAGS if flag != "-shared"]
    flags[flags.index("--threads") + 1] = str(_threads(compilers))
    return [
        str(compilers.nvcc),
        *flags,
        *_images(compilers),
        "-ccbin",
        str(compilers.host),
        "-I",
        jax.ffi.include_dir(),
        *(argument for include in includes for argument in ("-I", include)),
        "-I",
        str(work),
    ]


def _threads(compilers: Toolchain) -> int:
    images = len(compilers.architectures) + (compilers.ptx is not None)
    return min((images + 3) // 2, os.cpu_count() or 1)


def _workers(compilers: Toolchain) -> int:
    return max(1, (os.cpu_count() or 1) // _threads(compilers))


def _dependencies(command: list[str], unit: Path) -> list[str]:
    _, _, listed = _run_nvcc([*command, "-M", str(unit)]).replace("\\\n", " ").partition(": ")
    return [re.sub(r"\\(.)", r"\1", name) for name in re.findall(r"(?:\\.|\S)+", listed)]


def _keys(listed: list[list[str]], settings: bytes, roots: tuple[Path, ...]) -> list[str]:
    files: dict[str, bytes] = {}
    for name in {name for names in listed for name in names}:
        path = Path(name).resolve()
        files[name] = _label(path, roots).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
    return [hashlib.sha256(settings + b"".join(files[name] for name in names)).hexdigest() for names in listed]


def _label(path: Path, roots: tuple[Path, ...]) -> str:
    for index, root in enumerate(roots):
        if path.is_relative_to(root):
            return f"{index}:{path.relative_to(root).as_posix()}"
    return path.as_posix()


def _compile(command: list[str], unit: Path, target: Path) -> None:
    handle, name = tempfile.mkstemp(prefix=".", suffix=".o", dir=target.parent)
    os.close(handle)
    partial = Path(name)
    try:
        _run_nvcc([*command, "-c", str(unit), "-o", str(partial)])
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _link_command(compilers: Toolchain, work: Path, objects: dict[str, Path]) -> list[str]:
    return [
        str(compilers.nvcc),
        *_FLAGS,
        *_images(compilers),
        "-ccbin",
        str(compilers.host),
        "-o",
        str(work / _LIBRARY),
        *(str(path) for path in objects.values()),
    ]


def _run_nvcc(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise KernelBuildError(f"nvcc did not run: {error}") from error
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or completed.stdout).splitlines()[-20:])
        raise KernelBuildError(f"nvcc exited {completed.returncode}:\n{tail}")
    return completed.stdout


def _write_record(work: Path, final: Path, name: str, command: list[str], unit_command: list[str], compilers: Toolchain, package: Path, objects: dict[str, Path]) -> None:
    record = {
        "digest": name,
        "command": [part.replace(str(work), str(final)) for part in command],
        "unit_command": [part.replace(str(work), str(final)) for part in unit_command],
        "objects": {unit: path.name for unit, path in objects.items()},
        "versions": list(compilers.versions),
        "architectures": list(compilers.architectures),
        "ptx": compilers.ptx,
        "sources": [path.relative_to(package).as_posix() for path in _sources(package)],
    }
    (work / _RECORD).write_text(json.dumps(record, indent=2) + "\n")


def _place(work: Path, final: Path, name: str) -> None:
    if final.exists() and _held(final, name) is None:
        shutil.rmtree(final, ignore_errors=True)
    try:
        work.rename(final)
    except OSError as error:
        if _held(final, name) is None:
            raise KernelBuildError(f"cannot place the build: {error}") from error


def _held(directory: Path, name: str) -> Build | None:
    recorded = _recorded(directory)
    return recorded if recorded is not None and recorded.digest == name else None


def _recorded(directory: Path) -> Build | None:
    try:
        recorded = json.loads((directory / _RECORD).read_text())
    except (OSError, ValueError):
        return None
    library = directory / _LIBRARY
    if not isinstance(recorded, dict) or not library.is_file():
        return None
    digest, architectures, ptx = (
        recorded.get(key) for key in ("digest", "architectures", "ptx")
    )
    if not (
        isinstance(digest, str)
        and (ptx is None or (isinstance(ptx, str) and re.fullmatch(r"compute_\d+", ptx)))
        and isinstance(architectures, list)
        and all(
            isinstance(name, str) and re.fullmatch(r"sm_\d+", name)
            for name in architectures
        )
    ):
        return None
    return Build(
        library=library, digest=digest, architectures=tuple(architectures), ptx=ptx
    )


def _first_line(program: Path, starting: str = "") -> str:
    lines = _printed(program, "--version")
    chosen = [line for line in lines if line.startswith(starting)]
    if not chosen:
        raise KernelBuildError(f"{program} --version printed no version line")
    return chosen[0]


def _listed(nvcc: Path, option: str, prefix: str) -> tuple[str, ...]:
    named = [
        line for line in _printed(nvcc, option) if re.fullmatch(rf"{prefix}\d+", line)
    ]
    if not named:
        raise KernelBuildError(
            f"{nvcc} {option} listed no {prefix}<number> architecture"
        )
    return tuple(sorted(named, key=lambda name: int(name.removeprefix(prefix))))


def _printed(program: Path, option: str) -> list[str]:
    try:
        completed = subprocess.run(
            [str(program), option],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise KernelBuildError(f"{program} {option} did not run: {error}") from error
    if completed.returncode != 0:
        raise KernelBuildError(f"{program} {option} exited {completed.returncode}")
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def main() -> int:
    argparse.ArgumentParser(
        description="Build the CUDA kernel library for every GPU architecture nvcc "
        "targets (SASS for each, plus PTX for the newest), into the kernel cache. "
        "While that build is cached, every process with the same sources and "
        "toolchain loads it instead of building one for its own GPUs.",
    ).parse_args()
    try:
        compilers = toolchain()
        directory = cache()
        built = cached(PACKAGE, compilers, directory)
        if built is None:
            print(
                f"building SASS for {', '.join(compilers.architectures)} and PTX for "
                f"{compilers.ptx} into {directory}",
                flush=True,
            )
            built = build(PACKAGE, compilers, directory)
    except (KernelBuildError, OSError) as error:
        print(f"the kernel library was not built: {error}", file=sys.stderr)
        return 1
    print(built.library)
    return 0
