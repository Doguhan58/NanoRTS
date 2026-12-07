from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-export .aseprite originals as the sheet PNG and JSON data "
        "the Asset set loader reads, each next to its original. The Aseprite "
        "binary comes from the ASEPRITE environment variable.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="an .aseprite file, or an Asset set folder whose every .aseprite file is exported",
    )
    return parser


def main() -> int:
    parser = _parser()
    paths = parser.parse_args().paths
    binary = os.environ.get("ASEPRITE")
    if not binary:
        parser.error("ASEPRITE is not set; set it to the Aseprite binary's path")
    originals = [original for path in paths for original in _originals(parser, path.resolve())]
    for original in originals:
        _export(binary, original)
        print(f"exported {original.name} to {original.stem}.png and {original.stem}.json")
    return 0


def _originals(parser: argparse.ArgumentParser, path: Path) -> list[Path]:
    if path.is_file() and path.suffix == ".aseprite":
        return [path]
    originals = sorted(path.glob("*.aseprite")) if path.is_dir() else []
    if not originals:
        parser.error(f"{path} is neither an .aseprite file nor a folder holding one")
    return originals


def _export(binary: str, original: Path) -> None:
    as_argument = _windows_path if binary.lower().endswith(".exe") else str
    subprocess.run(
        [
            binary,
            "-b",
            as_argument(original),
            "--sheet",
            as_argument(original.with_suffix(".png")),
            "--data",
            as_argument(original.with_suffix(".json")),
            "--format",
            "json-array",
            "--sheet-type",
            "horizontal",
            "--list-tags",
        ],
        check=True,
    )


def _windows_path(path: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
