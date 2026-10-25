from __future__ import annotations

import argparse
import importlib
import sys
import types
from collections.abc import Mapping

_EDITION_CLIENTS: Mapping[str, str] = types.MappingProxyType(
    {
        "nanorts": "nanorts.nanorts.play",
        "nanorts-classic": "nanorts.nanorts_classic.play",
    }
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Play an edition: nanorts is NanoRTS, nanorts-classic is "
        "NanoRTS-Classic.",
        epilog="Every argument after the edition goes to that edition's client: "
        "%(prog)s EDITION --help lists them.",
    )
    parser.add_argument("edition", choices=tuple(_EDITION_CLIENTS))
    parser.add_argument(
        "client_arguments",
        nargs=argparse.REMAINDER,
        help="the arguments of the edition's client",
    )
    return parser


def main() -> int:
    chosen = _parser().parse_args(sys.argv[1:])
    sys.argv = [f"{sys.argv[0]} {chosen.edition}", *chosen.client_arguments]
    return importlib.import_module(_EDITION_CLIENTS[chosen.edition]).main()
