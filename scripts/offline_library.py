# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Select one prepared H-prime recording before starting an offline session.

This helper only reads the local library. It never starts or controls a robot.
Successful selection writes only the absolute recording path to stdout.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "data/offline/anchor_1_release_v0"
SCHEMA = "anchor_offline_library_v1"


@dataclass(frozen=True)
class Motion:
    id: str
    name: str
    slug: str
    path: Path
    frames: int
    fps: int
    sha256: str


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _text(value, label):
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(ord(character) < 32 or ord(character) == 127 for character in value)):
        raise ValueError(f"{label} must be non-empty text without surrounding whitespace or control characters")
    return value


def load_library(directory):
    """Validate the manifest and all paths without reading motion payloads."""
    directory = Path(directory).expanduser().resolve()
    manifest = (directory / "manifest.json").resolve()
    if not manifest.is_relative_to(directory):
        raise ValueError("manifest.json resolves outside the motion library")
    document = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"Motion manifest must have schema {SCHEMA}")
    entries = document.get("motions")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Motion manifest must contain a non-empty motions list")

    motions, keys, paths = [], set(), set()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Motion {index} must be an object")
        label = f"Motion {index}"
        identity = {field: _text(entry.get(field), f"{label}.{field}")
                    for field in ("id", "name", "slug")}
        for key in identity.values():
            if key in keys:
                raise ValueError(f"Duplicate motion selection key: {key}")
            keys.add(key)

        relative = _text(entry.get("file"), f"{label}.file")
        relative_path = Path(relative)
        if (relative_path.is_absolute() or ".." in relative_path.parts or "\\" in relative
                or relative_path.suffix != ".npz"):
            raise ValueError(f"{label}.file must be a relative .npz path inside the library")
        path = (directory / relative_path).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"{label}.file resolves outside the motion library")
        if path in paths:
            raise ValueError(f"Duplicate motion file: {relative}")
        paths.add(path)

        frames, fps = entry.get("frames"), entry.get("fps")
        if type(frames) is not int or frames <= 0:
            raise ValueError(f"{label}.frames must be a positive integer")
        if type(fps) not in (int, float) or fps != 50:
            raise ValueError(f"{label}.fps must be 50")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{label}.sha256 must contain 64 hexadecimal characters")
        motions.append(Motion(**identity, path=path, frames=frames, fps=50, sha256=digest.lower()))
    return motions


def verify_motion(motion):
    """Check the selected bytes against the library's expected SHA-256."""
    if not motion.path.is_file():
        raise ValueError(f"Motion file not found: {motion.path}")
    digest = hashlib.sha256()
    with motion.path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != motion.sha256:
        raise ValueError(f"SHA-256 mismatch for {motion.id} ({motion.name}): {motion.path}")
    return motion.path


def select_motion(motions, key):
    for motion in motions:
        if key in (motion.id, motion.name, motion.slug):
            return motion
    raise ValueError(f"Unknown motion {key!r}; use --list to see available IDs, names and slugs")


def default_track():
    """Verify the same recording used in the quick start before loading it."""
    return verify_motion(select_motion(load_library(DEFAULT_LIBRARY), "single_knee_kneel"))


def list_motions(motions, stream):
    print("ID  Name  Duration  Slug", file=stream)
    for motion in motions:
        print(f"{motion.id}  {motion.name}  {motion.frames / motion.fps:.2f}s  {motion.slug}", file=stream)


def main(argv=None, *, stdin=None, stdout=None, stderr=None):
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY,
                        help="Directory containing manifest.json and prepared H-prime recordings")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="List available motions without starting a session")
    action.add_argument("--motion", metavar="KEY", help="Select one motion by its exact ID, name or slug")
    action.add_argument("--check-all", action="store_true", help="Verify every motion file against its SHA-256")
    args = parser.parse_args(argv)
    try:
        motions = load_library(args.library)
        if args.list:
            list_motions(motions, stdout)
            return 0
        if args.check_all:
            for motion in motions:
                verify_motion(motion)
            print(f"Verified {len(motions)} motions (SHA-256).", file=stdout)
            return 0
        key = args.motion
        if key is None:
            if not stdin.isatty():
                raise ValueError("No motion selected: use --list, then --motion KEY; interactive selection requires a terminal")
            list_motions(motions, stderr)
            print("Enter a motion ID, name or slug, then press Enter (Ctrl+C to cancel): ", end="", file=stderr, flush=True)
            response = stdin.readline()
            if not response:
                raise ValueError("Motion selection cancelled (end of input)")
            key = response.strip()
        path = verify_motion(select_motion(motions, key))
        print(path, file=stdout)
        return 0
    except (OSError, ValueError) as error:
        print(f"Offline library error: {error}", file=stderr)
        return 2
    except KeyboardInterrupt:
        print("\nMotion selection cancelled.", file=stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
