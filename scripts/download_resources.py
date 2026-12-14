#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Download and merge verified Policy, Planner and Assets into this checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tarfile
import tempfile
from threading import Event
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
CATALOG = "config/resource_downloads.json"
LINK = "_assets/deploy"
LINK_TARGET = "../deploy"
MAX_MEMBERS = 20000
MAX_EXPANDED_BYTES = 4 * 1024 ** 3
BLOCK = 1024 * 1024
ACCESS_ERRORS = (401, 403, 404)
PARALLEL_THRESHOLD = 16 * 1024 ** 2
RANGE_CHUNK = 8 * 1024 ** 2
DOWNLOAD_WORKERS = 8
POLICY_METADATA = {"policy/anchor_1_release_v0/" + name
                   for name in ("README.md", "LICENSE", "model_manifest.json")}


def origin(url):
    parsed = urlsplit(url)
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


class HubRedirectHandler(HTTPRedirectHandler):
    """Never forward a Hub bearer token to a signed storage/CDN URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if parsed.scheme != "https" or parsed.username or parsed.password:
            raise ValueError("Refusing an unsafe download redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
            if origin(req.full_url) == origin(newurl) == ("https", "huggingface.co", 443):
                token_header = req.get_header("Authorization")
                if token_header:
                    redirected.add_unredirected_header("Authorization", token_header)
        return redirected


def hub_token():
    """Read existing credentials only; never log, install or persist a token."""
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in ("1", "ON", "YES", "TRUE"):
        return None
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
        hf_home = Path(os.environ.get("HF_HOME", str(cache_home / "huggingface"))).expanduser()
        path = Path(os.environ.get("HF_TOKEN_PATH", str(hf_home / "token"))).expanduser()
        try:
            token = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError):
            raise ValueError("Cannot read Hugging Face login cache; check permissions or use hf auth login") from None
    if token and (not token.isascii() or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in token)):
        raise ValueError("Invalid Hugging Face credential format; refresh it with hf auth login")
    return token or None


def open_hub(url, byte_range=None):
    if origin(url) != ("https", "huggingface.co", 443):
        raise ValueError("Expected the HTTPS Hugging Face download origin")
    opener = build_opener(HubRedirectHandler())
    request = Request(url, headers={"User-Agent": "Anchor-resource-installer/1"})
    if byte_range is not None:
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    # Public releases work anonymously, even with an expired/unreadable login cache.
    try:
        return opener.open(request, timeout=60)
    except HTTPError as error:
        if error.code not in ACCESS_ERRORS or origin(error.url) != origin(url):
            raise
        error.close()
    token = hub_token()
    if not token:
        raise ValueError("Hugging Face access denied or file unavailable. For a private repository, "
                         "run hf auth login with an account/token granted read access; "
                         "also check the published revision and HF_HUB_DISABLE_IMPLICIT_TOKEN")
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return opener.open(request, timeout=60)


def log(message):
    print(f"[Resources] {message}", file=sys.stderr, flush=True)


def relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Invalid resource path: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or p.as_posix() != name or name == ".":
        raise ValueError(f"Unsafe resource path: {name!r}")
    return p


def checked_path(root, name, *, allow_leaf_link=False):
    p = root
    parts = relative_name(name).parts
    for i, part in enumerate(parts):
        p = p / part
        if p.is_symlink() and not (allow_leaf_link and i == len(parts) - 1):
            raise ValueError(f"Resource path traverses a symlink: {name}")
        if i < len(parts) - 1 and p.exists() and not p.is_dir():
            raise ValueError(f"Resource parent is not a directory: {name}")
    return p


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    s = path.lstat()
    return s.st_dev, s.st_ino


def verify(path, sha, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Size mismatch: {path.name}")
    if digest(path) != sha:
        raise ValueError(f"SHA256 mismatch: {path.name}")


def load_release(root):
    d = json.loads(checked_path(root, CATALOG).read_text())
    if d.get("schema") != "anchor_resource_downloads_v1":
        raise ValueError("Unsupported download catalog")
    release = d["release"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", release["repo_id"]):
        raise ValueError("Invalid Hugging Face repository")
    if release["checksums_file"] != "SHA256SUMS":
        raise ValueError("Expected SHA256SUMS")
    if not re.fullmatch(r"[0-9a-f]{64}", release["checksums_sha256"]):
        raise ValueError("Invalid SHA256SUMS identity")
    groups = []
    for name, spec in release["archives"].items():
        if len(relative_name(name).parts) != 1 or not name.endswith(".tar.gz"):
            raise ValueError(f"Invalid archive name: {name}")
        if not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
            raise ValueError(f"Invalid archive SHA256: {name}")
        if type(spec["bytes"]) is not int or spec["bytes"] <= 0:
            raise ValueError(f"Invalid archive size: {name}")
        groups.append(spec["group"])
    if sorted(groups) != ["assets", "planner", "policy"]:
        raise ValueError("Expected exactly one Policy, Planner and Assets archive")
    for name, info in release.get("policy_metadata", {}).items():
        if (name not in POLICY_METADATA or info.get("type") != "file"
                or not re.fullmatch(r"[0-9a-f]{64}", info.get("sha256", ""))
                or type(info.get("bytes")) is not int or info["bytes"] <= 0):
            raise ValueError("Invalid pinned policy metadata identity")
    return release


def allowed_members(root):
    """Reuse existing code/runtime contracts, without a new public per-file list."""
    policy = "policy/anchor_1_release_v0/"
    model = json.loads(checked_path(root, policy + "model_manifest.json").read_text())
    policy_files = {policy + name: dict(info, type="file")
                    for name, info in model["files"].items()}
    for name in ("README.md", "LICENSE", "model_manifest.json"):
        p = checked_path(root, policy + name)
        policy_files[policy + name] = {"type": "file", "sha256": digest(p), "bytes": p.stat().st_size}
    planner = json.loads(checked_path(root, "config/planner_v52.json").read_text())
    planner_files = {"artifacts/planner/motionbricks/" + name: {"type": "file", "sha256": sha}
                     for name, sha in planner["files"].items()}
    runtime = json.loads(checked_path(root, "config/runtime_resources.json").read_text())["entries"]
    assets = {name: info for name, info in runtime.items()
              if name.startswith(("_assets/", "deploy/")) and info["type"] != "directory"}
    return {"policy": policy_files, "planner": planner_files, "assets": assets}


def validate_sums(path, release):
    verify(path, release["checksums_sha256"])
    found = {}
    for line in path.read_text(encoding="ascii").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line)
        if not m or m[2] in found:
            raise ValueError("Malformed or duplicate SHA256SUMS entry")
        found[m[2]] = m[1]
    expected = {n: s["sha256"] for n, s in release["archives"].items()}
    if found != expected:
        raise ValueError("SHA256SUMS does not match this source release")


def check_range(response, start, end, size):
    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
        raise ValueError("Download server returned an unexpected byte range")


def download_ranges(url, target, size):
    """Merge bounded, non-overlapping ranges into a private staging file."""
    with target.open("xb") as output:
        output.truncate(size)
    stopped = Event()

    def part(start, end):
        for attempt in range(2):
            if stopped.is_set():
                return 0
            try:
                with open_hub(url, (start, end)) as response, target.open("r+b") as output:
                    check_range(response, start, end, size)
                    output.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        if stopped.is_set():
                            return 0
                        block = response.read(min(BLOCK, remaining))
                        if not block:
                            raise ConnectionError("Download range ended early")
                        output.write(block)
                        remaining -= len(block)
                    if response.read(1):
                        raise ValueError("Download range exceeds expected size")
                return end - start + 1
            except (URLError, TimeoutError, ConnectionError):
                if attempt:
                    raise
        raise AssertionError("Unreachable download retry state")

    completed, last = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(part, start, min(start + RANGE_CHUNK, size) - 1)
                   for start in range(0, size, RANGE_CHUNK)]
        try:
            for future in as_completed(futures):
                completed += future.result()
                if time.monotonic() - last >= 5 or completed == size:
                    log(f"Downloaded {completed / 1024**2:.1f} / {size / 1024**2:.1f} MiB")
                    last = time.monotonic()
        finally:
            stopped.set()
            for future in futures:
                future.cancel()
    if completed != size:
        raise ValueError("Incomplete parallel download")
    with target.open("r+b") as output:
        os.fsync(output.fileno())


def download(url, target, expected_size=None):
    """Stream a pinned Hub file, using an existing login only when required."""
    received, last = 0, time.monotonic()
    try:
        use_ranges = expected_size is not None and expected_size >= PARALLEL_THRESHOLD
        response = open_hub(url, (0, 0)) if use_ranges else open_hub(url)
        with response:
            if use_ranges and response.status == 206:
                check_range(response, 0, 0, expected_size)
                if len(response.read(2)) != 1:
                    raise ValueError("Invalid download range probe")
            else:
                use_ranges = False
                if response.status != 200:
                    raise ValueError(f"Unexpected download HTTP status: {response.status}")
                with target.open("xb") as output:
                    for block in iter(lambda: response.read(BLOCK), b""):
                        received += len(block)
                        if received > (expected_size if expected_size is not None else 65536):
                            raise ValueError("Download exceeds expected size")
                        output.write(block)
                        if time.monotonic() - last >= 5:
                            log(f"Downloaded {received / 1024**2:.1f} MiB")
                            last = time.monotonic()
                    output.flush()
                    os.fsync(output.fileno())
        if use_ranges:
            log(f"Downloading with up to {DOWNLOAD_WORKERS} HTTPS connections")
            download_ranges(url, target, expected_size)
    except HTTPError as error:
        code = error.code
        error.close()
        if code in ACCESS_ERRORS:
            raise ValueError(f"Hugging Face returned HTTP {code}; check repository read access, "
                             "the pinned revision and hf auth login. Credentials and signed URLs are omitted") from None
        raise ValueError(f"Hugging Face returned HTTP {code}; retry or check network and published revision") from None
    except URLError:
        raise ValueError("Hugging Face download failed; check network/TLS and retry") from None


def pinned_release(release):
    return (release.get("status") == "available"
            and bool(re.fullmatch(r"[0-9a-f]{40}", release.get("revision") or "")))


def acquire(name, sha, size, release, cache, source_dir):
    target = checked_path(cache, sha + "-" + name)
    if target.exists():
        verify(target, sha, size)
        log(f"Verified cache: {name}")
        return target
    with tempfile.TemporaryDirectory(prefix="download-", dir=cache) as tmp:
        staged = Path(tmp) / name
        log(f"Preparing {name}")
        if source_dir is not None:
            original = checked_path(source_dir, name)
            verify(original, sha, size)
            shutil.copyfile(original, staged)
        else:
            revision = release["revision"]
            if not pinned_release(release):
                raise ValueError("Missing offline cache. Use --source-dir to verify local archives")
            url = f"https://huggingface.co/{release['repo_id']}/resolve/{revision}/{name}"
            download(url, staged, size)
        verify(staged, sha, size)
        # A concurrent cache writer cannot replace existing bytes.
        try:
            os.link(staged, target)
        except FileExistsError:
            verify(target, sha, size)
    return target


def extract_archives(archives, release, allowed, stage):
    """Extract regular files manually; never ask tarfile to follow archive links."""
    entries, seen, total = {}, set(), 0
    for archive_name, archive in archives.items():
        group = release["archives"][archive_name]["group"]
        approved = allowed[group]
        parents = {p.as_posix() for name in approved for p in PurePosixPath(name).parents if p.as_posix() != "."}
        log(f"Checking and staging {archive_name}")
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = member.name.rstrip("/") if member.isdir() else member.name
                relative_name(name)
                if name in seen:
                    raise ValueError(f"Duplicate archive path: {name}")
                seen.add(name)
                if len(seen) > MAX_MEMBERS:
                    raise ValueError("Too many archive members")
                if member.isdir():
                    if name not in parents:
                        raise ValueError(f"Unexpected archive directory: {name}")
                    continue
                if name not in approved:
                    raise ValueError(f"Resource outside the approved {group} layout: {name}")
                expected = approved[name]
                if member.issym():
                    if (name != LINK or member.linkname != LINK_TARGET or expected.get("type") != "symlink"
                            or expected.get("target") != LINK_TARGET):
                        raise ValueError(f"Unexpected archive symlink: {name}")
                    entries[name] = {"type": "symlink", "target": LINK_TARGET}
                    continue
                if not member.isfile() or member.issparse() or expected["type"] != "file":
                    raise ValueError(f"Unsupported archive member type: {name}")
                if member.size < 0:
                    raise ValueError(f"Invalid archive file size: {name}")
                total += member.size
                if total > MAX_EXPANDED_BYTES:
                    raise ValueError("Archive expansion exceeds the size limit")
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target, BLOCK)
                verify(path, expected["sha256"], expected.get("bytes", member.size))
                mode = member.mode & 0o755  # Never install special or group/world write bits.
                path.chmod(mode | stat.S_IRUSR)
                entries[name] = {"type": "file", "sha256": expected["sha256"], "bytes": member.size}
    for name in entries:
        if name.startswith(LINK + "/"):
            raise ValueError("Archive writes through the shared deploy symlink")
    # Require the full model and planner sets; assets may also include separately supplied SDKs
    # in the runtime catalog, so validate its actual published subset via the archive SHA.
    for group in ("policy", "planner"):
        if not set(allowed[group]).issubset(entries):
            raise ValueError(f"Incomplete {group} archive")
    if LINK not in entries or not any(n.startswith("deploy/") for n in entries):
        raise ValueError("Assets must include deploy resources and the shared relative link")
    return entries


def existing_matches(root, name, expected):
    path = checked_path(root, name, allow_leaf_link=expected["type"] == "symlink")
    if not os.path.lexists(path):
        return False
    if expected["type"] == "symlink":
        if not path.is_symlink() or os.readlink(path) != expected["target"]:
            raise ValueError(f"Existing path conflicts with required relative link: {name}")
    else:
        try:
            verify(path, expected["sha256"], expected["bytes"])
        except ValueError:
            raise ValueError(f"Existing file differs: {name}; keep it and use a matching clean checkout") from None
    return True


def install(root, stage, entries, verify_only=False):
    # Preflight the complete set before publishing any resource.
    missing = [name for name, info in entries.items() if not existing_matches(root, name, info)]
    if verify_only:
        if missing:
            raise ValueError("Missing installed resources: " + ", ".join(missing[:8]))
        return []
    created, directories, installed = [], [], []
    try:
        # Files first, then the relative link. No extraction through the link.
        for name in sorted(missing, key=lambda n: (entries[n]["type"] == "symlink", n)):
            parts = PurePosixPath(name).parts
            for i in range(1, len(parts)):
                parent = checked_path(root, "/".join(parts[:i]))
                if not parent.exists():
                    try:
                        parent.mkdir()
                        directories.append((parent, identity(parent)))
                    except FileExistsError:
                        pass
                if parent.is_symlink() or not parent.is_dir():
                    raise ValueError(f"Resource parent changed during install: {name}")
            if existing_matches(root, name, entries[name]):
                continue
            dest = checked_path(root, name)
            try:
                if entries[name]["type"] == "symlink":
                    os.symlink(entries[name]["target"], dest)
                else:
                    os.link(stage / name, dest)
            except FileExistsError:
                existing_matches(root, name, entries[name])
                continue
            created.append((dest, identity(dest)))
            installed.append(name)
        for name, info in entries.items():
            if not existing_matches(root, name, info):
                raise ValueError(f"Installed resource disappeared: {name}")
        if LINK in entries and not (root / LINK).is_dir():
            raise ValueError("Installed shared deploy link does not resolve")
    except BaseException:
        for path, previous in reversed(created):
            if os.path.lexists(path) and identity(path) == previous:
                path.unlink()
        for path, previous in reversed(directories):
            if os.path.lexists(path) and identity(path) == previous:
                try:
                    path.rmdir()
                except OSError:
                    pass
        raise
    return installed


@contextmanager
def install_lock(root):
    directory = checked_path(root, ".cache/anchor-download")
    directory.mkdir(parents=True, exist_ok=True)
    lock = checked_path(root, ".cache/anchor-download/install.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another resource installation is running in this checkout") from None
        yield directory
    finally:
        os.close(fd)


def restore(root=ROOT, *, source_dir=None, cache_dir=None, verify_only=False):
    root = Path(root).resolve(strict=True)
    release = load_release(root)
    # Offline verification can reuse the verified archives without contacting the Hub.
    cache_only = source_dir is None and not pinned_release(release)
    if cache_only and not verify_only:
        raise ValueError("Hugging Face publication is not pinned yet. Use --source-dir for verified local archives")
    source_dir = Path(source_dir).resolve(strict=True) if source_dir is not None else None
    allowed = allowed_members(root)
    archive_allowed = {group: dict(files) for group, files in allowed.items()}
    archive_allowed["policy"].update(release.get("policy_metadata", {}))
    with install_lock(root) as local_cache:
        cache = (Path(cache_dir).resolve() if cache_dir is not None
                 else checked_path(root, ".cache/anchor-download/archives"))
        cache.mkdir(parents=True, exist_ok=True)
        sums = acquire("SHA256SUMS", release["checksums_sha256"], None, release, cache, source_dir)
        validate_sums(sums, release)
        archives = {name: acquire(name, spec["sha256"], spec["bytes"], release, cache, source_dir)
                    for name, spec in release["archives"].items()}
        # Stage on the target filesystem so complete files can be published exclusively.
        with tempfile.TemporaryDirectory(prefix="stage-", dir=local_cache) as tmp:
            stage = Path(tmp)
            entries = extract_archives(archives, release, archive_allowed, stage)
            # Verify historical archive metadata, then retain this checkout's current
            # license and model card. Runtime payload hashes are never overridden.
            for name in release.get("policy_metadata", {}):
                current = allowed["policy"][name]
                shutil.copyfile(checked_path(root, name), stage / name)
                verify(stage / name, current["sha256"], current["bytes"])
                entries[name] = current
            installed = install(root, stage, entries, verify_only)
    return {"passed": True, "repository": release["repo_id"], "revision": release["revision"],
            "source": "cache" if cache_only else ("local" if source_dir is not None else "huggingface"), "verified_entries": len(entries),
            "installed_files": len(installed), "verify_only": verify_only,
            "controller_started": False, "motor_commands_sent": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Offline directory with the three archives and SHA256SUMS")
    parser.add_argument("--cache-dir", type=Path, help="Archive cache (default: .cache/anchor-download/archives in this checkout)")
    parser.add_argument("--verify-only", action="store_true", help="Acquire/verify archives and compare installed resources without installing")
    args = parser.parse_args()
    try:
        report = restore(**vars(args))
    except (ValueError, OSError, KeyError, tarfile.TarError) as error:
        parser.exit(1, f"Resource installation failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Resource installation interrupted; rerun to reuse verified downloads.\n")
    log("PASS. Build engines and run validation on the target before deployment.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
