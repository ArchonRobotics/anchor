#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Restore the host SDK files listed in config/runtime_resources.json."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import quote

if __package__:
    from . import download_resources as resources
else:
    import download_resources as resources

ROOT = Path(__file__).resolve().parents[1]
UNITREE = "deploy/thirdparty/unitree_sdk2/"
PYTHON = "external_dependencies/unitree_sdk2_python/"
PICO = "external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64/"
DDS = "external_dependencies/cyclonedds_python/"
DDS_LIB = DDS + "cyclonedds/libddsc.so.0"
NATIVE = "external_dependencies/cyclonedds_native/"
UPSTREAM = "NVlabs/GR00T-WholeBodyControl"
REVISION = "1e1ec4f5f27e6c3e03048f693bd7c60cce04afda"
ORT = {
    "x86_64": ("x64", 6656265, "b072f989d6315ac0e22dcb4771b083c5156d974a3496ac3504c77f4062eb248e"),
    "aarch64": ("aarch64", 6251265, "784dbef93b40196aa668d29d78294a81c0d21361d36530b817bb24d87e8730e8"),
}
CYCLONE = ("https://files.pythonhosted.org/packages/source/c/cyclonedds/cyclonedds-0.10.2.tar.gz",
           156849, "f834962eabbdcdf4e9cd75cf87222f3c5ef22d9cb9e7ed651d9a8710fe984a30")


def sdk_entries(root, arch, with_pico):
    manifest = json.loads((root / "config/runtime_resources.json").read_text())["entries"]
    ort = f"deploy/thirdparty/onnxruntime-linux-{ORT[arch][0]}-1.16.3/"
    # setup_robot.sh constructs its own ARM DDS prefix, separate from the PC one.
    aliases = {ort + "lib/libonnxruntime.so": "libonnxruntime.so.1.16.3"} if arch == "aarch64" else {
        NATIVE + "include": "../../deploy/thirdparty/unitree_sdk2/thirdparty/include",
        NATIVE + "lib": "../../deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64",
    }
    entries = {}
    for name, info in manifest.items():
        if info["group"] != "platform" or Path(name).name.startswith("._"):
            continue
        if name.startswith(PICO):
            if not with_pico or not name.startswith((PICO + "include/", PICO + "lib/")):
                continue
            if ("/aarch64/" in name) != (arch == "aarch64"):
                continue
        elif name.startswith(UNITREE):
            if ("/aarch64/" if arch == "x86_64" else "/x86_64/") in name:
                continue
        elif name.startswith(PYTHON):
            if name.endswith("crc_aarch64.so" if arch == "x86_64" else "crc_amd64.so"):
                continue
        elif name.startswith(DDS):
            if name == DDS_LIB and arch != "x86_64":
                continue
        elif name not in aliases and not name.startswith(ort):
            continue
        resources.relative_name(name)
        if name in aliases:
            if info["type"] != "symlink" or info["target"] != aliases[name]:
                raise ValueError(f"Unexpected SDK link: {name}")
        elif info["type"] != "file":
            raise ValueError(f"Unexpected SDK entry type: {name}")
        entries[name] = info
    required = [UNITREE + f"lib/{arch}/libunitree_sdk2.a", PYTHON + "unitree_sdk2py/__init__.py",
                DDS + "cyclonedds/__init__.py", ort + "lib/libonnxruntime.so.1.16.3", *aliases]
    if with_pico:
        required.append(PICO + ("lib/aarch64/" if arch == "aarch64" else "lib/") + "libPXREARobotSDK.so")
    if any(name not in entries for name in required):
        raise ValueError("Incomplete SDK manifest in config/runtime_resources.json")
    return entries


def download(path, url, size, sha):
    print(f"Fetching {url.rsplit('/', 1)[-1]}", flush=True)
    subprocess.run(["curl", "-q", "--fail", "--silent", "--show-error", "--location",
                    "--proto", "=https", "--proto-redir", "=https", "--max-filesize", str(size),
                    "--retry", "2", "--retry-all-errors", "--max-time", "240", "--output", str(path),
                    url], check=True)
    resources.verify(path, sha, size)


def checkout_sdks(directory, prefixes):
    # Skip LFS smudging. Fetch only the host's binaries and verify their SHA-256 below.
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(key, None)
    directory.mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1", *args], cwd=directory,
                       env=env, check=True, timeout=300)

    git("init", "--quiet")
    git("remote", "add", "origin", f"https://github.com/{UPSTREAM}.git")
    git("fetch", "--no-tags", "--depth=1", "--filter=blob:none", "origin", REVISION)
    git("sparse-checkout", "init", "--no-cone")
    git("sparse-checkout", "set", "--no-cone", *("/" + prefix for prefix in sorted(prefixes)))
    git("checkout", "--quiet", "--detach", REVISION)


def upstream_file(name):
    # The release uses regular files for these upstream SONAME links.
    if name == DDS_LIB:
        name = UNITREE + "thirdparty/lib/x86_64/libddsc.so"
    if name.startswith(UNITREE):
        if name.endswith(("/libddsc.so.0", "/libddscxx.so.0")):
            name = name[:-2]
        return name.replace("deploy/", "gear_sonic_deploy/", 1)
    return name


def stage_downloads(stage, missing, arch):
    sdk = {name: info for name, info in missing.items()
           if name.startswith((UNITREE, PYTHON, PICO)) or name == DDS_LIB}
    if sdk:
        upstream = stage / "upstream"
        prefixes = {upstream_file(prefix) for prefix in (UNITREE, PYTHON, PICO)
                    if any(upstream_file(n).startswith(upstream_file(prefix)) for n in sdk)}
        checkout_sdks(upstream, prefixes)
        for name, info in sdk.items():
            key = upstream_file(name)
            source = resources.checked_path(upstream, key)
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.stat().st_size != info["bytes"] and source.stat().st_size < 256:
                pointer = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{info['sha256']}\n"
                           f"size {info['bytes']}\n")
                if source.read_bytes() != pointer.encode():
                    raise ValueError(f"Unexpected upstream pointer: {key}")
                blob = stage / info["sha256"]
                if not blob.exists():
                    url = f"https://media.githubusercontent.com/media/{UPSTREAM}/{REVISION}/{quote(key)}"
                    download(blob, url, info["bytes"], info["sha256"])
                source = blob
            shutil.copyfile(source, dest)

    tag, size, checksum = ORT[arch]
    ort = f"onnxruntime-linux-{tag}-1.16.3"
    ort_url = f"https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/{ort}.tgz"
    for prefix, folder, archive in [(DDS, "cyclonedds-0.10.2", CYCLONE),
                                    (f"deploy/thirdparty/{ort}/", ort, (ort_url, size, checksum))]:
        selected = [name for name in missing if name.startswith(prefix) and name != DDS_LIB]
        if not selected:
            continue
        path = stage / (folder + ".tgz")
        download(path, *archive)
        with tarfile.open(path, "r:gz") as tar:
            for name in selected:
                member = folder + "/" + name[len(prefix):]
                if member.endswith("/libonnxruntime.so"):
                    member += ".1.16.3"
                item = tar.getmember(member)
                if not item.isfile() or item.size != missing[name]["bytes"]:
                    raise ValueError(f"Unexpected SDK archive member: {member}")
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(item) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)


def prepare(root, arch, *, with_pico=False, source_dir=None, check=False):
    entries = sdk_entries(root, arch, with_pico)
    if check:
        resources.install(root, None, entries, verify_only=True)
        return 0
    with resources.install_lock(root) as cache:
        missing = {name: info for name, info in entries.items()
                   if not resources.existing_matches(root, name, info) and info["type"] == "file"}
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp)
            if source_dir is not None:
                for name, info in missing.items():
                    source = resources.checked_path(source_dir, name)
                    resources.verify(source, info["sha256"], info["bytes"])
                    (stage / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, stage / name)
            elif missing:
                stage_downloads(stage, missing, arch)
            for name, info in missing.items():
                resources.verify(stage / name, info["sha256"], info["bytes"])
            return len(resources.install(root, stage, entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-pico", action="store_true", help="Include XRoboToolkit build dependencies")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-dir", type=Path, help="Read from a prepared Anchor checkout without network access")
    mode.add_argument("--check", action="store_true", help="Only verify installed SDK files")
    args = parser.parse_args()
    arch = platform.machine()
    if sys.platform != "linux" or arch not in ORT:
        parser.error("Run on the target Linux x86_64 or aarch64 host")
    try:
        count = prepare(ROOT, arch, **vars(args))
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError) as error:
        print(f"SDK preparation failed: {error}", file=sys.stderr)
        print("See docs/dependencies.md for prerequisites and offline import.", file=sys.stderr)
        return 1
    print(f"SDK files verified for {arch} ({count} installed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
