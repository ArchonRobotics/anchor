# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_resources as fetch


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ReleaseDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "repo"
        self.source = self.base / "archives"
        self.source.mkdir()
        self.model = self.root / "policy/anchor_1_release_v0"
        self.model.mkdir(parents=True)
        (self.root / "config").mkdir()
        self.payloads = {
            "policy": {"policy/anchor_1_release_v0/encoder.onnx": b"model bytes"},
            "planner": {"artifacts/planner/motionbricks/planner.onnx": b"planner bytes"},
            "assets": {"deploy/g1/scene.xml": b"<scene/>", "_assets/feedback_fk/g1.xml": b"<robot/>"},
        }
        metadata = {"README.md": b"Model card", "LICENSE": b"Model terms",
                    "model_manifest.json": json.dumps({"files": {
                        "encoder.onnx": {"sha256": sha(b"model bytes"), "bytes": 11}}}).encode()}
        for name, content in metadata.items():
            (self.model / name).write_bytes(content)
            self.payloads["policy"]["policy/anchor_1_release_v0/" + name] = content
        (self.root / "config/planner_v52.json").write_text(json.dumps({"files": {"planner.onnx": sha(b"planner bytes")}}))
        entries = {name: {"type": "file", "sha256": sha(data), "bytes": len(data)}
                   for name, data in self.payloads["assets"].items()}
        entries[fetch.LINK] = {"type": "symlink", "target": fetch.LINK_TARGET}
        (self.root / "config/runtime_resources.json").write_text(json.dumps({"entries": entries}))
        self.catalog = {"schema": "anchor_resource_downloads_v1", "release": {
            "status": "pending_publication", "repo_id": "owner/model", "revision": None,
            "checksums_file": "SHA256SUMS", "archives": {}}}
        for group in self.payloads:
            self.archive(group)
        self.sums()
        self.log_patch = mock.patch.object(fetch, "log")
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)

    def save(self):
        (self.root / fetch.CATALOG).write_text(json.dumps(self.catalog))

    def archive(self, group, extra=(), omit=()):
        name = group + ".tar.gz"
        path = self.source / name
        with tarfile.open(path, "w:gz") as tar:
            for entry, content in self.payloads[group].items():
                if entry in omit:
                    continue
                member = tarfile.TarInfo(entry)
                member.size = len(content)
                member.mode = 0o6777
                tar.addfile(member, io.BytesIO(content))
            if group == "assets":
                member = tarfile.TarInfo(fetch.LINK)
                member.type, member.linkname = tarfile.SYMTYPE, fetch.LINK_TARGET
                tar.addfile(member)
            for member, content in extra:
                tar.addfile(member, io.BytesIO(content))
        self.catalog["release"]["archives"][name] = {
            "group": group, "sha256": fetch.digest(path), "bytes": path.stat().st_size}

    def sums(self, text=None):
        release = self.catalog["release"]
        if text is None:
            text = "".join(f"{spec['sha256']}  {name}\n" for name, spec in release["archives"].items())
        (self.source / "SHA256SUMS").write_text(text)
        release["checksums_sha256"] = sha(text.encode())
        self.save()

    def restore(self, **kwargs):
        return fetch.restore(self.root, source_dir=self.source, **kwargs)

    def assert_not_installed(self):
        self.assertFalse((self.model / "encoder.onnx").exists())
        self.assertFalse((self.root / "deploy/g1/scene.xml").exists())

    def test_install_verify_repeat_and_preserve_local_files(self):
        local = {"config/pico.json": b"personal calibration", "_assets/tmp/operator.json": b"operator",
                 "artifacts/planner/motionbricks/local.engine": b"target engine"}
        for name, content in local.items():
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
        result = self.restore()
        self.assertEqual(result["installed_files"], 5)
        self.assertEqual(result["verified_entries"], 8)
        self.assertFalse(result["controller_started"])
        self.assertFalse(result["motor_commands_sent"])
        self.assertEqual(os.readlink(self.root / fetch.LINK), "../deploy")
        self.assertEqual((self.root / fetch.LINK / "g1/scene.xml").read_bytes(), b"<scene/>")
        self.assertEqual(self.restore()["installed_files"], 0)
        self.assertTrue(self.restore(verify_only=True)["passed"])
        self.assertEqual((self.model / "encoder.onnx").stat().st_mode & 0o7777, 0o755)
        for name, content in local.items():
            self.assertEqual((self.root / name).read_bytes(), content)

    def test_verify_only_does_not_install(self):
        with self.assertRaisesRegex(ValueError, "Missing installed"):
            self.restore(verify_only=True)
        self.assert_not_installed()

    def pin_archive_metadata(self):
        self.catalog["release"]["policy_metadata"] = {
            name: {"type": "file", "sha256": sha(self.payloads["policy"][name]),
                   "bytes": len(self.payloads["policy"][name])}
            for name in fetch.POLICY_METADATA}
        self.save()

    def test_new_source_license_survives_install_from_historical_archive(self):
        self.pin_archive_metadata()
        (self.model / "LICENSE").write_bytes(b"Apache-2.0 current terms")
        (self.model / "README.md").write_bytes(b"Current model card")
        manifest = self.model / "model_manifest.json"
        data = json.loads(manifest.read_text())
        data["license"] = {"archon_contributions": "Apache-2.0"}
        manifest.write_text(json.dumps(data))
        current = {name: (self.root / name).read_bytes() for name in fetch.POLICY_METADATA}
        self.assertEqual(self.restore()["installed_files"], 5)
        self.assertTrue(self.restore(verify_only=True)["passed"])
        self.assertEqual(self.restore()["installed_files"], 0)
        for name, content in current.items():
            self.assertEqual((self.root / name).read_bytes(), content)
        self.assertEqual((self.model / "encoder.onnx").read_bytes(), b"model bytes")

    def test_historical_metadata_still_requires_exact_hash(self):
        self.pin_archive_metadata()
        self.payloads["policy"]["policy/anchor_1_release_v0/LICENSE"] = b"tampered terms"
        self.archive("policy")
        self.sums()
        with self.assertRaisesRegex(ValueError, "SHA256|Size mismatch"):
            self.restore()
        self.assert_not_installed()

    def test_metadata_override_cannot_replace_weights_or_escape_checkout(self):
        for name in ("policy/anchor_1_release_v0/encoder.onnx", "../LICENSE"):
            self.catalog["release"]["policy_metadata"] = {
                name: {"type": "file", "sha256": "0" * 64, "bytes": 1}}
            self.save()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "metadata identity"):
                self.restore()
            self.assert_not_installed()

    def test_changed_destination_prevents_any_install(self):
        p = self.root / "deploy/g1/scene.xml"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"custom scene")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            self.restore()
        self.assertEqual(p.read_bytes(), b"custom scene")
        self.assertFalse((self.model / "encoder.onnx").exists())

    def test_wrong_shared_link_is_preserved(self):
        (self.root / "_assets").mkdir()
        p = self.root / fetch.LINK
        p.symlink_to("../other")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.restore()
        self.assertEqual(os.readlink(p), "../other")
        self.assert_not_installed()

    def test_destination_parent_link_cannot_escape_checkout(self):
        outside = self.base / "outside"
        outside.mkdir()
        (self.root / "deploy").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.restore()
        self.assertEqual(list(outside.iterdir()), [])
        self.assertFalse((self.model / "encoder.onnx").exists())

    def test_tampered_archive_installs_nothing(self):
        p = self.source / "assets.tar.gz"
        data = p.read_bytes()
        p.write_bytes(b"X" + data[1:])
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.restore()
        self.assert_not_installed()

    def test_malformed_duplicate_or_missing_checksums(self):
        original = (self.source / "SHA256SUMS").read_text()
        for content in ("not a checksum\n", original + original.splitlines()[0] + "\n",
                        "\n".join(original.splitlines()[:-1]) + "\n"):
            with self.subTest(content=content):
                self.sums(content)
                with self.assertRaises(ValueError):
                    self.restore()
                self.assert_not_installed()

    def test_unsafe_archive_paths_and_unapproved_files(self):
        for name in ("../outside", "/outside", "a\\b", "a//b", "./file", "deploy/unapproved",
                     "_assets/deploy/evil"):
            with self.subTest(name=name):
                member = tarfile.TarInfo(name)
                member.size = 1
                self.archive("assets", extra=[(member, b"X")])
                self.sums()
                with self.assertRaises(ValueError):
                    self.restore()
                self.assert_not_installed()
        self.assertFalse((self.base / "outside").exists())

    def test_duplicate_archive_members_and_special_files(self):
        name = "deploy/g1/scene.xml"
        member = tarfile.TarInfo(name)
        self.archive("assets", extra=[(member, b"")])
        self.sums()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.restore()
        for kind, target in ((tarfile.SYMTYPE, "../../outside"), (tarfile.LNKTYPE, "../../outside"),
                             (tarfile.FIFOTYPE, ""), (tarfile.CHRTYPE, "")):
            with self.subTest(kind=kind):
                member = tarfile.TarInfo(name)
                member.type, member.linkname = kind, target
                self.archive("assets", omit=[name], extra=[(member, b"")])
                self.sums()
                with self.assertRaises(ValueError):
                    self.restore()
                self.assert_not_installed()

    def test_internal_hash_and_required_members(self):
        self.payloads["planner"]["artifacts/planner/motionbricks/planner.onnx"] = b"changed planner"
        self.archive("planner")
        self.sums()
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.restore()
        self.archive("planner", omit=list(self.payloads["planner"]))
        self.sums()
        with self.assertRaisesRegex(ValueError, "Incomplete planner"):
            self.restore()
        self.assert_not_installed()

    def test_expansion_and_member_limits(self):
        for attr in ("MAX_EXPANDED_BYTES", "MAX_MEMBERS"):
            with self.subTest(attr=attr), mock.patch.object(fetch, attr, 1):
                with self.assertRaisesRegex(ValueError, "size limit|Too many"):
                    self.restore()
                self.assert_not_installed()

    def test_pending_offline_verification_uses_only_pinned_cache_bytes(self):
        with mock.patch.object(fetch, "download") as download:
            with self.assertRaisesRegex(ValueError, "Missing offline cache"):
                fetch.restore(self.root, verify_only=True)
            self.restore()
            result = fetch.restore(self.root, verify_only=True)
            self.assertEqual(result["source"], "cache")
            self.assertEqual(result["installed_files"], 0)
            archive = next((self.root / ".cache/anchor-download/archives").glob("*-planner.tar.gz"))
            archive.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                fetch.restore(self.root, verify_only=True)
            download.assert_not_called()

    def test_download_requires_available_immutable_revision(self):
        for status, revision in (("pending_publication", None), ("available", "main"), ("available", "a" * 39)):
            self.catalog["release"].update(status=status, revision=revision)
            self.save()
            with mock.patch.object(fetch, "download") as download:
                with self.assertRaisesRegex(ValueError, "not pinned"):
                    fetch.restore(self.root)
                download.assert_not_called()
        self.catalog["release"].update(status="available", revision="a" * 40)
        self.save()
        calls = []
        def download(url, target, size):
            calls.append(url)
            shutil.copyfile(self.source / url.rsplit("/", 1)[1], target)
        with mock.patch.object(fetch, "download", side_effect=download):
            self.assertTrue(fetch.restore(self.root)["passed"])
        self.assertEqual(len(calls), 4)
        self.assertTrue(all("/resolve/" + "a" * 40 + "/" in url for url in calls))
        with mock.patch.object(fetch, "download") as download:
            self.assertEqual(fetch.restore(self.root)["installed_files"], 0)
            download.assert_not_called()

    def test_interrupted_download_does_not_publish_partial_cache(self):
        self.catalog["release"].update(status="available", revision="a" * 40)
        self.save()
        def download(url, target, size):
            target.write_bytes(b"partial")
            raise OSError("network disconnected")
        with mock.patch.object(fetch, "download", side_effect=download):
            with self.assertRaisesRegex(OSError, "disconnected"):
                fetch.restore(self.root)
        self.assertEqual(list((self.root / ".cache/anchor-download/archives").iterdir()), [])
        self.assert_not_installed()

    def test_http_download_rejects_oversize_and_writes_complete_response(self):
        class Response(io.BytesIO):
            status = 200
        target = self.base / "http-download"
        with mock.patch.object(fetch, "open_hub", return_value=Response(b"abc")):
            fetch.download("https://example.invalid/file", target, 3)
        self.assertEqual(target.read_bytes(), b"abc")
        target.unlink()
        with mock.patch.object(fetch, "open_hub", return_value=Response(b"abcd")):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                fetch.download("https://example.invalid/file", target, 3)

    def test_hub_token_precedence_and_disable_switch(self):
        home = self.base / "hf"
        home.mkdir()
        (home / "token").write_text("hf_local_test\n")
        explicit = self.base / "token"
        explicit.write_text("hf_path_test\n")
        with mock.patch.dict(os.environ, {"HF_HOME": str(home)}, clear=True):
            self.assertEqual(fetch.hub_token(), "hf_local_test")
            with mock.patch.dict(os.environ, {"HF_TOKEN_PATH": str(explicit)}):
                self.assertEqual(fetch.hub_token(), "hf_path_test")
                with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env_test"}):
                    self.assertEqual(fetch.hub_token(), "hf_env_test")
                    with mock.patch.dict(os.environ, {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "yes"}):
                        self.assertIsNone(fetch.hub_token())
        xdg = self.base / "xdg"
        (xdg / "huggingface").mkdir(parents=True)
        (xdg / "huggingface/token").write_text("hf_xdg_test")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(xdg)}, clear=True):
            self.assertEqual(fetch.hub_token(), "hf_xdg_test")

    def test_parallel_ranges_reassemble_exact_bytes_with_partial_retry(self):
        payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
        calls = []
        class Response(io.BytesIO):
            status = 206
            def __init__(self, data, start, end):
                super().__init__(data)
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
        def opened(url, byte_range):
            start, end = byte_range
            calls.append(byte_range)
            data = payload[start:end+1]
            # The first attempt at one range stops after a partial write.
            if start == 8 and calls.count(byte_range) == 1:
                data = data[:2]
            return Response(data, start, end)
        target = self.base / "parallel"
        with mock.patch.object(fetch, "open_hub", side_effect=opened), \
                mock.patch.object(fetch, "PARALLEL_THRESHOLD", 4), \
                mock.patch.object(fetch, "RANGE_CHUNK", 8), \
                mock.patch.object(fetch, "DOWNLOAD_WORKERS", 2):
            fetch.download("https://huggingface.co/owner/repo/resolve/rev/file", target, len(payload))
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(calls.count((8, 15)), 2)
        self.assertIn((0, 0), calls)

    def test_large_download_falls_back_when_ranges_are_unsupported(self):
        class Response(io.BytesIO):
            status = 200
        target = self.base / "sequential-fallback"
        with mock.patch.object(fetch, "open_hub", return_value=Response(b"complete bytes")), \
                mock.patch.object(fetch, "PARALLEL_THRESHOLD", 4):
            fetch.download("https://huggingface.co/owner/repo/resolve/rev/file", target, 14)
        self.assertEqual(target.read_bytes(), b"complete bytes")

    def test_bad_range_or_truncated_range_never_publishes_cache(self):
        size = 32
        class Response(io.BytesIO):
            status = 206
            def __init__(self, data, content_range):
                super().__init__(data)
                self.headers = {"Content-Range": content_range}
        cache = self.base / "range-cache"
        cache.mkdir()
        release = {"repo_id": "owner/repo", "revision": "a" * 40, "status": "available"}
        for invalid in ("wrong-range", "truncated"):
            def opened(url, byte_range):
                start, end = byte_range
                if byte_range == (0, 0):
                    return Response(b"X", f"bytes 0-0/{size}")
                header = f"bytes {start}-{end}/{size}"
                return Response(b"", header if invalid == "truncated" else "bytes 0-0/1")
            with self.subTest(invalid=invalid), mock.patch.object(fetch, "open_hub", side_effect=opened), \
                    mock.patch.object(fetch, "PARALLEL_THRESHOLD", 4), mock.patch.object(fetch, "RANGE_CHUNK", 8):
                with self.assertRaises((ValueError, ConnectionError)):
                    fetch.acquire("file.tar.gz", sha(b"X" * size), size, release, cache, None)
            self.assertEqual(list(cache.iterdir()), [])

    def test_invalid_credentials_are_not_in_errors(self):
        for secret in ("hf_test\r\nInjected: value", "hf_\u0000test", "hf_\u00e9test"):
            with self.subTest(secret=secret), mock.patch.object(fetch.os, "environ", {"HF_TOKEN": secret}):
                with self.assertRaisesRegex(ValueError, "credential format") as error:
                    fetch.hub_token()
                self.assertNotIn(secret, str(error.exception))

    def test_public_download_never_reads_or_sends_credentials(self):
        response = mock.Mock()
        opener = mock.Mock()
        opener.open.return_value = response
        with mock.patch.object(fetch, "build_opener", return_value=opener), mock.patch.object(fetch, "hub_token") as token:
            self.assertIs(fetch.open_hub("https://huggingface.co/owner/repo/resolve/rev/file"), response)
            token.assert_not_called()
        request = opener.open.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))

    def test_private_download_retries_with_existing_token_only_on_hub(self):
        url = "https://huggingface.co/owner/repo/resolve/rev/file"
        for code in (401, 403, 404):
            with self.subTest(code=code):
                opener = mock.Mock()
                response = mock.Mock()
                opener.open.side_effect = [HTTPError(url, code, "restricted", {}, io.BytesIO()), response]
                with mock.patch.object(fetch, "build_opener", return_value=opener), mock.patch.object(fetch, "hub_token", return_value="hf_test_only"):
                    self.assertIs(fetch.open_hub(url), response)
                self.assertEqual(opener.open.call_count, 2)
                request = opener.open.call_args.args[0]
                self.assertEqual(request.get_header("Authorization"), "Bearer hf_test_only")
                self.assertNotIn("Authorization", request.headers)
        opener.open.side_effect = HTTPError("https://storage.example/file?signature=SECRET", 403, "restricted", {}, io.BytesIO())
        with mock.patch.object(fetch, "build_opener", return_value=opener), mock.patch.object(fetch, "hub_token") as token:
            with self.assertRaises(HTTPError):
                fetch.open_hub(url)
            token.assert_not_called()

    def test_missing_token_and_denied_access_are_actionable_and_redacted(self):
        url = "https://huggingface.co/owner/repo/resolve/rev/file"
        opener = mock.Mock()
        opener.open.side_effect = HTTPError(url, 401, "restricted", {}, io.BytesIO())
        with mock.patch.object(fetch, "build_opener", return_value=opener), mock.patch.object(fetch, "hub_token", return_value=None):
            with self.assertRaisesRegex(ValueError, "hf auth login"):
                fetch.download(url, self.base / "missing", 3)
        with mock.patch.object(fetch, "open_hub", side_effect=HTTPError(url + "?signed=SECRET", 403, "Bearer SECRET", {}, io.BytesIO())):
            with self.assertRaisesRegex(ValueError, "read access") as error:
                fetch.download(url, self.base / "denied", 3)
        self.assertNotIn("SECRET", str(error.exception))
        self.assertFalse((self.base / "missing").exists())
        self.assertFalse((self.base / "denied").exists())

    def test_redirects_never_forward_token_to_storage_or_other_origins(self):
        handler = fetch.HubRedirectHandler()
        original = Request("https://huggingface.co/owner/repo/resolve/rev/file")
        original.add_header("Range", "bytes=0-1023")
        original.add_unredirected_header("Authorization", "Bearer hf_test_only")
        for target in ("https://cdn.example/file?signature=SIGNED", "https://huggingface.co:444/file"):
            with self.subTest(target=target):
                redirected = handler.redirect_request(original, None, 302, "Found", {}, target)
                self.assertIsNone(redirected.get_header("Authorization"))
                self.assertEqual(redirected.get_header("Range"), "bytes=0-1023")
        same = handler.redirect_request(original, None, 307, "Temporary", {}, "https://huggingface.co/api/resolve-cache/file")
        self.assertEqual(same.get_header("Authorization"), "Bearer hf_test_only")
        for target in ("http://huggingface.co/file", "file:///tmp/file", "https://user:pass@cdn.example/file"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "unsafe download redirect"):
                handler.redirect_request(original, None, 302, "Found", {}, target)
        with mock.patch.object(fetch, "hub_token") as token:
            with self.assertRaisesRegex(ValueError, "HTTPS Hugging Face"):
                fetch.open_hub("https://other.example/file")
            token.assert_not_called()

    def test_install_failure_rolls_back_only_new_resources(self):
        # Seed cache without installing, so the injected failure targets publication.
        with self.assertRaises(ValueError):
            self.restore(verify_only=True)
        original = fetch.os.link
        count = 0
        def link(source, dest):
            nonlocal count
            count += 1
            if count == 3:
                raise OSError("injected install failure")
            return original(source, dest)
        with mock.patch.object(fetch.os, "link", side_effect=link):
            with self.assertRaisesRegex(OSError, "injected"):
                self.restore()
        self.assert_not_installed()
        self.assertFalse((self.root / "artifacts").exists())
        self.assertEqual((self.model / "README.md").read_bytes(), b"Model card")
        self.assertEqual(self.restore()["installed_files"], 5)

    def test_concurrent_install_and_cache_symlinks_are_rejected(self):
        with fetch.install_lock(self.root):
            with self.assertRaisesRegex(ValueError, "Another resource installation"):
                self.restore()
        outside = self.base / "outside"
        outside.mkdir()
        (self.root / ".cache/anchor-download/archives").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.restore()
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
