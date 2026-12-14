# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
import tempfile
from pathlib import Path
import unittest
from scripts.check_docs_site import check


class DocsSiteTests(unittest.TestCase):
    def test_valid_local_links_and_external_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'index.html').write_text('<a href="other.html#目标">go</a><a href="https://example.org/missing">external</a>')
            (p/'other.html').write_text('<p id="目标">target</p><img src="icon.svg">')
            (p/'icon.svg').write_text('<svg/>')
            self.assertEqual(check(p), (2, 2))

    def test_missing_anchor_resource_and_escape_fail(self):
        for link in ('#absent', 'missing.png', '../outside.html', '%2e%2e/outside.html'):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                (p/'index.html').write_text(f'<a href="{link}">bad</a>')
                with self.assertRaises(ValueError):
                    check(p)
