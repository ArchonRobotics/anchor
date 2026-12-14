#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Check generated local HTML links without requesting external URLs."""
import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.links = set(), []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.add(attrs['id'])
        if tag == 'a' and attrs.get('name'):
            self.ids.add(attrs['name'])
        for attribute in ('href', 'src'):
            if attrs.get(attribute):
                self.links.append(attrs[attribute])


def check(root):
    root = Path(root).resolve(strict=True)
    # Theme assets include unrendered Jinja HTML fragments, not navigable pages.
    pages = {p.resolve(): Page(p.read_text()) for p in root.rglob('*.html')
             if p.relative_to(root).parts[0] not in {'_static', '_sources'}}
    if not pages or not (root / 'index.html').is_file():
        raise ValueError('Expected generated documentation with index.html')
    errors, count = [], 0
    for source, page in pages.items():
        for link in page.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or link == '#':
                continue
            count += 1
            target = (source.parent / unquote(parsed.path)).resolve() if parsed.path else source
            if not target.is_relative_to(root):
                errors.append(f'{source.name}: link escapes site: {link}')
                continue
            if target.is_dir():
                target = target / 'index.html'
            if not target.is_file():
                errors.append(f'{source.name}: missing local target: {link}')
            elif parsed.fragment and target in pages and unquote(parsed.fragment) not in pages[target].ids:
                errors.append(f'{source.name}: missing anchor: {link}')
    if errors:
        raise ValueError('\n'.join(errors))
    return len(pages), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path)
    args = parser.parse_args()
    try:
        pages, links = check(args.site)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Documentation check failed: {error}\n')
    print(f'PASS: {pages} HTML pages, {links} local links and resources')


if __name__ == '__main__':
    main()
