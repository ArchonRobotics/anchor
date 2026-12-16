"""Build the checked-in Markdown as the version-matched documentation site."""
from pathlib import Path
import os
import re
import subprocess
from urllib.parse import quote, unquote, urlsplit

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SOURCE_REPOSITORY = "https://github.com/ArchonRobotics/anchor"
project = "Anchor 1"
paper_subtitle = "Precise and Stable Humanoid Control for Whole-Body Manipulation"
paper_title = f"{project}: {paper_subtitle}"
author = "Archon Robotics"
copyright = "2026, Archon Robotics; see repository LICENSE and NOTICE"
release = (ROOT / "VERSION").read_text().strip()
extensions = ["myst_parser", "sphinx_copybutton", "sphinxcontrib.mermaid"]
source_suffix = {".md": "markdown"}
root_doc = "index"
language = "en"
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 6
myst_fence_as_directive = ["mermaid"]
exclude_patterns = [
    "build", "_build", "_static/**", "_templates/**",
    # Keep maintainer notes outside the user-facing guide.
    "troubleshooting*.md", "validation*.md", "contributing*.md",
]
templates_path = ["_templates"]
html_sidebars = {"**": ["anchor-brand.html", "anchor-links.html",
                         "search-button-field.html", "anchor-sidebar.html"]}
html_theme = "sphinx_book_theme"
html_title = f"{paper_title} · Documentation"
html_favicon = "_static/anchor-emoji.svg"
html_context = {"anchor_paper_title": paper_title,
                "anchor_paper_subtitle": paper_subtitle}
html_static_path = ["_static"]
html_css_files = ["anchor.css"]
html_theme_options = {
    "repository_url": SOURCE_REPOSITORY,
    "use_repository_button": True,
    "show_toc_level": 2,
    "show_navbar_depth": 1,
    "show_prev_next": False,
}
html_show_sourcelink = True
html_copy_source = True
# Mermaid diagrams are enhancement-only; the accompanying prose is authoritative.
mermaid_version = "11.4.1"


def source_ref():
    requested = os.environ.get("DOCS_SOURCE_REF") or os.environ.get("GITHUB_SHA")
    if requested:
        return requested
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


SOURCE_REF = source_ref()


def resolve_source_links(app, docname, source, link_from=None):
    """Link source files to this revision; don't duplicate them in the site."""
    current = DOCS / (docname + ".md")

    def replace(match):
        target = match.group(2)
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path or target.startswith("#"):
            return match.group(0)
        resolved = (current.parent / unquote(parsed.path)).resolve()
        try:
            relative = resolved.relative_to(ROOT)
        except ValueError:
            return match.group(0)
        document = resolved.relative_to(DOCS).as_posix() if resolved.is_relative_to(DOCS) else None
        rendered = (document is not None and document.endswith(".md")
                    and document[:-3] in app.env.found_docs)
        if rendered and link_from is not None:
            parent = (DOCS / (link_from + ".md")).parent
            target = quote(os.path.relpath(resolved, parent), safe="/")
            if parsed.fragment:
                target += "#" + parsed.fragment
            return match.group(1) + target + match.group(3)
        if rendered or (document and document.startswith("_static/")):
            return match.group(0)
        if not resolved.exists():
            return match.group(0)  # Keep missing paths visible to Sphinx/checks.
        if not SOURCE_REF:
            raise ValueError("Set DOCS_SOURCE_REF to the source commit when building an archive")
        url = f"{SOURCE_REPOSITORY}/blob/{quote(SOURCE_REF, safe='')}/{quote(relative.as_posix(), safe='/')}"
        if parsed.fragment:
            url += "#" + parsed.fragment
        return match.group(1) + url + match.group(3)

    # These docs use standard inline Markdown links, also inside table cells.
    source[0] = re.sub(r"(\]\()([^\s)]+)(\))", replace, source[0])


def resolve_include_links(app, relative_path, parent_docname, source):
    """Rebase included documentation links and preserve source-file links."""
    resolve_source_links(app, Path(relative_path).with_suffix("").as_posix(), source,
                         link_from=parent_docname)


def language_navigation(app, pagename, templatename, context, doctree):
    """Use each language's existing toctree as the sole sidebar source."""
    from sphinx import addnodes

    chinese = pagename.endswith(".zh")
    home = "index.zh" if chinese else "index"
    top_pages = []
    groups = []
    for tree in app.env.get_doctree(home).findall(addnodes.toctree):
        if not tree.get("caption"):
            # Explicit labels identify top-level links. Skip the unlabeled language root.
            top_pages.extend({"name": name, "title": title}
                             for title, name in tree["entries"] if title)
            continue
        pages = []
        for title, name in tree["entries"]:
            pages.append({"name": name, "title": title or name})
        groups.append({"title": tree["caption"], "pages": pages})
    context["anchor_top_pages"] = top_pages
    context["anchor_navigation"] = groups
    context["anchor_home"] = home
    context["anchor_home_title"] = "文档首页" if chinese else "Documentation home"
    context["anchor_language"] = "zh" if chinese else "en"
    canonical = pagename.removesuffix(".zh").removesuffix(".en")
    context["anchor_english"] = canonical if canonical in app.env.found_docs else "index"
    other = canonical + ".zh"
    context["anchor_chinese"] = other if other in app.env.found_docs else "index.zh"


def setup(app):
    app.connect("source-read", resolve_source_links)
    app.connect("include-read", resolve_include_links)
    app.connect("html-page-context", language_navigation, priority=100)
