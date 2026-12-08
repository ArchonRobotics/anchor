# Documentation site maintenance

[English](site-maintenance.md) · [中文](site-maintenance.zh.md) · [Documentation](index.md)

Operating documentation and code share a repository. The site builds Markdown directly from `docs/`. Do not copy installation commands, controls or model defaults into old Blog HTML pages.

## Build locally

Use a separate Python 3.11+ environment; deployment packages, models and a robot are not required. From the repository root:

```bash
python3.11 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
.venv-docs/bin/python -m sphinx -W --keep-going -b html -d docs/build/doctrees docs docs/build/html
.venv-docs/bin/python scripts/check_docs_site.py docs/build/html
.venv-docs/bin/python -m http.server 8321 --bind 127.0.0.1 --directory docs/build/html
```

Open `http://127.0.0.1:8321/`. This preview binds locally and creates no tunnel or access token. Source archives without Git metadata must set `DOCS_SOURCE_REF` to the source commit so source links resolve to the correct revision. Website and repository content share one source.

## Pages and links

English is the default: use `name.md` for English and `name.zh.md` for Chinese. Every page must link to its counterpart. Update commands, controls, defaults and motion IDs in both languages together. Register pages in `index.md`, `index.zh.md` and both documentation indexes. The former `.en.md` URLs include the canonical English source for compatibility. Obsolete snapshots have been removed; Git history retains prior versions.

Links to source files or the root README resolve to files at the same source commit on GitHub. The entire code tree is not published as a website, and instructions are not duplicated in a separate HTML source.

Icons and brand colors came from the Anchor1-Blog draft; scope and provenance are recorded in [`_static/ASSET_CREDITS.txt`](_static/ASSET_CREDITS.txt). Old device illustrations, paper results and architecture graphics require individual review before being presented as current-model content. Blog Git history and temporary sharing scripts are not imported.

## Navigation and scope

`index.md` and `index.zh.md` define the three navigation groups. The sidebar reads those toctrees directly and shows only the current language; `README.md` provides the equivalent GitHub index. Keep commands in the task guide that owns them and link to it elsewhere. Compatibility `.en.md` pages include the canonical source.

Receipt histories, integration journals, delivery checklists and maintainer release procedures remain in Git but are excluded by `conf.py` from rendered pages, copied Markdown and site search. This exclusion does not remove them from the Git repository. It is a website navigation/publication boundary, not a Git-history cleanup.

The root README links to the versioned documentation source until a final hosted URL is selected. Change the badge and entry link together when publishing; do not insert a guessed site address.

## CI and publishing

On push and pull request, `.github/workflows/docs.yml` builds, checks and saves previews without publishing the site. Sphinx runs with `-W`, treating warnings as failures.

To publish reviewed content, the maintainer manually runs the workflow with `publish=true` and confirms GitHub Pages visibility. Only `docs/build/html/` is uploaded, excluding source root, models, SDKs and personal configuration. Beta content requires publication authorization.

Resource configuration pins the Hugging Face revision and archive hashes. Keep the documented access status, model/platform versions and validation scope aligned with the release.
