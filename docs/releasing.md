# Releasing source, models and resources

[English](releasing.md) · [中文](releasing.zh.md) · [Documentation](index.md)

Source, documentation, models and platform resources have separate identities. See [resources](resources.md) for restoration and [beta testing](beta_testing.md) for first use. The three release archives use the installer described there. Hugging Face downloads are pinned to the uploaded revision. Local archive installation remains available. Old internal directory copies are not new installation packages.

## Delivery components

| Artifact | Identity | Contents |
| --- | --- | --- |
| Source archive | Code commit/tag, `config/public_files.json`, packaging receipt | Code, configuration, documentation, licenses and provenance; no Git history |
| Default model | `policy/anchor_1_release_v0/model_manifest.json` | Encoder/decoder ONNX, native fixture, matching configuration and FK |
| Platform resources | `config/runtime_resources.json` | Robot assets and platform dependencies at original relative paths; per-file SHA256 |
| Planner | `config/planner_v52.json` | Four-file model/configuration package |
| Additional SDKs | Platform guide and vendor inventory | Pico service, PNL SDK, CUDA/TensorRT and selected input dependencies |

Manifests identify resources; they do not alter vendor licenses. Keep third-party notices and obtain Noitom separately; see [PNL dependencies](noitom_sdk.md). Personal calibration, private recordings, virtual environments, builds and engines are excluded from source/general resource packages. The reviewed default motion library is an explicit source-package exception.

## Maintainer beta-delivery checks

1. Select the code commit. Freeze a software tag after tests and independent installation pass; keep the model name `anchor_1_release_v0`.
2. Provide actual model, platform-resource and input-dependency sources; verify installed paths and SHAs.
3. State supported platforms, completed validation and [known limitations](beta_testing.md#known-limitations). Record source CI, numerics, simulation and physical feedback separately.
4. Retain code identity, model SHAs, resource/environment versions, receipts and CHANGELOG as one delivery record.
5. Have an independent tester install from an empty directory. Keep failures in the [checklist](beta_delivery_checklist.md); an installed maintainer machine is not sufficient.

After upload, set `release.status` to `available` and `release.revision` to the actual full 40-character Hub commit in `config/resource_downloads.json`. Keep the reviewed repo ID, archive names/sizes/SHAs and `SHA256SUMS` identity aligned with that revision. Run the default downloader from a fresh checkout and empty cache, then verify a repeat install before recording remote download acceptance. Do not enable a release solely on the strength of local tests. Do not publish unusable placeholder repository IDs or equate remote resource updates with updates on all devices.

## Assemble a complete resource tree

For Policy, Planner and Assets installation, use the [three-archive installer](resources.md). It does not install all SDK/platform dependencies. To create a separate installation from an existing complete resource tree, use the assembler. It validates the whole manifest and is not a minimal platform-specific installer:

```bash
python3 scripts/package_release.py --check
python3 scripts/assemble_release.py --resources /path/to/anchor-resources --output /new/path/anchor-v0
cd /new/path/anchor-v0
python3 scripts/package_release.py --check
```

Input resources may include old extra files, but only listed, hash-matching resources are copied; resources cannot overwrite source. The output must not exist or lie inside the input tree. A failure removes only this output, preserving inputs. Rebuild environments, controller and engines at the target path, then restore personal calibration/recordings separately.

## Documentation and website

Code and operating documentation share a repository. The site builds the same Markdown, not a second set of HTML instructions. Selected Blog content/assets are migrated without Git history; retain provenance. Documentation PRs are built and checked. Publish only generated HTML, never the source root. See [site maintenance](site-maintenance.md).

## Create clean public source history

Internal history previously contained removed code and vendor files. For a public release, create clean history from the reviewed source archive instead of exposing internal history:

```bash
python3 scripts/check_source.py
python3 scripts/package_release.py /tmp/anchor-v0-source.tar.gz
mkdir /tmp/anchor-v0-public
tar -xzf /tmp/anchor-v0-source.tar.gz -C /tmp/anchor-v0-public
cd /tmp/anchor-v0-public/release
python3 scripts/check_source.py
git init -b main
git add .
git commit -m "chore(release): publish Anchor 1 deployment v0"
```

Use new output paths. The packager creates a `.tar.gz.json` receipt with archive and file SHAs. Review public prose, model metadata, asset provenance and licenses before release; packaging checks do not replace content review. Publish after the maintainer selects public repository/resource addresses; do not push internal refs/tags.

## Versions and compatibility

Software, model, transport protocol and TensorRT recipe versions are independent. Code fixes do not require a model rename. Legacy model entries remain compatible but are not the recommended beta path; old recordings/sessions are not migrated automatically. Stop with the old version's own entry before switching. A new launcher only manages its own sessions.

Use a matching model, contract, FK and native fixture. The current model defaults to V7; changes to models, runtimes or recipes require target acceptance. Do not move engines between machines. See [update/rollback](beta_testing.md#update-and-roll-back). Project-owned source follows [LICENSE](../LICENSE); inherited third-party portions follow [NOTICE](../NOTICE). Documentation consolidation does not alter licensing.
