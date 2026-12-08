# Beta delivery checklist

[English](beta_delivery_checklist.md) · [中文](beta_delivery_checklist.zh.md) · [Documentation](index.md)

Updated 2026-12-05. **Done** requires files or acceptance evidence; **in progress** means active changes; **pending validation** is not a pass; **awaiting delivery** depends on the maintainer; **planned** is future work.

## Agreed delivery principles

- Model: `anchor_1_release_v0`; reference feedback; relocate on hardware.
- Code and operating docs share a repository. Migrate selected Anchor1-Blog content/assets without its Git history.
- Policy, Planner and Assets use three archives. Local installation and fresh public downloads are verified. Network downloads use the pinned Hub revision.
- 2026-12-02: reuse the adapted layout. One archive extracts at the repository root into `_assets/` and `deploy/`, retaining `_assets/deploy -> ../deploy`; assets need not all be regrouped under `_assets`.
- Public resource verification uses one archive SHA256, without a new public per-file release manifest. Keep existing internal runtime/model manifests and local review records. The current names are `anchor_1_release_v0_policy.tar.gz`, `anchor_planner.tar.gz` and `anchor_assets.tar.gz`, with one `SHA256SUMS` file. Upload and complete public downloads are verified at the pinned revision.
- Use actual beta resource sources, not placeholder download addresses.
- Retain the model and reference/relocate defaults. The maintainer authorized same-session Planner/teleoperation switching on 2026-12-02; hand control is disabled by default.
- Private development history is not directly published.

## Beta delivery work

| ID | Item | Status | Evidence / completion criterion |
| --- | --- | --- | --- |
| B01 | Maintain this checklist | Done | Update status and evidence each round |
| B02 | Model description, defaults and hardware controls | Done | README, operating guide and model card aligned |
| B03 | Record onsite scope | Done | User reported normal PNL flow on 2026-11-30; distinguish it from offline/full hardware acceptance |
| B04 | Git/source-package boundaries | Done | Untracked 11 old-model files and four internal tools; local originals retained; Git-boundary audit added |
| B05 | Restore models and verify SHAs | Done | [Resources](resources.md); eight restore/conflict/tamper/rollback tests; actual three-file restore and seven-file identity checks |
| B06 | Three-archive download and install | Done | Public `ArchonRobotics/anchor` at `c04b5c865c83315ed39ee931a7c63db21638f2a9`; fresh anonymous download of all three archives, all SHAs, 506 resource entries, repeat installation and verification-only passed |
| B07 | Reuse adapted assets | Packaging/identity checked | 491 files and one relative symlink; two macOS metadata files removed; 73 core assets and 492 entries match device 113. SDK/model separate; independent installation pending. See [layout](resources.md#asset-package-layout) |
| B09 | PNL SDK source/install boundary | Done | Authorized SDK obtained separately; import checks documented |
| B10 | Blog/docs share Markdown source | Done | Local build passed; old instructions/private sharing scripts not copied |
| B11 | Docs build, links and publishing scope | Done | CI preview; Pages receives generated HTML only; no automatic beta publication |
| B12 | Version/contribution/issue reporting | Done | CHANGELOG, CONTRIBUTING, beta guide, issue template |
| B13 | Independent clean installation | Pending validation | New tester installs, validates and performs onsite steps with a report |
| B15 | Same-session Planner/teleoperation | Implementation/offline/simulation done; hardware pending | Pico A+X, four-button stand/STOP, Menu pause/resume; PNL M |
| B14 | Freeze first beta tag | Pending validation | Complete B13/platform acceptance and bind code/model/resources/docs |

## Before public release

| ID | Item | Status | Completion criterion |
| --- | --- | --- | --- |
| R01 | Model provenance metadata/public prose | Planned | Review internal traceability fields in contract/numeric manifests; if identity changes, rebind/revalidate without changing ONNX |
| R02 | Separate paper/current-model results | Planned | Research results identify source; model card cites matching-version acceptance |
| R03 | Full brand/research site migration | Planned | Reviewed content/assets; maintainer archives/redirects original Blog |
| R04 | Model/SDK/asset/source licenses | Planned | Preserve NOTICE and original licenses |
| R05 | Public history and website | Planned | Reviewed source archive, then explicit publication after addresses are set |
| R06 | Legacy launch compatibility/deep layout | Planned | Keep forwarding compatibility; not a beta prerequisite |

## Change log

- 2026-12-01: created checklist; confirmed Blog history exclusion and later maintainer-provided Hugging Face sources; completed first delivery cleanup and separated done/pending items.
- 2026-12-01: read-only NAS snapshot audit: 2,926 files, 614.88 MiB; analyzed default XML/mesh dependencies and distribution boundaries; did not delete snapshot or change runtime manifest.
- 2026-12-01: downloaded full snapshot to the requested local directory and verified all SHAs; retained original backup, generated a 79-file core candidate and per-file cleanup record; 70 mesh references resolved. No public upload or assembler/robot changes.
- 2026-12-01: removed local old-copy `external_dependencies/revo2/` and `archive/` (1,111 files); remaining 1,815 SHAs passed. Kept original receipt plus remaining-file inventory; NAS/core candidate unchanged.
- 2026-12-01: removed old local `gear_sonic_deploy/g1/`, `gear_sonic_deploy/reference/` and `terrain/` (188 files). Names/sizes for remaining 1,627 passed. Extra full SHA reread was interrupted by AppleDouble I/O; original SHA record retained; NAS/core unchanged.
- 2026-12-01: removed one duplicate `feedback_fk/checkpoint_*.xml` alias, retaining the standard XML. Standard/core FK hashes unchanged; 1,626 local files; NAS untouched.
- 2026-12-01: maintainer requested original-layout `_assets`; stopped using the rearranged candidate. Earlier candidate evidence identifies those bytes, not an adopted layout. NAS was the November 26 cloud snapshot; current SSH entry returned 404, so newer cloud differences were unverified.
- 2026-12-01: removed H2-only assets/metadata: 80 files, 64.30 MiB. G1 scene/FK hashes unchanged; 1,546 files, 334.77 MiB. Assessed 236 Finder/AppleDouble/Python cache files for later cleanup; real shared libraries retained.
- 2026-12-01: removed one personal calibration, 236 cache/metadata files, empty `tmp/` and 36 `__pycache__` directories. Remaining 1,309 files, 334.32 MiB, all SHAs passed. Updated inventories/receipts and removed personal paths from README; NAS/cloud/robot unchanged; install mapping/runtime cache entries still pending.
- 2026-12-01: rechecked upload readiness without changing resources. Names/sizes matched for 1,309 files; no personal/cache data; ten XML/URDFs parsed; 70 default meshes and all relative/include/package references resolved. Public README, SHA/version information, provenance/licenses and install mapping still needed work. Previous full SHA check remained valid; this run checked key SHAs only.
- 2026-12-01: rewrote asset README for actual directories/uses, placement, separate model/Planner/startup resources, calibration and licenses; removed stale/internal text and dead links. Only README changed; inventory updated to 1,309 files, 334.31 MiB. Packaging/provenance/install work remained pending; no upload.

- 2026-12-02: narrowed public platform documentation as requested, removing onboard-only setup/simulation/results and historical references. Updated both languages/navigation; originals retained outside the repo. Runtime code/scripts unchanged.

## Validation records

- 2026-12-02: after platform-doc cleanup, strict Sphinx build passed; 28 pages and 2,206 local links/resources checked; two documentation and 17 release-boundary tests passed.

- 2026-12-02: confirmed adapted layout. Generated `anchor_assets_20261202.tar.gz` (71,435,487 bytes), SHA256 `2993502ff74bf37175d2d6bf84516c0acbcfeb40087ab50841682aa6b9d03397`. All 491 retained files matched old bytes; one relative symlink valid; 73 core assets, 70 default meshes and 492 runtime entries matched. Removed two metadata entries; 17 boundary tests passed.
- 2026-12-02: read-only live audit of device 113 at `ff08afe`: `_assets/deploy -> ../deploy`; all 492 package entries matched; worktree clean. No robot file changes/motor startup. Upload and push for that round were still pending.

- 2026-12-02: audited supplied `anchor_assets_20261115.zip`. Inner archive SHA matched; 493 file SHAs and one symlink passed; 73 core assets matched `assets_manifest.json`, 494 entries matched runtime inventory. Paths/scanned text had no `gear_sonic` naming; startup/Pico baseline present, with two macOS metadata files. No policy, SDK/platform libraries or offline recordings: not a full environment. Read-only audit and review copy only; included MuJoCo evidence was historical, not rerun.

- Restoration: local/NAS directory behavior verified; pinned-Hub interface tests passed, real remote download pending address.
- Source: all 154 isolated Linux source-package regressions passed, including restoration, site checks, no-Pico setup and boundaries.
- Docs: strict build had no warnings; 31 pages passed links/resources/anchors. CI saves previews; publishing requires manual dispatch.
- Model: ONNX, contract, numeric manifest/fixture, FK and observation YAML unchanged; only model-card prose metadata edited.
- This documentation/resource round did not rerun GPU/full simulation/hardware control, replace robot running directories or create a beta tag. Subsequent switching checks are recorded below.

### 2026-12-02 mode-switching validation

- Built full controller in an independent Archon PC directory. Eleven C++ groups passed: round-trip modes, stale-frame removal, state revisions, STOP priority and stick loss.
- Twenty-seven Pico tests passed, including real local REQ/REP switching, Menu, body-stream loss, stalled clocks, transport recovery and four-button STOP. SDK was simulated; no physical headset acceptance.
- Python supervisor 40, control client six and launcher 23 tests passed. Policy TensorRT numerics and CUDA Graph replay/fallback/reinitialize passed.
- MuJoCo loopback passed Planner IDLE → fixed-FK teleop → Planner, pause/resume, 0.7 m misaligned-target rejection to standing, return to Planner and STOP. Each stage checked no virtual support, root height > 0.5 m and tilt < 20°. FK-aligned test input is not live-human/tracking-accuracy evidence.
- Planner ORT/TRT comparison passed; both policy graphs ready. Physical PNL/Pico, individual controller disconnects and robot motion remained unverified; no motors started.
- Final strict docs build: 28 pages, 2,213 links/resources; 19 boundary/documentation tests passed.

- 2026-12-02: aligned both languages on Pico service/listener checks, headset connection/calibration order, READY_FOR_STAND, complete hand-controller controls and 0.3/0.5 m/s gaits. Four-button stand applies during preparation; after policy startup it is STOP. Wear-test pages link to the shared service instructions.

### 2026-12-04 English-first documentation and offline examples

- English is now the default for the project entry, documentation index, site and all current guides. Chinese counterparts use `.zh.md`; former `.en.md` URLs share the canonical English content.
- Added the nine-motion library to both indexes and the project README, with bilingual replay controls and matching IDs/durations. Examples use the included Squat (04) recording; no separate old Pico example is required.
- Removed obsolete documentation snapshots and their redirect pages; historical commits remain available in Git. Updated the existing source allowlist to the current nine motions and bilingual docs.
- Strict Sphinx build passed for 48 pages; documentation and source-package tests passed (20 tests). Commands and recorded SHA identities were compared across languages. This round changes documentation/build metadata, not models, motion bytes or controller behavior.

### 2026-12-05 release resource installer

- Added `scripts/download_resources.py` for the three archives and `SHA256SUMS`. It stages and verifies complete contents, preserves matching resources and local calibration/engines, rejects conflicts and unsafe paths/links, and rolls back newly installed files on handled failures. Existing model-only restoration remains supported.
- Sixteen installer tests passed. A clean source checkout installed the actual local packages: 506 entries checked, 499 missing entries installed, seven source-owned files reused. Repeat installation changed zero resources; verification-only passed. Personal calibration, a local engine and `_assets/deploy -> ../deploy` were checked after every run.
- At this initial local-only stage, the default network path was disabled until an uploaded immutable revision could be confirmed. Local success is not remote-download evidence. No SDK installation, GPU acceptance, robot connection or motor startup was performed in this round.

### 2026-12-05 private Hugging Face download acceptance

- Pinned `ArchonRobotics/anchor` to `c04b5c865c83315ed39ee931a7c63db21638f2a9`. API readback confirmed that the repository remained private; anonymous access was rejected with login guidance. No visibility setting was changed.
- Downloaded all three complete archives from an empty cache using the actual installer and existing authorized login. Archive sizes and SHA256 matched. Installation checked 506 entries, installed 499 missing entries and reused seven source-owned files; repeat installation and verification-only changed zero resources. Local calibration, a machine engine and the shared relative deploy link were preserved.
- Authentication reads existing login settings only when anonymous access fails. Tests cover credential precedence, disabled implicit authentication, redacted errors and removal of authorization headers across origins. Large files use up to eight bounded range requests with exact range checks and whole-archive SHA verification; unsupported range servers use a single stream.
- Twenty-five installer tests and 53 related tests passed. English/Chinese commands match. This acceptance covers resource delivery and installation, not SDK setup, GPU engines or physical operation; no motors were started. Public anonymous download of these archives will be checked after the maintainer changes visibility.

## 2026-12-05 — Documentation navigation

- [x] Split installation, first simulation, replay, PNL, Pico, mode switching, coordinates and configuration into task guides.
- [x] Connect the root README and bilingual indexes; use the same Markdown for GitHub and Sphinx.
- [x] Keep detailed maintainer records in source only, outside rendered pages and search.
- [ ] Review the local website preview, choose its final URL and then publish/update the README badge.

Verification: strict Sphinx build passed (64 HTML pages); 4,927 local links/resources passed; 20 documentation/source-package tests passed. New bilingual task-guide command blocks match. Language navigation and source-only exclusions were checked in generated HTML. Browser automation timed out, so visual inspection remains pending. No live controller or motors were started.

## 2026-12-05 — Public resource download verification

- The unauthenticated HF API reported `private=false`. Tested the unchanged one-command installer from source commit `77f10531ae2f6a5e48bcb7d8959c3097f9247635` in a fresh source directory with an empty download cache and credentials disabled.
- Downloaded all three complete archives from the pinned revision and verified their sizes and SHA256 values. The first run checked 506 entries, installed 499 missing files and reused seven source-owned files; elapsed time on this Mac/network was 568.34 seconds.
- Repeat installation and `--verify-only` passed in 3.63 and 3.10 seconds, each changing zero resource files. Personal-file and local-engine sentinels were preserved, and `_assets/deploy -> ../deploy` resolved correctly.
- Removed the temporary source/resource/cache copies after success. This verifies resource delivery and installation; it does not add SDK, GPU or robot acceptance. Clarified that the optional local-copy tool refers to the same release model, not older weights.
- Removed the optional model-only copying section from the public resource guides. User installation now consistently uses `download_resources.py` for online download, local archives and verification.


## 2026-12-05 — MuJoCo offline replay quick start

- Quickstart now teaches preparation, manual standing, motion selection, explicit playback and in-session switching. MuJoCo offline input shares the hardware terminal supervisor; Isaac's previous startup flow is retained. Removed the visible moved-guide section in both languages and updated the related replay/simulation pages and root README.
- Archon PC loopback acceptance passed with MuJoCo 3.14.0 and the production TensorRT controller. Tested Squat (04), Bend and Reach (03), and Squat Walk (05): A cannot bypass manual standing, Enter does not play, B/EOF return to standing, and N switches from standing or during playback. Controller PID/session remained unchanged. The preselected `--motion` entry also requires S/A and retains N switching; both sessions stopped cleanly.
- 96 focused Python tests passed, plus 20 documentation/source-package checks. Strict Sphinx build and 4,890 local links/resources passed across 64 pages; bilingual command blocks match. The target engine numerical acceptance passed with encoder/decoder CUDA Graphs ready.
- Fixed the minimal Unitree Python SDK package's optional README handling and verified editable installation. The validation environment and build are isolated; existing environments were not modified.
- Scope: terminal and simulation-state acceptance, not a new nine-motion quality benchmark or hardware run. No motors were started. The viewer state/protocol tests passed; an interactive desktop viewer window was not inspected. Detailed machine receipts remain outside the source package.

- Follow-up: changed the first replay example to Single-Knee Kneel (07, 6.16 s) in Quickstart, the root README and the offline guide. Verified its recorded SHA and bilingual commands; this documentation-only edit adds no new motion-quality acceptance.

- Reorganized the bilingual offline guide around validation, menu startup, optional preselection, playback controls and custom recordings. Moved local status timeout details to Troubleshooting and clarified that the two-second retry window applies only to supervisor status queries; damping shutdown does not hold standing and may fail if control is unresponsive. Source inspection and strict site/link checks passed; no runtime behavior changed.

- 2026-12-07: removed “Use your own recordings” from both offline replay guides. This page now focuses on the supplied nine-motion library. Existing processing tools and runtime options remain available; no code was removed. Corrected the initial preview-validation claim: the build had failed because Sphinx was missing, and the link check had inspected stale HTML. Rebuilt all pages in a persistent docs environment, fixed the troubleshooting heading links, and verified the generated English/Chinese pages no longer contain the section or its custom-input table. Strict build, 4,916 local links and bilingual commands now pass. Browser inspection was blocked for the local file URL; HTML content was verified directly.

- 2026-12-07: simplified both motion-library guides by removing the menu-language statement and the conversion, scaling-option and SHA/acceptance paragraph. Verified the rebuilt pages, all nine manifest rows and 4,916 local links; strict site build passed.

- 2026-12-07: simplified both Planner guides to MuJoCo shortcuts, installation/resource links and installed paths. Removed legacy profile/migration and implementation details; explained ROBOT_IFACE with an enP8p1s0 example. Corrected default gait, speed selection and standalone standing preparation descriptions against the current entry points. Eight bilingual command blocks, script paths, rebuilt HTML and 4,912 local links passed; no runtime changes or new hardware acceptance.
- Planner follow-up: renamed the hardware section to “Hardware deployment” and removed its trailing acceptance-scope sentence in both languages. Rebuilt HTML and 4,910 local links passed.
- 2026-12-07: the bilingual PNL guide now instructs calibration before each session, overwriting config/pnl.json. Removed name and alternate-profile instructions. Rebuilt HTML, bilingual commands and 4,910 local links passed; runtime code was unchanged.
- PNL follow-up: removed the optional second-terminal switch/status paragraph from both guides; rebuilt pages and local links passed.
- 2026-12-07: consolidated simulation and hardware instructions into each of the four input guides, with simulation first. Removed the duplicate simulation page and sidebar entries; routed Isaac details to its dedicated guide and numerical replay to Validation. Updated root/index links, the mode diagram and public-source manifest; removed stale generated HTML. Documented automatic MuJoCo live-input standing versus manual hardware standing and retained manual offline replay. Eight rendered input pages, bilingual command blocks, launch-script paths, 654 source entries and 4,749 local links passed; strict site build produced 62 pages. Documentation only; no new runtime or hardware acceptance.
- 2026-12-07: unified Planner keyboard bindings across standalone, PNL/Pico hybrid and legacy keyboard paths: A/D strafe left/right; comma/period turn left/right while moving forward. Updated launch hints and bilingual controls. Three native CPU regression executables passed on Archon PC, covering movement vectors, heading/rate limits, watchdog, pause/stop and existing remote-input behavior. Strict docs build and 4,749 local links passed. No robot control was started; target deployments require rebuilding the controller.

- 2026-12-07: added Axis Studio BVH broadcast settings (ZXY, displacement, UDP and receiving-host port), mandatory Avatar alignment checks, kneeling/bending/walking troubleshooting and stable manipulation posture to both PNL guides. Clarified Axis Studio calibration versus operator capture, and rotation order versus facing convention. Both rendered pages, six matching command blocks, strict build and 4,779 local links passed; runtime behavior was unchanged.

- 2026-12-07: streamlined both mode-switching guides around session states, core controls and a first switching test; moved the full Pico button/gait tables into the Pico guides. Replaced the crowded state chart with a six-node bilingual flowchart, removed Mermaid statement separators from transition labels, and added theme-aware node, edge, marker and label colors. Headless Chrome rendered both diagram pages in both languages and themes; the actual theme button updated colors, and the narrow layout kept diagram scrolling inside its container. Strict build and 4,777 local links passed. File-URL preview blocked only theme webfonts; diagram rendering passed. No runtime changes.

- 2026-12-07: aligned both hardware-preparation guides into installation/build, host/interface, realtime permission, offline validation and input startup. Added the non-control chrt permission check, corrected validation-only calibration requirements, separated the four alternative validation commands and aligned replay with motion 07. Seven bilingual command blocks, script paths, current rendered pages, strict build and 4,802 local links passed. No runtime changes or robot actions.

- 2026-12-07: rewrote both Model inputs and outputs guides around anchor_1_release_v0: data flow, named ONNX tensors, exact input slices, target/history packing, feedback selection, diagnostics and clipped/scaled joint actions. Moved model override options to Configuration and corrected incoming option links. Removed historical model/recipe comparisons and startup/acceptance examples from the interface page. Checked dimensions against the model contract and recorded fixture metadata, and semantics against production observation/action code. Four headless-browser diagram/theme checks, strict build, 4,836 links and 654 public entries passed. Documentation only; no new inference or robot run.

- 2026-12-07: streamlined all seven bilingual Reference pages. Updated the controller protocol to its ten actions and eighteen reply fields, separated launcher prompts from controller states, distinguished dataset tokens from policy actions and joint targets, and reorganized configuration, coordinates, dependencies and Noitom setup. Removed old button workflows, internal publication history and repeated validation prose. Added wrapping for long inline API names. Strict build, 4,842 local links, 654 public entries, 28 page/theme checks and three narrow layouts passed; generated sources match all fourteen pages. Runtime files unchanged.

- 2026-12-07: removed Root scale and mode-entry alignment sections from both Coordinates and calibration pages. Strict build, 4,826 local links, generated-source equality and rendered-article removal checks passed.

- 2026-12-08: removed Troubleshooting and Development from both website navigation trees and documentation indexes. Their eight localized pages are excluded from rendered HTML, copied Markdown and search; repository maintenance sources remain available. Cleared incoming public guide links, updated the root README, and removed stale preview files. Clean strict build, 4,002 links, 54 pages with exactly three groups, search/output absence and 654 source entries passed.
