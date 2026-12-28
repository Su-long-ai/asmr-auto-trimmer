# v0.7.7 release verification

- 92/92 Python runtime regressions and setup/optional-model script syntax checks passed.
- Real Windows launcher visual and control contracts: both appearances, minimum/resized layouts, task-state, drag-and-drop, native scroll and dropdown interactions, Precise control, DPI and motion. 136 native incremental dropdown hover transitions passed without stale selection markers or highlights; all three dropdowns and 40 repeated open/close cycles passed.
- Native system-DPI rendering verified at 125% (120 DPI): client area 1300×888 instead of bitmap-scaled 1040×710. The build embeds the correct manifest. DPI changes between differently scaled monitors have not been separately verified.
- At the final validation display's 60 Hz setting, median animated paint interval was 8.428 ms with zero active animation clients after settling. In the previously validated 240 Hz candidate, median animated paint interval was approximately 4.4 ms. These are native paint update timings, not physical screen/compositor frame rates.
- Versioned payload contains 86 verified runtime files and the identity inventory. A v0.7.6 archive, tampered content and unknown entries are rejected by the v0.7.7 launcher before updating local files. Fresh/upgrade fixture, 0.7.7-to-0.7.6 rollback and re-upgrade pass; existing model fixture remains unchanged. Runtime root selection preserves existing 0.7.6 or legacy environments.
- Actual reusable-environment verification passed. Actual Windows launcher start-button execution of default and Precise modes preserves the previous accepted output bytes, exact guarded rollback and missing-model fallback. Two additional complete-file default outputs also match the previously accepted audio bytes.
- Runtime executable model/code hashes remain unchanged except the launcher-facing version strings, setup version marker and release documentation/manifest. No new user audio, preference records, local profiles, upstream checkpoint files or model weights are included. README preview images use synthetic source/output paths and fixture UI status.
- A complete fresh-machine third-party network installation was not repeated. No new accuracy or model-performance claim is made.

## v0.7.7 release asset SHA-256
- `ASMR-Auto-Trimmer-v0.7.7.exe`: `bd187c987ac681979ac061f76c955dcd554bc7be06ea4cb5af546023e89fd4fd`
- `runtime-v0.7.7.zip`: `53bb58ad7404733becc290f6688878569b301ff4625ddbec717515f7d3e2cd86`
- `SHA256SUMS.txt`: `5a8fab082c81e07f17e5784e6610807a98e965a592ffe81c7bc177bdabc24624`

---

# v0.7.6 release verification

- 92/92 Python regression tests passed.
- Installable C# launcher, tracked runtime package and exact embedded SHA-256 inventory built successfully.
- Correct archive accepted in fresh and upgrade fixtures; old, tampered and unknown-entry archives rejected before writing into the runtime. Existing model fixture preserved.
- Actual reusable-environment verification and ready marker passed with the packaged runtime. Normal setup and optional model-pack PowerShell scripts parse successfully.
- Actual packaged Windows launcher: default rendering is byte-identical to the accepted local candidate on two complete-file regressions; Precise opt-in, exact guarded rollback and missing-model fallback all passed.
- Full runtime text and serialized model metadata checked for local source identifiers; no newly published research corpus, recordings, personal verdict records or upstream checkpoint files. Learned heads retain their inference behavior.
- Scope: a full fresh-machine network installation of all third-party Python/model downloads was not repeated; the compatible local reuse path was actually verified. This release does not claim a new population-wide accuracy score.

## Release asset SHA-256

- `ASMR-Auto-Trimmer-v0.7.6.exe`: `0ac15c898b473c4e9d87d5839c5c1e7b6ec9000325eaa17443957aec6f233975`
- `runtime-v0.7.6.zip`: `0b6c7f676278f36225331fc521bead1205b96ca5ad47ecc5bda88c0c59b28b91`
- `SHA256SUMS.txt`: `97d54c2d50c6f5eefe0c7431c1a6e703281e9fd0b6502d97b759478f7e88aa2a`
