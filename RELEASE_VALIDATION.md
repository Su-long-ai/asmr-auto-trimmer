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
