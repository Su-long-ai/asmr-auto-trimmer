# ASMR Auto Trimmer v0.7.1 — Installer UX hotfix

v0.7.1 keeps the v0.7.0 Boundary Refiner audio pipeline unchanged.

Installer/launcher fixes:
- Environment check is now strictly local/read-only: it never downloads or installs.
- Installation/update is a separate explicit action.
- Installation supports Pause / Continue / Cancel.
- Pausing stops the current installer process tree while preserving partial downloads and caches.
- Direct curl downloads use .part files plus HTTP resume (-C -).
- Existing v0.7.0 runtime/model/cache directory is reused automatically when present.
- Start Processing never auto-installs; when the environment is incomplete it asks the user to install explicitly.
- The selected output directory fix from v0.7.0 remains unchanged.

Audio model/policy: identical to v0.7.0.
