# v0.7.0 RC — Boundary Refiner

- Base: unchanged v0.6.0 Residual Guard.
- Adds frozen V070_RAW1_SHRINK_ONLY_BOUNDARY_REFINER.
- Scope: existing V13 residual cuts only.
- Invariant: SHRINK_ONLY; never expands or creates deletion.
- Default enabled in this RC runtime; explicit env=0 provides rollback.
- Frozen artifact SHA-256: d4fa9eac9d0409a897092846176154d177faee14f66a67358cce1a9abdca9d25.
- RJ259152 full standard-pipeline A/B: +5.694 s correct over 60 s truth,
  accuracy +9.49 pp, KEEP survival +28.79 pp, DELETE removal unchanged.
- RJ352004 negative control: unchanged.
- Fresh-extract packaged G5: PASS.
  - full standard source: ok=1, rejected=0, failed=0;
  - final report status=OK; final duration 580.617 s;
  - V13 regions=10, shrink=4, proposed rescue=26.721 s;
  - post-audit / join / final-cleanup converged;
  - CLAP final target gate KEEP; vocal-prominence gate KEEP;
  - cold/warm V13 regions, production cuts and candidate cuts exact;
  - full boundary shadow exact except timing; warm raw cache 100% hit.
- Cold/warm diagnostic float drift was eliminated by quantizing newly encoded
  raw frames to the persisted float16 representation before first-use.
- Local status: READY_FOR_PROMOTION. Public v0.6.0 remains unchanged until
  the v0.7.0 release is explicitly published.

- Product routing fix: engine/GUI output-directory routing is now honored.
  Single-file runs write directly to the selected output directory; folder
  scans preserve each source's relative subdirectory. With no override, legacy
  _ASMR_processed behavior is unchanged.
- Routing unit smoke PASS and full 83-test regression is 82 PASS + 1
  pre-existing data-dependent skip.
