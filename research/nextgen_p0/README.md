# Next-generation P0 benchmark

This directory is the evaluation authority for the next-generation ASMR engine.

Principles:
- Active user labels come only from `fresh_annotations/labels.json`.
- Album/group boundaries are never split across train/test folds.
- Primary metrics use verified `ORIGINAL_SOURCE` labels only.
- The two historical `LEGACY_TRIMMED_ARTIFACT` rows are retained as supplementary evidence until a verified mapping to the original source exists.
- Repeated/overlapping explicit verdicts are canonicalized by latest-verdict-wins on atomic intervals.
- Unknown audio is not treated as negative.
- Metrics are duration-weighted over explicitly labeled time only.

Build:
```
python research/nextgen_p0/benchmark.py build --labels D:\ASMR\_CURRENT_ASMR_PROJECT\fresh_annotations\labels.json --out research/nextgen_p0/generated
```

Evaluate a prediction JSON:
```json
{
  "sources": {
    "D:\\ASMR\\RJ...\\track.wav": {
      "keep": [[10.0, 30.0], [40.0, 55.0]]
    }
  }
}
```

A predictor may provide `keep` spans or `cuts` spans. Primary metrics:
duration-weighted accuracy, KEEP recall, DELETE recall, supervised seconds, missing source count, and mean cut count.
