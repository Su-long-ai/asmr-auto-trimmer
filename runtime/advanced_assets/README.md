# Optional advanced assets

The public Core release intentionally does not redistribute locally fine-tuned or
provenance-sensitive weights (AOXO ASMR fine-tune, ASMR-Sound-Event-Detection checkpoint/source,
local X3 vocal heads, YAMNet conversion, etc.). The runtime treats these layers as optional/fail-open.

Advanced users may place compatible assets under the paths expected by the
bridges, or configure their own deployment. This does not affect the V9
preference veto, V7 M2D core, CLAP target gate, ASR cleanup, quiet/discontinuity
editing, or normal export path.
