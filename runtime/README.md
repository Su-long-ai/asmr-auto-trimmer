# ASMR Auto Trimmer Runtime v0.7.2

Audio behavior is unchanged from v0.7.0 Boundary Refiner.

v0.7.2 adds external-asset reuse:
- ASMR_MODEL_ROOT selects an existing validated model tree.
- ASMR_PYTHON selects an existing validated Python/CUDA environment.
- ASMR_M2D_REPO / ASMR_M2D_CHECKPOINT / ASMR_AUDIOSETFIT_SRC remain supported.
- verify_install.py validates the selected environment before it is marked ready.
- Managed/resumable installation remains the fallback.

Production Boundary Refiner remains SHRINK_ONLY on existing V13 residual cuts.
