"""Thesis experiments: framework ablations (Chapter 6) and glycosylation (Chapter 8)."""

import os

# Deterministic cuBLAS; must be set before CUDA is initialised.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
