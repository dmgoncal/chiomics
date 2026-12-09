"""Controlled benchmark of intermediate-fusion operators in an XVAE."""

import os

# Deterministic cuBLAS; must be set before CUDA is initialised.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
