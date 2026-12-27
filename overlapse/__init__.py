"""Overlapse: stitch overlapping photos into one picture."""
import os

# Work is already spread over threads and the GPU. BLAS starting its own threads on top only slows it down.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"
