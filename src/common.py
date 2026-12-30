"""Pengaturan bersama. WAJIB diimpor sebelum numpy agar thread BLAS/OpenMP terkunci."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "verified" / "topik_a"
RESULTS = ROOT / "results"
SIZES = [10**4, 10**5, 10**6, 10**7]
L_TEMPLATE = 128   # panjang template matched filter
L_BLOCK = 1000     # panjang tiap FFT pada skenario batch
THRESHOLD = 1e-4   # ambang error relatif (TOR)


def load_stream():
    path = DATA / "iq_stream_10M_complex64.npy"
    if not path.is_file():
        raise SystemExit(f"Data tidak ditemukan: {path}")
    x = np.load(path)
    assert x.dtype == np.complex64
    return x


def rel_error(ref, out):
    """||ref - out|| / ||ref|| dihitung dalam complex128."""
    ref = np.asarray(ref, dtype=np.complex128).ravel()
    out = np.asarray(out, dtype=np.complex128).ravel()
    return float(np.linalg.norm(ref - out) / np.linalg.norm(ref))
