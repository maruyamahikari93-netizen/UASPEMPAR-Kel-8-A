"""Kernel CPU: sekuensial (baseline absolut) dan paralel."""
import common  # noqa: F401  (kunci thread dulu)
import numpy as np
import scipy.fft
from numba import njit, prange


# ---------- FFT ----------
def fft_seq(x):
    return np.fft.fft(x)


def fft_par(x, p):
    # Catatan: untuk SATU FFT 1-D, workers tidak membagi pekerjaan.
    return scipy.fft.fft(x, workers=p)


def fftbatch_seq(x):
    return np.fft.fft(x.reshape(-1, common.L_BLOCK), axis=-1)


def fftbatch_par(x, p):
    # Banyak FFT pendek: di sini workers membagi baris ke beberapa thread.
    return scipy.fft.fft(x.reshape(-1, common.L_BLOCK), axis=-1, workers=p)


# ---------- Korelasi / matched filter: y[n] = sum_k x[n+k] * conj(h[k]) ----------
@njit(cache=True)
def corr_seq(x, h):
    m = x.size - h.size + 1
    y = np.empty(m, np.complex64)
    for n in range(m):
        acc = 0j
        for k in range(h.size):
            acc += x[n + k] * np.conj(h[k])
        y[n] = acc
    return y


@njit(parallel=True, cache=True)
def corr_par(x, h):
    m = x.size - h.size + 1
    y = np.empty(m, np.complex64)
    for n in prange(m):
        acc = 0j
        for k in range(h.size):
            acc += x[n + k] * np.conj(h[k])
        y[n] = acc
    return y
