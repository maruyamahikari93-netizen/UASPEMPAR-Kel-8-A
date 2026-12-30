import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import numpy as np
import pytest

import cpu_kernels as k


@pytest.mark.parametrize("N", common.SIZES)
def test_kebenaran(N):
    stream = common.load_stream()
    x, h = stream[:N], stream[:common.L_TEMPLATE].copy()
    x128 = x.astype(np.complex128)
    ref_fft = np.fft.fft(x128)
    ref_batch = np.fft.fft(x128.reshape(-1, common.L_BLOCK), axis=-1)
    ref_corr = np.correlate(x128, h.astype(np.complex128), mode="valid")
    for ref, out in [
        (ref_fft, k.fft_seq(x)), (ref_fft, k.fft_par(x, 2)),
        (ref_batch, k.fftbatch_seq(x)), (ref_batch, k.fftbatch_par(x, 2)),
        (ref_corr, k.corr_seq(x, h)), (ref_corr, k.corr_par(x, h)),
    ]:
        assert common.rel_error(ref, out) < common.THRESHOLD
