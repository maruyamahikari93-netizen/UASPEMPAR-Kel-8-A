"""Benchmark CPU. Jalankan di laptop/PC lokal: python bench/run_cpu.py"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common  # harus sebelum numpy
import numba
import numpy as np
from threadpoolctl import threadpool_limits

import cpu_kernels as k


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=common.SIZES)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()

    stream = common.load_stream()
    h = stream[:common.L_TEMPLATE].copy()
    maxt = numba.config.NUMBA_NUM_THREADS
    threads = [p for p in a.threads if p <= maxt]
    if threads != a.threads:
        print(f"Peringatan: mesin hanya punya {maxt} thread logis; dipakai p={threads}")

    common.RESULTS.mkdir(exist_ok=True)
    out_csv = common.RESULTS / "cpu_runs.csv"
    failed = False
    with threadpool_limits(limits=1, user_api="blas"), open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "impl", "N", "p", "phase", "run", "time_s", "rel_err"])
        for N in a.sizes:
            x = stream[:N]
            x128 = x.astype(np.complex128)
            refs = {
                "fft": np.fft.fft(x128),
                "fftbatch": np.fft.fft(x128.reshape(-1, common.L_BLOCK), axis=-1),
                "corr": np.correlate(x128, h.astype(np.complex128), mode="valid"),
            }
            cases = {
                "fft": (lambda: k.fft_seq(x), lambda p: k.fft_par(x, p)),
                "fftbatch": (lambda: k.fftbatch_seq(x), lambda p: k.fftbatch_par(x, p)),
                "corr": (lambda: k.corr_seq(x, h), lambda p: k.corr_par(x, h)),
            }
            for name, (seq, par) in cases.items():
                todo = [("seq", 1, seq)]
                todo += [("par", p, lambda p=p: par(p)) for p in threads]
                for impl, p, fn in todo:
                    numba.set_num_threads(p)
                    t, out = timed(fn)  # warm-up (JIT/plan), dicatat terpisah
                    err = common.rel_error(refs[name], out)
                    w.writerow([name, impl, N, p, "warmup", 0, t, err])
                    times = []
                    for r in range(1, a.runs + 1):
                        t, out = timed(fn)
                        err = common.rel_error(refs[name], out)
                        failed |= not err < common.THRESHOLD
                        times.append(t)
                        w.writerow([name, impl, N, p, "run", r, t, err])
                    f.flush()
                    print(f"{name:8s} {impl} p={p} N={N:>8d} "
                          f"median={np.median(times):.6f}s err={err:.2e}")
    print(f"\nTersimpan: {out_csv}")
    if failed:
        raise SystemExit("GAGAL: ada error relatif >= 1e-4")
    print("LOLOS kriteria kebenaran")


if __name__ == "__main__":
    main()
