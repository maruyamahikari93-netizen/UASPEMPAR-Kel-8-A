"""Uji deteksi matched filter pada frame yang dirangkai (untuk keperluan benchmark).
python bench/run_detect.py            -> frame sintetis
python bench/run_detect.py --radioml  -> RadioML (jalankan 'verify' dulu!)
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import numpy as np

import cpu_kernels as k


def load_frames(radioml):
    if radioml:
        with open(common.DATA / "RML2016.10a_dict.pkl", "rb") as f:
            d = pickle.load(f, encoding="latin1")
        X = np.concatenate([v for (_, snr), v in d.items() if snr == 18])
    else:
        z = np.load(common.DATA / "frames_sintetis_N2x128.npz")
        X = z["X"][z["snr"] == 18]
    return (X[:, 0] + 1j * X[:, 1]).astype(np.complex64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radioml", action="store_true")
    a = ap.parse_args()
    frames = load_frames(a.radioml)
    rng = np.random.default_rng(2026)
    common.RESULTS.mkdir(exist_ok=True)
    with open(common.RESULTS / "deteksi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_tambahan_db", "percobaan", "benar", "identik_seq_par"])
        for snr in (-20, -15, -10, -5, 0, 5):
            hit, same, trials = 0, True, 100
            for _ in range(trials):
                sel = frames[rng.choice(len(frames), 20, replace=False)]
                target = int(rng.integers(20))
                h = sel[target].copy()
                x = sel.ravel()
                sigma = np.sqrt(np.mean(np.abs(x) ** 2) * 10 ** (-snr / 10) / 2)
                noise = rng.normal(0, sigma, x.size) + 1j * rng.normal(0, sigma, x.size)
                x = (x + noise).astype(np.complex64)
                y = k.corr_par(x, h)
                same &= common.rel_error(k.corr_seq(x, h), y) < common.THRESHOLD
                energy = np.convolve(np.abs(x) ** 2, np.ones(h.size), mode="valid")
                score = np.abs(y) / np.sqrt(energy)  # korelasi ternormalisasi
                hit += int(np.argmax(score)) == target * h.size
            w.writerow([snr, trials, hit, same])
            print(f"SNR tambahan {snr:>4} dB: terdeteksi {hit}/{trials}, seq==par: {same}")


if __name__ == "__main__":
    main()
