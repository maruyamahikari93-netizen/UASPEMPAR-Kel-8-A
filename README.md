[README (1).md](https://github.com/user-attachments/files/37081446/README.1.md)
# Proyek Akhir Sistem Paralel — Topik A
Akselerasi Pemrosesan Sinyal RF (FFT & Korelasi / Matched Filter): CPU Multi-Core vs. GPU

## 1. Spesifikasi Lingkungan

### Mesin Lokal (CPU Benchmark — WSL2)
- **Model CPU:** AMD Ryzen 5 7535HS with Radeon Graphics (3,30 GHz)
- **Core / Thread:** 6 core fisik / 12 thread logis
- **RAM laptop:** 16 GB (15,3 GB dapat dipakai)
- **RAM / Swap WSL2:** 7,4 GiB / 2,0 GiB
- **GPU laptop:** NVIDIA GeForce RTX 2050 4 GB (tidak dipakai dalam benchmark)
- **OS & Runtime:** WSL2 (Ubuntu 24.04), Python 3.12.3
- **Mode Daya:** [isi]

### Google Colab (GPU Benchmark)
- **GPU:** NVIDIA Tesla T4 (14,56 GB)
- **CUDA Runtime:** 12.9
- **Framework:** CuPy 14.3.0, Python 3.13.18 (pengukuran terpisah H2D, Kernel, D2H)

## 2. Dataset & Verifikasi
Data sintetis dibangkitkan secara deterministik.
- **Skrip:** `download_verified_datasets.py` [isi versi dan seed]
- **Berkas:**
  - `verified/topik_a/frames_sintetis_N2x128.npz`
  - `verified/topik_a/iq_stream_10M_complex64.npy` (complex64)
  - `verified/topik_a/dataset_manifest.json`

File data mentah tidak di-commit ke repositori GitHub.

## 3. Struktur Repositori
```text
src/common.py                   # Pengaturan bersama (thread, path data, galat)
src/cpu_kernels.py              # Kernel CPU sekuensial & paralel
tests/test_correctness.py       # Uji kebenaran (galat relatif < 1e-4)
bench/run_cpu.py                # Benchmark CPU (p = 1, 2, 4, 8)
bench/run_detect.py             # Uji deteksi
bench/run_gpu.ipynb             # Notebook benchmark GPU (Google Colab T4)
bench/plot.py                   # Pembuat ringkasan & grafik
results/cpu_runs.csv            # Log mentah benchmark CPU
results/gpu_raw.csv             # Log mentah benchmark GPU
results/ringkasan_cpu.csv       # Ringkasan speedup, efisiensi, dan Karp-Flatt
results/deteksi.csv             # Hasil uji deteksi
results/env_cpu.txt             # Lingkungan CPU
results/env_gpu.json            # Lingkungan GPU
results/*.png                   # Grafik
download_verified_datasets.py   # Pembangkit & verifikasi data
run_all.py                      # Menjalankan seluruh eksperimen CPU
update_plots.py                 # [isi fungsinya]
requirements.txt
```

## 4. Cara Reproduksi

### Setup & Data
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_verified_datasets.py freeze --topik A
```
Lewati `freeze` jika sudah memiliki folder `verified/` yang dibekukan.

### Seluruh Eksperimen CPU
```bash
python run_all.py
```
Perintah ini menjalankan verifikasi data, uji kebenaran, benchmark CPU, uji deteksi, dan pembuatan grafik.

Ambang batas galat relatif < 1e-4. Galat maksimum pada log: CPU 1,99e-07, GPU 2,95e-07.

### Benchmark GPU (Google Colab T4)
1. Buka `bench/run_gpu.ipynb` di Google Colab dengan runtime T4 GPU.
2. Sediakan data sesuai petunjuk di notebook, lalu jalankan semua sel.
3. Simpan `gpu_raw.csv` dan `env_gpu.json` ke `results/`.
4. Jalankan `python bench/plot.py`.

## 5. Metodologi Pengukuran
- Thread BLAS/OpenMP dikunci ke 1 untuk baseline sekuensial (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `threadpoolctl`). [cek di kode, hapus yang tidak dipakai]
- Run ke-0 dipisahkan sebagai warm-up / cold-start (kompilasi Numba JIT, inisialisasi CUDA dan plan cuFFT).
- Setiap skenario diulang 5 kali setelah warm-up dan dilaporkan mediannya; data mentah tersimpan di `results/*.csv`.
- Ukuran sinyal 10^4 sampai 10^7 sampel; CPU paralel diuji dengan p = 1, 2, 4, 8.
- Waktu GPU dipisah menjadi transfer H2D, kernel, dan transfer D2H.
- Perbandingan CPU (lokal) vs. GPU (Colab T4) dilakukan lintas mesin.

## 6. Pengungkapan Penggunaan AI
Penyusunan README dibantu oleh AI (Claude). Pengembangan kode dibantu oleh [isi nama AI dan bagian yang dibantu, atau hapus jika tidak ada]. Seluruh angka eksperimen berasal dari log eksekusi `results/cpu_runs.csv` dan `results/gpu_raw.csv`.
