# Topik A: Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

## 1. Spesifikasi Hardware

### CPU
| Bagian | CPU (Lokal) |
| :--- | :--- |
| **Perangkat** | AMD Ryzen 5 7535HS with Radeon Graphics (3.30 GHz) |
| **Arsitektur / OS** | 64-bit operating system, x64-based processor (Windows) |
| **Memori** | 16.0 GB RAM (15.3 GB usable) |
| **Penyimpanan** | 391 GB of 477 GB used |
| **Python** | Anaconda Python (sesuai output `python --version`) |
| **Pustaka** | NumPy, SciPy, Matplotlib, pytest |
| **Daya** | [Dalam Kondisi Plugged in] |

### GPU
| Bagian | GPU (Colab & Lokal) |
| :--- | :--- |
| **Perangkat** | NVIDIA Tesla T4 (Colab) / NVIDIA GeForce RTX 2050 (4 GB) & AMD Radeon(TM) Graphics (483 MB) (Lokal) |
| **Sistem** | Google Colab CUDA / Windows (64-bit, x64) |
| **Pustaka** | CuPy, NumPy |

## 2. Dataset & Verifikasi
Cakupan pengujian mencakup ukuran sinyal hingga $N = 10^7$ dengan ambang galat relatif `< 1e-4` (`2 passed` pada `pytest`).
Berkas hasil yang tersimpan pada folder `results/`:
* `results/cpu_raw.csv` — log mentah benchmark CPU
* `results/gpu_raw.csv` — log mentah benchmark GPU
* `results/summary_metrics.csv` — ringkasan metrik & scaling
* `results/gpu_comparison.csv` — perbandingan performa CPU vs. GPU

**Note: File data mentah berukuran besar (seperti `.npy`/`.npz`) tidak dipublikasikan langsung di repositori ini.**

## 3. Struktur Repositori
```text
src/rf_ops.py                  # Implementasi operasi RF/sinyal (FFT & korelasi silang)
bench/worker_cpu.py            # Worker benchmark CPU per subproses
tests/test_correctness.py      # Uji kebenaran (galat relatif ternormalisasi < 1e-4)
results/cpu_raw.csv            # Log mentah benchmark CPU
results/gpu_raw.csv            # Log mentah benchmark GPU
results/summary_metrics.csv    # Ringkasan metrik benchmark & scaling
results/gpu_comparison.csv     # Perbandingan performa CPU vs. GPU
results/plot_loglog_fft.png    # Grafik waktu (log-log) FFT
results/plot_loglog_corr.png   # Grafik waktu (log-log) korelasi silang
README.md                      # Dokumentasi repositori
.gitignore                     # Aturan pengabaian cache & artefak lokal
```

## 4. Cara Menjalankan

### Setup & Data (Windows PowerShell + Anaconda)
```powershell
cd C:\Users\ASUS\uaspempar-topik-a
$env:PYTHONPATH = "."
```

### Verifikasi Datasheet dan Uji Kebenaran
```powershell
C:\Users\ASUS\anaconda3\python.exe -m pytest -v tests/test_correctness.py
```

### Uji Kebenaran & Benchmark CPU
Dalam kondisi lingkungan Python aktif (Anaconda):
```powershell
C:\Users\ASUS\anaconda3\python.exe bench\worker_cpu.py
```
Perintah ini menjalankan pengujian kebenaran dan benchmark CPU ($p = 1, 2, 4, 8$; *warm-up* + pengulangan) untuk menghasilkan metrik dan grafik di folder `results/`. Seluruh pengujian lolos dengan ambang batas galat relatif $< 10^{-4}$.

### Benchmark GPU (Google Colab T4)
1. Buka Google Colab.
2. Ubah *runtime type* ke **T4 GPU**.
3. Upload skrip benchmark GPU dan berkas dataset/stream yang diperlukan ke panel file Colab.
4. Jalankan sel benchmark GPU (misalnya `!python bench/run_gpu.py`).
5. Download hasil CSV dan pindahkan ke folder `results/`.

## 5. Pengungkapan Penggunaan AI
**Pengembangan kode, pengujian, dan dokumentasi pada folder (`src/`, `tests/`, `bench/`, `results/`, dan `README.md`) dibantu menggunakan AI (Claude dan Gemini). Seluruh hasil seperti angka metrik, berkas CSV, dan grafik dijalankan serta diverifikasi secara langsung di PowerShell/Colab tanpa manipulasi data terkait hasilnya.**