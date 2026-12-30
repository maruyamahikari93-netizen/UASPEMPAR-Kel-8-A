from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
cpu = pd.read_csv(RESULTS_DIR / "cpu_runs.csv")
gpu = pd.read_csv(RESULTS_DIR / "gpu_raw.csv")

cpu_core = cpu[cpu["phase"] == "run"].copy()
cpu_core["time_ms"] = cpu_core["time_s"] * 1000.0
gpu_core = gpu[gpu["phase"] == "core"].copy()

def find_breakeven(xs, y_cpu, y_gpu):
    for i in range(len(xs) - 1):
        d0 = np.log10(y_gpu[i]) - np.log10(y_cpu[i])
        d1 = np.log10(y_gpu[i + 1]) - np.log10(y_cpu[i + 1])
        if d0 > 0 and d1 <= 0:
            t = d0 / (d0 - d1)
            lx = np.log10(xs[i]) + t * (np.log10(xs[i + 1]) - np.log10(xs[i]))
            ly = np.log10(y_cpu[i]) + t * (np.log10(y_cpu[i + 1]) - np.log10(y_cpu[i]))
            return 10**lx, 10**ly
    return None

def plot_waktu(op, title, filename):
    c_seq = cpu_core[(cpu_core["kernel"] == op) & (cpu_core["impl"] == "seq")].groupby("N")["time_ms"].median().sort_index()
    c_par = cpu_core[(cpu_core["kernel"] == op) & (cpu_core["impl"] == "par")].groupby(["N", "p"])["time_ms"].median().groupby("N").min().sort_index()
    g_med = gpu_core[gpu_core["op"] == op].groupby("n_samples")[["total_ms", "kernel_ms"]].median().sort_index()

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
    ax.loglog(c_seq.index, c_seq.values, "o-", lw=2, label="CPU Sekuensial (1 thread)")
    ax.loglog(c_par.index, c_par.values, "s-", lw=2, label="CPU Paralel (p terbaik)")
    ax.loglog(g_med.index, g_med["total_ms"], "^-", lw=2, label="GPU CuPy (total + H2D/D2H)")
    ax.loglog(g_med.index, g_med["kernel_ms"], "v--", lw=1.8, label="GPU CuPy (kernel-only)")

    be = find_breakeven(
        c_par.index.to_numpy(dtype=float),
        c_par.to_numpy(dtype=float),
        g_med["total_ms"].to_numpy(dtype=float),
    )
    if be:
        bx, by = be
        ax.scatter([bx], [by], s=95, zorder=6, color="#d62728", edgecolor="white", linewidth=1.2)
        ax.annotate(
            f"Break-even\nN ≈ {bx:,.0f}".replace(",", "."),
            xy=(bx, by),
            xytext=(bx * 0.45, by * 3.0),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
            fontsize=8.8, color="#d62728", fontweight="bold",
        )
        print(f"[{op.upper()}] Break-even: N ≈ {bx:,.0f} sampel ({by:.3f} ms)")
    else:
        print(f"[{op.upper()}] GPU total sudah lebih cepat di seluruh rentang N yang diuji.")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Jumlah Sampel Sinyal I/Q (N)", fontsize=10.5)
    ax.set_ylabel("Waktu Eksekusi Median (ms)", fontsize=10.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename)
    plt.close(fig)

plot_waktu("fft", "FFT Complex64: Waktu vs. Ukuran Sinyal (Log-Log)", "waktu_fft.png")
plot_waktu("corr", "Korelasi / Matched Filter: Waktu vs. Ukuran Sinyal (Log-Log)", "waktu_corr.png")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=160)
for ax, op, judul in zip(axes, ("fft", "corr"), ("GPU Breakdown: FFT", "GPU Breakdown: Korelasi")):
    sub = gpu_core[gpu_core["op"] == op].groupby("n_samples")[["h2d_ms", "kernel_ms", "d2h_ms"]].median().sort_index()
    labels = [f"{int(n):.0e}".replace("+0", "") for n in sub.index]
    h2d, kern, d2h = sub["h2d_ms"].to_numpy(), sub["kernel_ms"].to_numpy(), sub["d2h_ms"].to_numpy()
    tot = np.maximum(h2d + kern + d2h, 1e-12)
    x = np.arange(len(labels))
    ax.bar(x, 100 * h2d / tot, label="H2D Transfer", color="#1f77b4")
    ax.bar(x, 100 * kern / tot, bottom=100 * h2d / tot, label="Kernel Execution", color="#2ca02c")
    ax.bar(x, 100 * d2h / tot, bottom=100 * (h2d + kern) / tot, label="D2H Transfer", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Ukuran Sinyal (N)")
    ax.set_ylabel("Proporsi Waktu Total GPU (%)" if op == "fft" else "")
    ax.set_title(judul, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    if op == "corr":
        ax.legend(fontsize=8.5, loc="upper right")

fig.tight_layout()
fig.savefig(RESULTS_DIR / "gpu_breakdown.png")
plt.close(fig)
print("[OK] Selesai: results/waktu_fft.png, results/waktu_corr.png, results/gpu_breakdown.png")
