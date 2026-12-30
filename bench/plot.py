"""Buat tabel ringkasan dan grafik dari CSV mentah: python bench/plot.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = common.RESULTS
cpu = pd.read_csv(R / "cpu_runs.csv").query("phase == 'run'")
s = (cpu.groupby(["kernel", "impl", "N", "p"]).time_s
     .agg(["median", "mean", "std"]).reset_index())


def t(kernel, impl, N, p):
    q = s[(s.kernel == kernel) & (s.impl == impl) & (s.N == N) & (s.p == p)]
    return q["median"].iloc[0]


rows = []
for r in s[s.impl == "par"].itertuples():
    abs_s = t(r.kernel, "seq", r.N, 1) / r.median
    rel_s = t(r.kernel, "par", r.N, 1) / r.median
    kf = (1 / rel_s - 1 / r.p) / (1 - 1 / r.p) if r.p > 1 else float("nan")
    rows.append(dict(kernel=r.kernel, N=r.N, p=r.p, median_s=r.median, mean_s=r.mean,
                     std_s=r.std, S_abs=abs_s, E_abs=abs_s / r.p, S_rel=rel_s,
                     E_rel=rel_s / r.p, karp_flatt=kf))
tab = pd.DataFrame(rows)
# Prediksi Amdahl: fraksi serial diambil dari Karp-Flatt pada p=2
f2 = tab[tab.p == 2].set_index(["kernel", "N"]).karp_flatt.to_dict()
tab["S_amdahl"] = [1 / (f2[(r.kernel, r.N)] + (1 - f2[(r.kernel, r.N)]) / r.p)
                   if (r.kernel, r.N) in f2 else float("nan") for r in tab.itertuples()]
tab.to_csv(R / "ringkasan_cpu.csv", index=False)

gpu = None
if (R / "gpu_runs.csv").is_file():
    gpu = pd.read_csv(R / "gpu_runs.csv").query("phase == 'run'").copy()
    gpu["total"] = gpu.h2d_s + gpu.kernel_s + gpu.d2h_s
    gsum = gpu.groupby(["kernel", "N"])[["h2d_s", "kernel_s", "d2h_s", "total", "plan_s"]].median()
    gsum.to_csv(R / "ringkasan_gpu.csv")

for kernel in s.kernel.unique():
    plt.figure(figsize=(6, 4))
    seq = s[(s.kernel == kernel) & (s.impl == "seq")]
    par = s[(s.kernel == kernel) & (s.impl == "par")]
    best = par.groupby("N")["median"].min()
    plt.loglog(seq.N, seq["median"], "o-", label="Sekuensial")
    plt.loglog(best.index, best, "s-", label="CPU paralel (p terbaik)")
    if gpu is not None:
        g = gsum.loc[kernel]
        plt.loglog(g.index, g.total, "^-", label="GPU + transfer")
        plt.loglog(g.index, g.kernel_s, "v--", label="GPU tanpa transfer")
        for label, col in (("dengan transfer", "total"), ("tanpa transfer", "kernel_s")):
            faster = [n for n in g.index if g.loc[n, col] < best[n]]
            if faster:
                n = faster[0]
                plt.plot(n, g.loc[n, col], "ko", ms=12, mfc="none")
                plt.annotate(f"break-even {label}: {n:.0e}", (n, g.loc[n, col]), fontsize=7)
            print(f"{kernel}: GPU {label} pertama kali lebih cepat pada N = "
                  f"{faster[0] if faster else 'tidak terjadi'}")
    plt.xlabel("Jumlah sampel N")
    plt.ylabel("Waktu median (s)")
    plt.title(kernel)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(R / f"waktu_{kernel}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    for N, g in tab[tab.kernel == kernel].groupby("N"):
        plt.plot(g.p, g.S_abs, "o-", label=f"N={N:.0e}")
    ps = sorted(tab.p.unique())
    plt.plot(ps, ps, "k--", label="ideal")
    plt.xlabel("Jumlah thread p")
    plt.ylabel("Speedup absolut S(p)")
    plt.title(kernel)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(R / f"speedup_{kernel}.png", dpi=200)
    plt.close()

print(tab.round(3).to_string(index=False))
