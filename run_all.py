"""Satu perintah untuk seluruh eksperimen CPU: python run_all.py"""
import subprocess
import sys

for cmd in (["download_verified_datasets.py", "verify", "--topik", "A"],
            ["-m", "pytest", "-q", "tests"],
            ["bench/run_cpu.py"],
            ["bench/run_detect.py"],
            ["bench/plot.py"]):
    print("\n>>>", " ".join(cmd))
    subprocess.run([sys.executable, *cmd], check=True)
