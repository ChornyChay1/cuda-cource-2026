"""Compare the two optimizations on identical batches, rotating the run order."""

import argparse
import re
import statistics
import subprocess
import time
from pathlib import Path


def measure(directory, results_dir, batch, opt, repeat, precision):
    log = results_dir / f"b{batch}-opt{opt}-{precision}-{repeat}.txt"
    command = [
        "build/submission",
        "--mode",
        "train",
        "--input",
        str(directory / "profile.bin"),
        "--output",
        str(directory / "profile.ckpt"),
        "--batch",
        str(batch),
        "--opt",
        str(opt),
        "--precision",
        precision,
        "--lr",
        "0.002",
        "--epochs",
        "5",
        "--profile",
        "1",
    ]
    peak = 0
    with log.open("w") as file:
        with subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                rows = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
                for line in rows.stdout.splitlines():
                    pid, _, used = line.partition(",")
                    if pid.strip() == str(process.pid) and used.strip().isdigit():
                        peak = max(peak, int(used))
                time.sleep(0.1)
            if process.returncode:
                raise RuntimeError(f"Training failed, see {log}")
    results = dict(re.findall(r"(\w+)=([0-9.e+-]+)", log.read_text()))
    results["peak_mib"] = peak
    with log.open("a") as file:
        print(f"peak_mib={peak or 'unknown'}", file=file)
    return {name: float(value) for name, value in results.items()}


def benchmark(directory, results_dir):
    keys = [
        "prepare_ms",
        "h2d_ms",
        "forward_ms",
        "loss_ms",
        "backward_ms",
        "update_ms",
        "metrics_ms",
        "ce_us",
        "norm_grad_us",
        "step_ms",
        "peak_mib",
    ]
    print("B opt", *keys)
    for batch in (32, 64):
        results = [[], [], [], []]
        for repeat in range(3):
            for i in range(4):
                variant = (i + repeat) % 4
                precision = "fp16" if variant == 3 else "fp32"
                results[variant].append(
                    measure(directory, results_dir, batch, min(variant, 2), repeat, precision)
                )
        medians = []
        for opt, runs in enumerate(results[:3]):
            row = {key: statistics.median(run[key] for run in runs) for key in keys}
            row["peak_mib"] = max(run["peak_mib"] for run in runs) or "unknown"
            medians.append(row)
            print(batch, opt, *row.values(), flush=True)
        for before, after, key in [(0, 1, "ce_us"), (1, 2, "norm_grad_us"), (0, 2, "step_ms")]:
            speed = medians[before][key] / medians[after][key]
            step = medians[before]["step_ms"] / medians[after]["step_ms"]
            print(f"B={batch} {before}->{after} {key} speedup={speed:.4f} step_speedup={step:.4f}")
        stages = [
            "prepare_ms",
            "h2d_ms",
            "forward_ms",
            "loss_ms",
            "backward_ms",
            "update_ms",
            "metrics_ms",
        ]
        print("Largest baseline stage:", max(stages, key=medians[0].get))

        half = results[3]
        row = {key: statistics.median(run[key] for run in half) for key in keys}
        row["peak_mib"] = max(run["peak_mib"] for run in half) or "unknown"
        print(batch, "2-fp16", *row.values(), flush=True)
        for key in ("forward_ms", "backward_ms", "step_ms"):
            print(f"B={batch} FP32/FP16 {key} speedup={medians[2][key] / row[key]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("build/data/results"))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    benchmark(Path("build/data"), args.results)
