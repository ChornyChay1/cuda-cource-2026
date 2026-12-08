import argparse
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def measure(executable, input_path, checkpoint, epochs, batch_size):
    command = [
        str(executable),
        "--mode",
        "train",
        "--input",
        str(input_path),
        "--output",
        str(checkpoint),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--timing",
    ]
    start = time.perf_counter()
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    full_ms = (time.perf_counter() - start) * 1000
    result.check_returncode()

    for line in result.stdout.splitlines():
        if line.startswith("training_ms="):
            timing = dict(field.split("=", 1) for field in line.split())
            steps = int(timing["timed_epochs"]) * int(timing["batches_per_epoch"])
            return full_ms, float(timing["training_ms"]), steps
    raise SystemExit("Training time is missing. Rebuild submission with --timing support.")


def main():
    parser = argparse.ArgumentParser(description="Measure repeated training runs.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("--input", type=Path, default=Path("data/train.txt"))
    parser.add_argument("--epochs", type=positive_int, default=300)
    parser.add_argument("--batches", nargs="+", type=positive_int, default=[16, 32])
    parser.add_argument("--repeats", type=positive_int, default=5)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("--epochs must be at least 2 for a run with warmup")
    if len(set(args.batches)) != len(args.batches):
        parser.error("--batches must contain distinct sizes")

    executable = args.executable.resolve()
    if not executable.is_file():
        parser.error(f"executable not found: {executable}")
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    samples = {batch: [] for batch in args.batches}
    print(f"input={args.input} epochs={args.epochs} warmup_epochs=1", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.ckpt"
        for repeat in range(1, args.repeats + 1):
            for batch in args.batches:
                try:
                    full_ms, training_ms, steps = measure(
                        executable, args.input, checkpoint, args.epochs, batch
                    )
                except subprocess.CalledProcessError as error:
                    raise SystemExit(
                        f"Run {repeat}, batch {batch}: exit code {error.returncode}"
                    ) from None
                samples[batch].append((full_ms, training_ms, training_ms * 1000 / steps))
                print(
                    f"run={repeat} batch={batch} timed_steps={steps} "
                    f"full_ms={full_ms:.3f} training_ms={training_ms:.3f}",
                    flush=True,
                )

    print("\n batch   median full (ms)   median training (ms)   median step (us)")
    for batch, runs in samples.items():
        full_ms, training_ms, step_us = map(statistics.median, zip(*runs))
        print(f"{batch:6d} {full_ms:18.3f} {training_ms:22.3f} {step_us:18.3f}")


if __name__ == "__main__":
    main()
