"""Generate disjoint subsets of one grid for sin(x)."""

import argparse
from pathlib import Path

import numpy as np


def write_data(directory, train_count=257):
    directory.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-np.pi, np.pi, 3 * train_count, dtype=np.float32)
    for offset, name in enumerate(("train", "val", "test")):
        values = x[offset::3]
        np.savetxt(directory / f"{name}.txt", np.column_stack((values, np.sin(values))), fmt="%.9g")
    np.savetxt(directory / "test-input.txt", x[2::3], fmt="%.9g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train-count", type=int, default=257)
    args = parser.parse_args()
    write_data(args.directory, args.train_count)
