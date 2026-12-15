"""Split only the training records. Keep test order and labels intact."""

import argparse
from pathlib import Path

import numpy as np
from reference import read


def prepare(source, target):
    target.mkdir(exist_ok=True, parents=True)
    data = read(source / "train.bin")
    test = read(source / "test.bin")
    if len(data) != 50000 or len(test) != 10000:
        raise ValueError("Expected the official binary CIFAR-100 split")
    rng = np.random.default_rng(42)
    train = []
    val = []
    for label in range(100):
        indices = np.flatnonzero(data[:, 1] == label)
        assert len(indices) == 500
        rng.shuffle(indices)
        train.extend(indices[50:])
        val.extend(indices[:50])
    rng.shuffle(train)
    data[train].tofile(target / "train.bin")
    data[val].tofile(target / "val.bin")
    test.tofile(target / "test.bin")
    (target / "tiny").mkdir(exist_ok=True)
    data[train[:32]].tofile(target / "tiny" / "train.bin")
    data[train[:2048]].tofile(target / "profile.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
