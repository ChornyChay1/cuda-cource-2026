import json
import math
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn.functional import mse_loss


def run(executable, *args):
    result = subprocess.run([executable, *args], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{executable.name} exited with {result.returncode}\n{result.stderr}")
    return result.stdout


def train(executable, directory, points, epochs, batch_size=32):
    directory.mkdir(exist_ok=True)
    dataset = directory / "train.txt"
    checkpoint = directory / "model.ckpt"
    dataset.write_text("".join(f"{x:.12g} {math.sin(x):.12g}\n" for x in points))
    run(
        executable,
        "--mode",
        "train",
        "--input",
        dataset,
        "--output",
        checkpoint,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
    )
    return checkpoint


def predict(executable, checkpoint, inputs, split):
    samples = checkpoint.with_name(f"{split}_inputs.txt")
    predictions = checkpoint.with_name(f"{split}_predictions.txt")
    samples.write_text("".join(f"{x:.12g}\n" for x in inputs))
    run(executable, "--mode", "eval", "--input", samples, "--output", predictions)
    values = [float(value) for value in predictions.read_text().splitlines()]
    assert len(values) == len(inputs) and all(map(math.isfinite, values))
    return values


def mse(predictions, targets):
    assert len(predictions) == len(targets)
    return mse_loss(
        torch.tensor(predictions, dtype=torch.float64),
        torch.tensor(targets, dtype=torch.float64),
    ).item()


def grid(count, offset):
    return [-math.pi + 2.0 * math.pi * (i + offset) / count for i in range(count)]


def check_overfit(executable, directory, initial_checkpoint):
    points = [-2.4, -1.1, 0.0, 0.8, 2.2]
    labels = [math.sin(x) for x in points]
    initial_mse = mse(predict(executable, initial_checkpoint, points, "tiny"), labels)
    trained = train(executable, directory, points, epochs=1500, batch_size=5)
    trained_mse = mse(predict(executable, trained, points, "train"), labels)
    assert trained_mse <= 1e-3 and trained_mse < initial_mse
    return {
        "points": len(points),
        "epochs": 1500,
        "initial_mse": initial_mse,
        "train_mse": trained_mse,
    }


def check_generalization(executable, directory, initial_checkpoint):
    train_x = grid(257, 0.0)
    validation_x = grid(79, 0.25)
    test_x = grid(101, 0.6)
    train_y, validation_y, test_y = (
        [math.sin(x) for x in split] for split in (train_x, validation_x, test_x)
    )
    sample_keys = {f"{x:.12g}" for x in train_x + validation_x + test_x}
    assert len(sample_keys) == len(train_x) + len(validation_x) + len(test_x)
    for split, points, labels in (
        ("validation", validation_x, validation_y),
        ("test", test_x, test_y),
    ):
        (directory / f"{split}_labels.txt").write_text(
            "".join(f"{x:.12g} {y:.12g}\n" for x, y in zip(points, labels))
        )

    scores = {}
    for epochs in (100, 300):
        checkpoint = train(executable, directory / f"epochs-{epochs}", train_x, epochs)
        scores[epochs] = mse(
            predict(executable, checkpoint, validation_x, "validation"), validation_y
        )
    selected = min(scores, key=scores.get)
    checkpoint = directory / f"epochs-{selected}" / "model.ckpt"
    test_predictions = predict(executable, checkpoint, test_x, "test")
    test_mse = mse(test_predictions, test_y)
    constant = sum(train_y) / len(train_y)
    baseline = mse([constant] * len(test_y), test_y)
    assert test_mse <= 0.2 * baseline, (test_mse, baseline)

    return {
        "samples": {"train": len(train_x), "validation": len(validation_x), "test": len(test_x)},
        "validation_mse_by_epochs": scores,
        "selected_epochs": selected,
        "updates": selected * math.ceil(len(train_x) / 32),
        "train_mse": mse(predict(executable, checkpoint, train_x, "train"), train_y),
        "validation_mse": scores[selected],
        "test_mse": test_mse,
        "untrained_test_mse": mse(predict(executable, initial_checkpoint, test_x, "test"), test_y),
        "constant_test_mse": baseline,
        "constant_value": constant,
        "predictions": [
            {"x": test_x[i], "target": test_y[i], "prediction": test_predictions[i]}
            for i in range(0, len(test_x), 25)
        ],
    }


def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: check_learning.py SUBMISSION GRADCHECK RESULTS_DIR")
    submission, gradcheck, directory = (Path(arg).resolve() for arg in sys.argv[1:])
    directory.mkdir(parents=True, exist_ok=True)
    initial_dir = directory / "initial"
    initial_dir.mkdir(exist_ok=True)
    initial = initial_dir / "model.ckpt"
    run(gradcheck, "--init", initial)
    report = {
        "overfit": check_overfit(submission, directory / "tiny", initial),
        "generalization": check_generalization(submission, directory, initial),
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (directory / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
