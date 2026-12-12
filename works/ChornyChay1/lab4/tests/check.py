"""Check the submission with NumPy and Autograd on the CPU."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import autograd.numpy as anp
import numpy as np
from autograd import grad
from make_data import write_data


def run(binary, source, target, *args, expected=0):
    result = subprocess.run(
        [str(binary), "--input", str(source), "--output", str(target), *map(str, args)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, (result.args, result.stdout, result.stderr)
    return result.stdout


def predict(params, x):
    x = x / float(np.float32(np.pi))
    hidden = anp.tanh(x[:, None] * params[:16] + params[16:32])
    return anp.dot(hidden, params[32:48]) + params[48]


def check_step(binary, directory, count):
    # Targets deliberately differ from sin(x).
    rng = np.random.default_rng(80)
    x = rng.uniform(-3, 3, count).astype(np.float32)
    y = (np.cos(x) + 0.3 * x).astype(np.float32)
    source, target = directory / "probe.txt", directory / "trace.txt"
    np.savetxt(source, np.column_stack((x, y)), fmt="%.9g")
    run(binary, source, target, "--mode", "step", "--lr", "0.03")

    initial, result, loss, gradient, updated = [
        np.fromstring(line, sep=" ") for line in target.read_text().splitlines()
    ]

    def mse(params):
        return anp.mean((predict(params, x.astype(np.float64)) - y) ** 2)

    reference_grad = grad(mse)(initial)
    np.testing.assert_allclose(result, predict(initial, x), atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(loss, [mse(initial)], atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(gradient, reference_grad, atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(updated, initial - 0.03 * reference_grad, atol=3e-6, rtol=3e-6)
    hidden_index = int(np.argmax(abs(reference_grad[:16])))
    assert abs(reference_grad[hidden_index]) > 1e-3
    for index in (hidden_index, 21, 40, 48):
        delta = np.zeros_like(initial)
        delta[index] = 1e-3
        numerical = (mse(initial + delta) - mse(initial - delta)) / 2e-3
        np.testing.assert_allclose(gradient[index], numerical, atol=2e-4, rtol=2e-4)
    print(
        f"one step (n={count}) + finite differences: OK; max gradient error =",
        max(abs(gradient - reference_grad)),
    )
    return initial


def check_reduce(binary, directory):
    rng = np.random.default_rng(42)
    source, target = directory / "reduce.txt", directory / "sum.txt"
    for count in (1, 7, 251, 256, 257, 1099, 65539):
        values = rng.normal(size=count).astype(np.float32)
        np.savetxt(source, values, fmt="%.9g")
        run(binary, source, target, "--mode", "reduce")
        expected = np.sum(values, dtype=np.float64)
        np.testing.assert_allclose(np.loadtxt(target), expected, atol=2e-4, rtol=2e-6)
    print("GPU Reduce vs NumPy: 7 sizes OK")


def check_training(binary, directory, initial):
    data = directory / "sin"
    write_data(data)
    checkpoint = data / "model.ckpt"
    run(binary, data / "train.txt", checkpoint, "--mode", "train", "--val", data / "val.txt")
    assert checkpoint.stat().st_size <= 1024**2
    prediction_file = data / "pred.txt"
    eval_input = data / "test-input.txt"
    first = run(binary, eval_input, prediction_file)
    assert first == ""
    predictions = np.loadtxt(prediction_file)
    run(binary, eval_input, prediction_file, "--mode", "eval")
    np.testing.assert_array_equal(predictions, np.loadtxt(prediction_file))
    x, y = np.loadtxt(data / "test.txt").T
    constant = np.mean(np.loadtxt(data / "train.txt")[:, 1])
    mse = np.mean((predictions - y) ** 2)
    baseline = np.mean((constant - y) ** 2)
    untrained = np.mean((predict(initial, x) - y) ** 2)
    assert predictions.shape == y.shape and np.isfinite(predictions).all()
    assert mse < min(0.20 * baseline, untrained)
    print(f"test MSE={mse:.8g}, constant MSE={baseline:.8g}, untrained MSE={untrained:.8g}")
    for i in (0, len(x) // 4, len(x) // 2, 3 * len(x) // 4, len(x) - 1):
        print(f"x={x[i]:+.5f} target={y[i]:+.5f} prediction={predictions[i]:+.5f}")


def check_tiny(binary, directory):
    x = np.array([-3, -1.4, 0.1, 1.5, 2.8])
    y = 0.35 * np.sin(2 * x) + 0.1 * x
    path = directory / "tiny.txt"
    np.savetxt(path, np.column_stack((x, y)), fmt="%.9g")
    weights = directory / "model.ckpt"
    run(binary, path, weights, "--mode", "train", "--epochs", 4000, "--batch", 5)
    mse = np.mean((predict(np.loadtxt(weights), x) - y) ** 2)
    assert mse < 0.002, mse
    print(f"tiny set with non-sine labels: train MSE={mse:.8g}")


def check_tail_and_optimization(binary, directory):
    source = directory / "tail.txt"
    x = np.linspace(-3, 3, 37)
    np.savetxt(source, np.column_stack((x, np.cos(x))), fmt="%.9g")
    batch_copy, epoch_copy = directory / "batch.ckpt", directory / "epoch.ckpt"
    flags = ("--mode", "train", "--batch", 32, "--epochs", 7)
    for target, mode in ((batch_copy, "batch"), (epoch_copy, "epoch")):
        log = run(binary, source, target, *flags, "--loss-copy", mode)
        assert "updates=14 " in log
    np.testing.assert_array_equal(np.loadtxt(batch_copy), np.loadtxt(epoch_copy))
    print("tail batch and copy optimization: same weights")


def check_cli(binary, directory):
    subprocess.run([str(binary), "--help"], check=True, stdout=subprocess.DEVNULL)
    missing = directory / "absent.txt"
    output = directory / "output.txt"
    x = directory / "x.txt"
    x.write_text("0\n")
    run(binary, missing, output, expected=2)
    run(binary, x, output, expected=2)
    checkpoint = directory / "model.ckpt"
    checkpoint.touch()
    run(binary, x, output, "--mode", "eval", expected=2)
    bad = directory / "bad.txt"
    for content in ("", "nan\n", "0 0 extra\n"):
        bad.write_text(content)
        run(binary, bad, output, "--mode", "train", expected=2)
    run(binary, x, output, "--mode", "wrong", expected=2)
    run(binary, x, output, "--batch", 0, expected=2)
    print("CLI and invalid inputs: OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cli-only", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        check_cli(binary, directory)
        if not args.cli_only:
            check_step(binary, directory, 32)
            initial = check_step(binary, directory, 513)
            check_reduce(binary, directory)
            check_training(binary, directory, initial)
            check_tiny(binary, directory)
            check_tail_and_optimization(binary, directory)


if __name__ == "__main__":
    main()
