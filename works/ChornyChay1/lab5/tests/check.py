import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from reference import batch, load_initial, network, read, run_epoch
from torch.nn import functional as F


def call(*args, expected=0):
    result = subprocess.run([binary, *map(str, args)], capture_output=True, text=True, timeout=60)
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    return result.stdout


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 64, (n, 3074), dtype=np.uint8)
    data[:, 0] = 0
    data[:, 1] = np.arange(n) % 10
    for row in data:
        label = int(row[1])
        x = 2 + 6 * (label % 5)
        y = 4 + 16 * (label // 5)
        row[2:].reshape(3, 32, 32)[:, y : y + 8, x : x + 5] += 190
    return data


def cli(root):
    assert "train" in call("--help")
    call(expected=2)
    src, dst = root / "input", root / "output"
    ckpt = root / "model.ckpt"
    args = ["--input", src, "--output", dst]
    valid = synthetic(1, 0).tobytes()
    for mode in ["train", "eval"]:
        src.unlink(missing_ok=True)
        call(*args, "--mode", mode, expected=2)
        for data in [
            b"",
            valid[:-1],
            valid + b"!",
            bytes([20, 0]) + valid[2:],
            bytes([0, 100]) + valid[2:],
        ]:
            src.write_bytes(data)
            call(*args, "--mode", mode, expected=2)
        src.write_bytes(valid)
        call("--input", src, "--output", src, "--mode", mode, expected=1)
        for link in (os.link, os.symlink):
            link(src, dst)
            call(*args, "--mode", mode, expected=1)
            dst.unlink()
        assert src.read_bytes() == valid
    call(*args, expected=2)
    for data in (b"", b"invalid", bytes(6382232)):
        ckpt.write_bytes(data)
        call(*args, expected=2)
    # On Linux a backslash is a valid filename character.
    unusual = root / "test\\data.bin"
    unusual.write_bytes(valid)
    call("--input", unusual, "--output", ckpt, expected=1)
    os.link(ckpt, dst)
    call(*args, expected=1)
    call(*args, "--mode", "train", expected=1)
    dst.unlink()
    for key, value in [("--batch", 0), ("--lr", "nan"), ("--opt", 3), ("--mode", "bad")]:
        call(*args, key, value, expected=2)
    src.write_bytes(b"")
    call(*args, "--mode", "scan")
    assert dst.read_bytes() == b""
    print("CLI, invalid CIFAR, checkpoints, aliases and empty scan passed")


def scan(root):
    rng = np.random.default_rng(42)
    src, dst = root / "mask", root / "indices"
    masks = [
        np.zeros(513),
        np.ones(512),
        *[rng.integers(2, size=n) for n in (1, 255, 256, 257, 10003, 65539)],
    ]
    for mask in masks:
        np.savetxt(src, mask, fmt="%d")
        call("--input", src, "--output", dst, "--mode", "scan")
        actual = np.array([int(i) for i in dst.read_text().split()])
        np.testing.assert_array_equal(actual, np.flatnonzero(mask))
    print("Scan passed, including three levels")


def compare(actual, expected, tolerance=0.0001):
    expected = expected.detach().numpy().ravel()
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def finite_difference(function, variable, index, grad, h=1e-5):
    with torch.no_grad():
        old = variable[index].item()
        variable[index] = old + h
        plus = function().item()
        variable[index] = old - h
        minus = function().item()
        variable[index] = old
    numerical = (plus - minus) / (2 * h)
    np.testing.assert_allclose(numerical, grad[index].item(), atol=2e-6, rtol=2e-5)


def operations(root, gpu, count):
    x = torch.randn(count, 512, dtype=torch.double, requires_grad=True)
    gamma = torch.randn(512, dtype=torch.double, requires_grad=True)
    beta = torch.randn(512, dtype=torch.double, requires_grad=True)
    grad = torch.randn_like(x)
    logits = torch.randn(count, 100, dtype=torch.double, requires_grad=True)
    y = torch.arange(count) % 100
    with torch.no_grad():
        logits[0, :2] = torch.tensor([-10000, 10000])
        x[0].zero_()

    def norm_loss():
        return (F.layer_norm(x, (512,), gamma, beta) * grad).sum()

    output = F.layer_norm(x, (512,), gamma, beta)
    output.backward(grad)
    losses = F.cross_entropy(logits, y, reduction="none")
    losses.mean().backward()
    for variable, index in [(x, (-1, 6)), (gamma, 5), (beta, 9)]:
        finite_difference(norm_loss, variable, index, variable.grad, 1e-6)
    finite_difference(lambda: F.cross_entropy(logits, y), logits, (-1, 2), logits.grad, 1e-4)

    # Independently check the expressions used by the CUDA kernels.
    centered = x - x.mean(1, keepdim=True)
    scale = torch.rsqrt(centered.square().mean(1, keepdim=True) + 1e-5)
    z = centered * scale
    g = grad * gamma
    dx = scale * (g - g.mean(1, keepdim=True) - z * (z * g).mean(1, keepdim=True))
    shifted = logits - logits.max(1, keepdim=True).values
    denominator = shifted.exp().sum(1, keepdim=True)
    ce = denominator.log().flatten() - shifted[torch.arange(count), y]
    dl = (shifted.exp() / denominator - F.one_hot(y, 100)) / count
    expected = [output, x.grad, gamma.grad, beta.grad, losses, logits.grad]
    for actual, ref in zip(
        [z * gamma + beta, dx, (grad * z).sum(0), grad.sum(0), ce, dl], expected
    ):
        torch.testing.assert_close(actual, ref)
    if gpu:
        src, dst = root / "ops", root / "values"
        with src.open("wb") as file:
            for t in (x, gamma, beta, grad, logits, y):
                t.detach().float().numpy().tofile(file)
        for opt in range(3):
            call("--mode", "ops", "--batch", count, "--input", src, "--output", dst, "--opt", opt)
            with dst.open("rb") as file:
                for t in expected:
                    compare(np.fromfile(file, np.float32, t.numel()), t, 3e-4)
                assert not file.read()
    print(f"LayerNorm, CE and finite differences passed B={count}, CUDA={gpu}")


def check_initial_weights(model):
    for layer in model:
        if isinstance(layer, torch.nn.LayerNorm):
            assert torch.all(layer.weight == 1) and torch.all(layer.bias == 0)
        if not isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            continue
        fan_in = layer.weight[0].numel()
        expected_std = (2 / fan_in) ** 0.5
        weights = layer.weight.detach() / expected_std
        assert torch.all(layer.bias == 0)
        assert abs(weights.mean().item()) < 0.15, layer
        assert abs(weights.std().item() - 1) < 0.1, layer
        # A uniform distribution with the same variance ends at sqrt(3) sigma.
        assert (weights.abs() > 2).any(), layer
    print("He normal and initial biases passed")


def full_step(root, gpu):
    data = synthetic(5, 42)
    src, dst = root / "batch.bin", root / "step"
    data.tofile(src)
    x, y = batch(read(src))
    model = network()
    if gpu:
        call("--mode", "step", "--input", src, "--output", dst, "--opt", 0)
        load_initial(model, dst)
    check_initial_weights(model)
    pooled = model[:13](x)
    hidden = model[13:17](pooled)
    logits = model[17:](hidden)
    losses = F.cross_entropy(logits, y, reduction="none")
    losses.mean().backward()
    params = torch.nn.utils.parameters_to_vector(model.parameters())
    grads = torch.cat([p.grad.flatten() for p in model.parameters()])
    if gpu:
        for opt in range(3):
            if opt:
                call("--mode", "step", "--input", src, "--output", dst, "--opt", opt)
            with dst.open("rb") as file:
                for t in [params, pooled, hidden, logits, losses, grads, params - 0.01 * grads]:
                    compare(np.fromfile(file, np.float32, t.numel()), t, 5e-4)
                assert not file.read()
        call("--mode", "step", "--input", src, "--output", dst, "--precision", "fp16")
        with dst.open("rb") as file:
            compare(np.fromfile(file, np.float32, params.numel()), params, 0)
            for tensor in (pooled, hidden, logits, losses, grads):
                actual = np.fromfile(file, np.float32, tensor.numel())
                expected = tensor.detach().numpy().ravel()
                assert np.isfinite(actual).all()
                error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                assert error < 0.1, (tensor.shape, error)
            updated = np.fromfile(file, np.float32, params.numel())
            expected = params.detach().numpy() - 0.01 * actual
            np.testing.assert_allclose(updated, expected, atol=1e-7, rtol=1e-6)
            assert not file.read()
        print("FP16 convolution forward, backward and SGD passed")
    model.double()
    model.zero_grad()

    def objective():
        return F.cross_entropy(model(x.double()), y)

    objective().backward()
    for variable in (model[0].weight, model[14].weight, model[15].weight, model[-1].bias):
        index = np.unravel_index(variable.grad.abs().argmax().item(), variable.shape)
        finite_difference(objective, variable, index, variable.grad, 1e-7)
    print(f"Network gradients passed, CUDA={gpu}")


def overfit(root, gpu):
    train = synthetic(40, 100)
    test = synthetic(30, 101)
    if gpu:
        src, dst = root / "train.bin", root / "pred"
        src.write_bytes(train.tobytes())
        ckpt = root / "model.ckpt"
        call("--input", src, "--output", ckpt, "--mode", "train", "--epochs", 60)
        saved = ckpt.read_bytes()
        assert 0 < len(saved) <= 128 * 1024**2
        for data in (train, test):
            src.write_bytes(data.tobytes())
            log = call("--input", src, "--output", dst)
            result = dst.read_bytes()
            call("--input", src, "--output", dst, "--mode", "eval")
            assert result == dst.read_bytes() and ckpt.read_bytes() == saved
            predictions = np.loadtxt(dst, dtype=int)
            assert predictions.shape == (len(data),)
            mistakes = np.flatnonzero(predictions != data[:, 1])
            assert f"errors={len(mistakes)}" in log.split()
            acc = 1 - len(mistakes) / len(data)
            print(f"CUDA N={len(data)} accuracy={acc:.4f}")
            assert acc >= 0.9
        # Evaluation may only use labels for metrics and error indices.
        test[:, 1] = (test[:, 1] + 1) % 100
        src.write_bytes(test.tobytes())
        call("--input", src, "--output", dst)
        assert dst.read_bytes() == result
        ckpt.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        call("--input", src, "--output", dst, expected=2)
    else:
        model = network()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        rng = np.random.default_rng(42)
        for epoch in range(60):
            rng.shuffle(train)
            if epoch in (36, 51):
                optimizer.param_groups[0]["lr"] *= 0.2
            run_epoch(model, train, 32, "cpu", optimizer)
        for data in (train, test):
            loss, acc = run_epoch(model, data, 32, "cpu")
            print(f"CPU reference N={len(data)} loss={loss:.6f} accuracy={acc:.4f}")
            assert acc >= 0.9


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--binary", default="build/submission")
    args = parser.parse_args()
    binary = args.binary
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        cli(root)
        if not args.cpu:
            scan(root)
        for count in (1, 5, 33):
            operations(root, not args.cpu, count)
        full_step(root, not args.cpu)
        overfit(root, not args.cpu)
