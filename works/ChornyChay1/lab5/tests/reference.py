"""A PyTorch reference with the same parameter order as the CUDA checkpoint."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    layers = []
    inputs = 3
    for i, outputs in enumerate([32, 64, 128, 128, 128]):
        layers.extend([nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU()])
        if i in (0, 1, 4):
            layers.append(nn.MaxPool2d(2))
        inputs = outputs
    layers.extend(
        [
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 100),
        ]
    )
    model = nn.Sequential(*layers)
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    assert sum(p.numel() for p in model.parameters()) == 1595556
    return model


def read(path):
    data = np.fromfile(path, dtype=np.uint8).reshape(-1, 3074)
    if not len(data) or np.any(data[:, 0] >= 20) or np.any(data[:, 1] >= 100):
        raise ValueError(f"Bad CIFAR-100 data in {path}")
    return data


def batch(data, device="cpu", augmentation_rng=None):
    images = torch.from_numpy(data[:, 2:].copy()).reshape(-1, 3, 32, 32)
    images = images.float() / 127.5 - 1
    if augmentation_rng is not None:
        padded = F.pad(images, (4, 4, 4, 4))
        for i, (y, x) in enumerate(augmentation_rng.integers(0, 9, (len(images), 2))):
            source = padded[i]
            if augmentation_rng.integers(2):
                source = source.flip(-1)
            images[i] = source[:, y : y + 32, x : x + 32]
    return images.to(device), torch.tensor(data[:, 1], device=device, dtype=torch.long)


def load_initial(model, trace):
    weights = np.fromfile(trace, dtype=np.float32, count=1595556)
    nn.utils.vector_to_parameters(torch.from_numpy(weights), model.parameters())


def run_epoch(model, data, size, device, optimizer=None, augmentation_rng=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for begin in range(0, len(data), size):
            x, y = batch(data[begin : begin + size], device, augmentation_rng)
            prediction = model(x)
            loss = F.cross_entropy(prediction, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(y)
            correct += (prediction.argmax(1) == y).sum()
    return loss_sum.item() / len(data), correct.item() / len(data)


def train(args):
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    augmentation_rng = np.random.default_rng(args.seed) if args.augment else None
    train_data = read(args.directory / "train.bin")
    val = read(args.directory / "val.bin")
    model = network()
    load_initial(model, args.trace)
    model.to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        lr = args.lr * 0.2 ** ((epoch >= 0.6 * args.epochs) + (epoch >= 0.85 * args.epochs))
        optimizer.param_groups[0]["lr"] = lr
        rng.shuffle(train_data)
        loss, acc = run_epoch(
            model, train_data, args.batch, args.device, optimizer, augmentation_rng
        )
        val_loss, val_acc = run_epoch(model, val, args.batch, args.device)
        print(
            f"epoch={epoch + 1} train_loss={loss:.6f} train_acc={acc:.6f} "
            f"val_loss={val_loss:.6f} val_acc={val_acc:.6f}",
            flush=True,
        )
    print(f"training_ms={(time.perf_counter() - start) * 1000:.2f}")
    loss, acc = run_epoch(model, read(args.directory / "test.bin"), args.batch, args.device)
    print(f"eval_loss={loss:.6f} eval_acc={acc:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--augment", type=int, choices=(0, 1), default=0)
    train(parser.parse_args())
