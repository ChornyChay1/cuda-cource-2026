import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run(executable, *args):
    result = subprocess.run([executable, *args], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{executable.name} exited with {result.returncode}\n{result.stderr}")
    return result.stdout


def read_records(stdout):
    records = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        name, *values = line.split()
        records[name] = [float(value) for value in values]
    return records


def check_step(records, checkpoint):
    import torch

    initial = [float(value) for value in checkpoint.read_text().splitlines()[1:]]
    hidden = torch.nn.Linear(1, 16)
    output = torch.nn.Linear(16, 1)
    reference = torch.nn.Sequential(hidden, torch.nn.Tanh(), output)
    params = [hidden.weight, hidden.bias, output.weight, output.bias]
    initial_groups = (initial[:16], initial[16:32], initial[32:48], initial[48:])
    with torch.no_grad():
        for param, values in zip(params, initial_groups):
            param.copy_(torch.tensor(values, dtype=param.dtype).reshape_as(param))

    x = torch.tensor(records["inputs"]).reshape(-1, 1)
    y = torch.tensor(records["targets"]).reshape(-1, 1)
    optimizer = torch.optim.SGD(reference.parameters(), lr=records["learning_rate"][0])
    predictions = reference(x)
    loss = torch.nn.functional.mse_loss(predictions, y)
    loss.backward()
    gradients = torch.cat([param.grad.flatten() for param in params])
    optimizer.step()
    updated = torch.cat([param.detach().flatten() for param in params])

    relative_tolerance = 1e-4
    absolute_tolerance = 2e-6
    step = {
        "reference": f"PyTorch {torch.__version__} CPU",
        "samples": len(records["inputs"]),
        "learning_rate": records["learning_rate"][0],
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
    }
    for name, expected in (
        ("predictions", predictions.detach().flatten()),
        ("loss", loss.detach().reshape(1)),
        ("gradients", gradients),
        ("updated", updated),
    ):
        actual = torch.tensor(records[name], dtype=expected.dtype)
        torch.testing.assert_close(
            actual, expected, rtol=relative_tolerance, atol=absolute_tolerance
        )
        step[name + "_max_abs_error"] = float((actual - expected).abs().max())

    indices = {"w1[3]": 3, "b1[4]": 20, "w2[5]": 37, "b2": 48}
    step["hidden_gradient_w1[3]"] = records["gradients"][3]
    assert abs(step["hidden_gradient_w1[3]"]) > 1e-5
    difference_errors = {
        name: abs(records["gradients"][index] - numerical)
        for (name, index), numerical in zip(indices.items(), records["finite_differences"])
    }
    tolerance = 5e-4
    assert max(difference_errors.values()) <= tolerance, difference_errors
    step["finite_differences"] = {
        "step": records["difference_step"][0],
        "absolute_tolerance": tolerance,
        "absolute_errors": difference_errors,
    }
    return step


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check_step.py GRADCHECK")
    gradcheck = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="lab4 gradient check ") as temporary:
        initial = Path(temporary) / "model.ckpt"
        records = read_records(run(gradcheck, initial))
        result = check_step(records, initial)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
