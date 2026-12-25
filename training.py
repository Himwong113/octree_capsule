"""Experiment setup, checkpoints and metrics shared by the training scripts."""

import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from util import IOStream


def parse_bool(value):
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def setup_run(args, root, sources):
    directory = Path(root) / args.exp_name
    (directory / "models").mkdir(parents=True, exist_ok=True)
    for name in [*sources, "training.py", "util.py", "data.py"]:
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, directory / f"{name}.backup")

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    io = IOStream(directory / "run.log")
    io.cprint(str(args))
    io.cprint(f"Using {torch.cuda.device_count()} GPU(s)" if args.cuda else "Using CPU")
    return directory / "models", io


def checkpoints(directory):
    """Return only complete model_<epoch>.pt filenames in numeric order."""
    result = []
    for path in Path(directory).glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match and path.is_file():
            result.append((int(match[1]), path))
    return sorted(result)


def resume(model, directory, device):
    files = checkpoints(directory)
    if not files:
        return 0
    epoch, path = files[-1]
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    print(f"Loaded {path}")
    return epoch + 1


def make_optimizer(args, model):
    if args.use_sgd:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.scheduler == "cos":
        scheduler = CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-3)
    else:
        scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
    return optimizer, scheduler


def scores(targets, predictions):
    targets = np.concatenate(targets).reshape(-1)
    predictions = np.concatenate(predictions).reshape(-1)
    return {
        "accuracy": metrics.accuracy_score(targets, predictions),
        "avg_accuracy": metrics.balanced_accuracy_score(targets, predictions),
    }


def record_epoch(io, vis, history, directory, split, epoch, values):
    """Keep the original per-epoch CSV layout and plot one value per metric."""
    io.cprint(f"{split} {epoch}, " + ", ".join(f"{key}: {value:.6f}" for key, value in values.items()))
    for key, value in values.items():
        column = f"Avg_{split.title()}_Accuracy" if key == "avg_accuracy" else f"{split}_{key}"
        history.setdefault(column, []).append(value)
        if vis is not None and key != "iou":
            title = column.replace("_", " ").title()
            vis.scatter(
                torch.tensor([epoch]),
                torch.tensor([value]),
                win=title,
                update="append",
                name=f"Epoch_{epoch}",
                opts={"title": title, "xlabel": "Epoch", "ylabel": key},
            )

    path = directory / f"{split}_log_{epoch}.csv"
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(history)
        writer.writerows(zip(*history.values()))
