"""Train or evaluate the ModelNet40 octree classifier."""

import argparse
from pathlib import Path

import torch
import visdom
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import ModelNet40
from model_octree_capsule_cls_v8c import OctreeCaps
from training import (
    checkpoints,
    make_optimizer,
    parse_bool,
    record_epoch,
    resume,
    scores,
    setup_run,
)
from util import cal_loss


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for data, labels in tqdm(loader):
            labels = labels.to(device).reshape(-1)
            if training:
                optimizer.zero_grad()
            logits = model(data.to(device))
            loss = cal_loss(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            targets.append(labels.cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return {"loss": total_loss / sum(map(len, targets)), **scores(targets, predictions)}


def run(args, io, directory, vis):
    device = torch.device("cuda" if args.cuda else "cpu")
    model = torch.nn.DataParallel(OctreeCaps(args=args).to(device))
    test_data = ModelNet40(args.num_points, "test", args.treedepth)
    test_loader = DataLoader(
        test_data, batch_size=args.test_batch_size, num_workers=args.workers, shuffle=True
    )
    if args.eval:
        files = [(0, Path(args.model_path))] if args.model_path else checkpoints(directory)
        if not files:
            raise FileNotFoundError(f"No model checkpoints in {directory}")
        for epoch, path in files:
            try:
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            except RuntimeError as error:
                if args.model_path:
                    raise
                io.cprint(f"Skipping incompatible checkpoint {path}: {error}")
                continue
            values = run_epoch(model, test_loader, device)
            record_epoch(io, vis, {}, directory, "test_eval", epoch, values)
        return

    train_data = ModelNet40(args.num_points, "train", args.treedepth)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=True,
        drop_last=len(train_data) >= args.batch_size,
    )
    optimizer, scheduler = make_optimizer(args, model)
    start = resume(model, directory, device)
    best_accuracy = 0.0
    train_history, test_history = {}, {}
    for epoch in range(start, args.epochs):
        train_values = run_epoch(model, train_loader, device, optimizer)
        if args.scheduler == "cos" or optimizer.param_groups[0]["lr"] > 1e-9:
            scheduler.step()
        if args.scheduler == "step" and optimizer.param_groups[0]["lr"] < 1e-9:
            for group in optimizer.param_groups:
                group["lr"] = 1e-4
        test_values = run_epoch(model, test_loader, device)
        if test_values["accuracy"] >= best_accuracy or epoch % 9 == 0:
            best_accuracy = max(best_accuracy, test_values["accuracy"])
            torch.save(model.state_dict(), directory / f"model_{epoch}.pt")
        record_epoch(io, vis, train_history, directory, "train", epoch, train_values)
        record_epoch(io, vis, test_history, directory, "test", epoch, test_values)


def main():
    parser = argparse.ArgumentParser(description="Point Cloud Recognition")
    parser.add_argument(
        "--exp_name", type=str, default="exp", metavar="N", help="Name of the experiment"
    )
    parser.add_argument("--model", choices=["octreecaps"], default="octreecaps")
    parser.add_argument("--dataset", type=str, default="modelnet40", metavar="N", choices=["modelnet40"])
    parser.add_argument(
        "--scheduler",
        type=str,
        default="step",
        metavar="N",
        choices=["cos", "step"],
        help="Scheduler to use, [cos, step]",
    )
    parser.add_argument("--batch_size", type=int, default=32, metavar="batch_size", help="Batch size")
    parser.add_argument(
        "--test_batch_size", type=int, default=16, metavar="batch_size", help="Batch size"
    )
    parser.add_argument("--epochs", type=int, default=250, metavar="N", help="Number of training epochs")
    parser.add_argument(
        "--use_sgd", type=parse_bool, nargs="?", const=True, default=False, help="Use SGD"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        metavar="LR",
        help="learning rate (default: 0.001, 0.1 if using sgd)",
    )
    parser.add_argument(
        "--momentum", type=float, default=0.9, metavar="M", help="SGD momentum (default: 0.9)"
    )
    parser.add_argument(
        "--no_cuda", type=parse_bool, nargs="?", const=True, default=False, help="Use CPU"
    )
    parser.add_argument("--seed", type=int, default=1, metavar="S", help="random seed (default: 1)")
    parser.add_argument(
        "--eval", type=parse_bool, nargs="?", const=True, default=False, help="evaluate the model"
    )
    parser.add_argument("--num_points", type=int, default=1024, help="num of points to use")
    parser.add_argument("--dropout", type=float, default=0.5, help="dropout rate")
    parser.add_argument(
        "--emb_dims", type=int, default=1024, metavar="N", help="Dimension of embeddings"
    )
    parser.add_argument("--k", type=int, default=20, metavar="N", help="Num of nearest neighbors to use")
    parser.add_argument("--model_path", type=str, default="", metavar="N", help="Pretrained model path")
    parser.add_argument("--treedepth", type=int, default=4, metavar="N", help="Octree depth")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker processes")
    parser.add_argument("--visdom", type=parse_bool, nargs="?", const=True, default=True)
    args = parser.parse_args()
    directory, io = setup_run(
        args, "checkpoints", ["octree_levels.py", Path(__file__).name, "model_octree_capsule_cls_v8c.py"]
    )
    try:
        vis = visdom.Visdom(env=args.exp_name) if args.visdom else None
        run(args, io, directory, vis)
    finally:
        io.close()


if __name__ == "__main__":
    main()
