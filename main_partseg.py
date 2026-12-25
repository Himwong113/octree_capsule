"""
@Author: An Tao, Pengliang Ji
@Contact: ta19@mails.tsinghua.edu.cn, jpl1723@buaa.edu.cn
@File: main_partseg.py
@Time: 2021/7/20 7:49 PM

Shared ShapeNetPart training and evaluation for the v1 and v9 models.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import visdom
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import CATEGORIES, PART_COUNTS, PART_STARTS
from data_v2 import ShapeNetPart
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


def calculate_shape_IoU(pred_np, seg_np, label, class_choice, visual=False):
    """Average part IoU per shape. A part absent from both masks scores one."""
    shape_ious = []
    for prediction, truth, category in zip(pred_np, seg_np, np.asarray(label).reshape(-1)):
        start = 0 if class_choice else PART_STARTS[category]
        part_ious = []
        for part in range(start, start + PART_COUNTS[category]):
            predicted, actual = prediction == part, truth == part
            union = np.count_nonzero(predicted | actual)
            intersection = np.count_nonzero(predicted & actual)
            part_ious.append(intersection / union if union else 1.0)
        shape_ious.append(np.mean(part_ious))
    return shape_ious


def save_cloud(path, points, colors):
    xyzrgb = np.column_stack((points, colors))
    if path.suffix == ".txt":
        np.savetxt(path, xyzrgb, fmt="%s")
    else:
        from plyfile import PlyData, PlyElement

        fields = [(axis, "f4") for axis in ("x", "y", "z")]
        fields.extend((channel, "u1") for channel in ("red", "green", "blue"))
        vertices = np.array(list(map(tuple, xyzrgb)), dtype=fields)
        PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def visualize(args, dataset, counts, points, predicted, truth, labels, ious):
    category, _, index = args.visu.partition("_")
    if category == "motor":
        category = CATEGORIES[10]
    colors = dataset.partseg_colors
    for xyz, pred, target, label, iou in zip(points, predicted, truth, labels, ious):
        name = CATEGORIES[label]
        number = counts[name]
        counts[name] += 1
        if category not in ("all", name) or (index and index != str(number)):
            continue
        directory = Path("outputs") / args.exp_name / "visualization" / name
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{name}_{number}"
        offset = dataset.seg_start_index
        save_cloud(
            directory / f"{stem}_pred_{round(iou, 4)}.{args.visu_format}", xyz, colors[pred + offset]
        )
        save_cloud(directory / f"{stem}_gt.{args.visu_format}", xyz, colors[target + offset])


def run_epoch(args, model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    dataset = loader.dataset
    total_loss = 0.0
    targets, predictions, ious = [], [], []
    counts = Counter()
    with torch.set_grad_enabled(training):
        for octree, points, labels, parts in tqdm(loader):
            labels = labels.reshape(-1)
            categories = F.one_hot(labels, num_classes=len(CATEGORIES)).float().to(device)
            parts = parts.to(device) - dataset.seg_start_index
            octree = octree.to(device)
            if training:
                optimizer.zero_grad()
            if args.use_xyz:
                logits = model(octree, points.to(device), categories)
            else:
                logits = model(octree, categories)
            logits = logits.transpose(1, 2).contiguous()
            loss = cal_loss(logits.view(-1, dataset.seg_num_all), parts.reshape(-1), mode="seg")
            if training:
                loss = torch.nan_to_num(loss, nan=3.7)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            truth = parts.cpu().numpy()
            predicted = logits.argmax(dim=2).cpu().numpy()
            targets.append(truth)
            predictions.append(predicted)
            batch_ious = calculate_shape_IoU(predicted, truth, labels.numpy(), args.class_choice)
            ious.extend(batch_ious)
            if args.eval and args.visu:
                visualize(
                    args, dataset, counts, points.numpy(), predicted, truth, labels.numpy(), batch_ious
                )

    return {"loss": total_loss / len(ious), **scores(targets, predictions), "iou": np.mean(ious)}


def run(args, io, directory, vis, model_class):
    device = torch.device("cuda" if args.cuda else "cpu")
    dataset = ShapeNetPart(
        args.num_points, "test" if args.eval else "trainval", args.class_choice, args.treedepth
    )
    model = model_class(args, output_channel=args.channels, seg_num=dataset.seg_num_all)
    model = torch.nn.DataParallel(model.to(device))
    if args.eval:
        if args.model_path:
            path = Path(args.model_path)
        else:
            files = checkpoints(directory)
            if not files:
                raise FileNotFoundError(f"No model checkpoints in {directory}")
            path = files[-1][1]
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        loader = DataLoader(dataset, batch_size=args.test_batch_size, shuffle=False)
        values = run_epoch(args, model, loader, device)
        io.cprint(f"Test {path}: {values}")
        return

    if args.use_xyz and len(dataset) == 1:
        raise ValueError("The XYZ model needs at least two shapes to train.")
    # Keep smaller category subsets, except for a singleton XYZ batch.
    drop_last = len(dataset) >= max(100, args.batch_size)
    if args.use_xyz and len(dataset) % args.batch_size == 1:
        drop_last = True
    loader = DataLoader(
        dataset,
        num_workers=args.workers,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    optimizer, scheduler = make_optimizer(args, model)
    start = resume(model, directory, device) if args.use_xyz else 0
    history = {}
    for epoch in range(start, args.epochs):
        values = run_epoch(args, model, loader, device, optimizer)
        if args.scheduler == "cos" or optimizer.param_groups[0]["lr"] > 1e-5:
            scheduler.step()
        if args.scheduler == "step":
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"], 1e-5)
        if not args.use_xyz or epoch % 4 == 0:
            torch.save(model.state_dict(), directory / f"model_{epoch}.pt")
        if args.use_xyz:
            record_epoch(io, vis, history, directory, "train", epoch, values)
        else:
            io.cprint(f"Train {epoch}: {values}")
            if vis is not None:
                vis.scatter(
                    torch.tensor([epoch]),
                    torch.tensor([values["loss"]]),
                    win="Train Loss",
                    update="append",
                )


def main(use_xyz=False):
    parser = argparse.ArgumentParser(description="Point Cloud Part Segmentation")
    parser.add_argument(
        "--exp_name", type=str, default="exp", metavar="N", help="Name of the experiment"
    )
    parser.add_argument("--model", choices=["octreecaps_part"], default="octreecaps_part")
    parser.add_argument(
        "--dataset", type=str, default="shapenetpart", metavar="N", choices=["shapenetpart"]
    )
    parser.add_argument("--class_choice", choices=[*CATEGORIES, "motor"])
    parser.add_argument("--batch_size", type=int, default=32, metavar="batch_size", help="Batch size")
    parser.add_argument(
        "--test_batch_size", type=int, default=16, metavar="batch_size", help="Batch size"
    )
    parser.add_argument("--epochs", type=int, default=200, metavar="N", help="Number of training epochs")
    parser.add_argument(
        "--use_sgd", type=parse_bool, nargs="?", const=True, default=False, help="Use SGD"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.006 if use_xyz else 0.001,
        metavar="LR",
        help="Learning rate before SGD scaling",
    )
    parser.add_argument(
        "--momentum", type=float, default=0.9, metavar="M", help="SGD momentum (default: 0.9)"
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="step" if use_xyz else "cos",
        metavar="N",
        choices=["cos", "step"],
        help="Scheduler to use, [cos, step]",
    )
    parser.add_argument(
        "--no_cuda", type=parse_bool, nargs="?", const=True, default=False, help="Use CPU"
    )
    parser.add_argument("--seed", type=int, default=1, metavar="S", help="random seed (default: 1)")
    parser.add_argument(
        "--eval", type=parse_bool, nargs="?", const=True, default=False, help="evaluate the model"
    )
    parser.add_argument(
        "--num_points", type=int, default=2048 if use_xyz else 1024, help="num of points to use"
    )
    parser.add_argument("--channels", type=int, default=16, help="modelchannel")
    parser.add_argument("--dropout", type=float, default=0.5, help="dropout rate")
    parser.add_argument(
        "--emb_dims", type=int, default=1024, metavar="N", help="Dimension of embeddings"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=40,
        metavar="N",
        help="Num of nearest neighbors to use",
    )
    parser.add_argument("--model_path", type=str, default="", metavar="N", help="Pretrained model path")
    parser.add_argument("--visu", type=str, default="", help="all, a category or a category_index")
    parser.add_argument(
        "--visu_format", choices=["txt", "ply"], default="ply", help="file format of visualization"
    )
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker processes")
    parser.add_argument("--visdom", type=parse_bool, nargs="?", const=True, default=True)
    parser.add_argument("--treedepth", type=int, default=4, help="Octree depth")
    args = parser.parse_args()
    if args.treedepth != 4:
        parser.error("This encoder expects a depth-4 octree (4,681 keys).")
    args.use_xyz = use_xyz
    if args.class_choice == "motor":
        args.class_choice = CATEGORIES[10]
    if use_xyz and not args.eval and args.batch_size == 1:
        parser.error("The XYZ model needs at least two training samples per batch for BatchNorm.")
    if use_xyz:
        from model_octree_partseg_v9 import OctreeCaps_partseg

        sources = ["main_partseg_v2.py", "model_octree_partseg_v9.py"]
    else:
        from model_octree_partseg_v1 import OctreeCaps_partseg

        sources = ["model_octree_partseg_v1.py"]
    directory, io = setup_run(
        args,
        "outputs",
        ["main_partseg.py", "data_v2.py", "octree_levels.py", "attention_decoder.py", *sources],
    )
    try:
        vis = visdom.Visdom(env=args.exp_name) if args.visdom and not args.eval else None
        run(args, io, directory, vis, OctreeCaps_partseg)
    finally:
        io.close()


if __name__ == "__main__":
    main()
