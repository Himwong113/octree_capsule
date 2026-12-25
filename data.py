"""ModelNet40 and ShapeNetPart datasets with level-ordered octree occupancy.

@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: data.py
@Time: 2018/10/13 6:21 PM
"""

import json
from functools import cached_property
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile, is_zipfile

import h5py
import numpy as np
import torch
from ocnn.octree import Octree, Points
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELNET = "modelnet40_ply_hdf5_2048"
SHAPENET = "shapenet_part_seg_hdf5_data"
CATEGORIES = (
    "airplane",
    "bag",
    "cap",
    "car",
    "chair",
    "earphone",
    "guitar",
    "knife",
    "lamp",
    "laptop",
    "motorbike",
    "mug",
    "pistol",
    "rocket",
    "skateboard",
    "table",
)
PART_COUNTS = (4, 2, 2, 4, 4, 3, 3, 2, 4, 2, 6, 2, 3, 3, 3, 3)
PART_STARTS = (0, *accumulate(PART_COUNTS[:-1]))


def _prepare_dataset(name, folder):
    target = DATA_DIR / name
    if target.is_dir():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA_DIR) as tmp:
        archive = ROOT / f"{name}.zip"
        # The original checkout can contain an incomplete ModelNet archive.
        if not is_zipfile(archive):
            archive = Path(tmp) / archive.name
            urlretrieve(f"https://shapenet.cs.stanford.edu/media/{name}.zip", archive)
        with ZipFile(archive) as dataset:
            dataset.extractall(tmp)
        (Path(tmp) / folder).rename(target)


def download():
    _prepare_dataset(MODELNET, MODELNET)


def download_shapenetpart():
    _prepare_dataset(SHAPENET, "hdf5_data")


def _load_shards(files, fields):
    if not files:
        raise FileNotFoundError(f"No matching HDF5 shards under {DATA_DIR}")
    columns = [[] for _ in fields]
    for path in files:
        with h5py.File(path, "r") as shard:
            for column, field in zip(columns, fields):
                dtype = np.float32 if field == "data" else np.int64
                column.append(shard[field][:].astype(dtype, copy=False))
    return tuple(np.concatenate(column, axis=0) for column in columns)


def load_data(partition):
    download()
    files = sorted((DATA_DIR / MODELNET).glob(f"ply_data_{partition}*.h5"))
    return _load_shards(files, ("data", "label"))


def load_data_partseg(partition):
    download_shapenetpart()
    directory = DATA_DIR / SHAPENET
    if (directory / "hdf5_data").is_dir():
        directory /= "hdf5_data"
    splits = ("train", "val") if partition == "trainval" else (partition,)
    files = [path for split in splits for path in sorted(directory.glob(f"*{split}*.h5"))]
    return _load_shards(files, ("data", "label", "pid"))


def translate_pointcloud(pointcloud):
    scale = np.random.uniform(2 / 3, 3 / 2, size=3)
    shift = np.random.uniform(-0.2, 0.2, size=3)
    return (pointcloud * scale + shift).astype("float32")


def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    pointcloud += np.clip(sigma * np.random.randn(*pointcloud.shape), -clip, clip)
    return pointcloud


def key2tensor(point, depth):
    octree = Octree(depth=depth)
    octree.build_octree(point_cloud=Points(torch.from_numpy(point)))
    return [octree.key(level, True) for level in range(depth + 1)]


def octree_one_hot(point, depth):
    """Concatenate occupancy masks from the root to the leaves in OCNN key order."""
    levels = []
    for level, keys in enumerate(key2tensor(point, depth)):
        occupied = torch.zeros(8**level)
        occupied[keys] = 1
        levels.append(occupied)
    return torch.cat(levels)


class ModelNet40(Dataset):
    def __init__(self, num_points, partition="train", treedepth=4):
        self.data, self.label = load_data(partition)
        self.num_points = num_points
        self.partition = partition
        self.depth = treedepth

    def __getitem__(self, item):
        points = self.data[item, : self.num_points]
        return octree_one_hot(points, self.depth).unsqueeze(0), self.label[item]

    def __len__(self):
        return len(self.data)


def load_color_partseg():
    path = ROOT / "prepare_data/meta/partseg_colors.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Part visualization needs the ShapeNetPart color map at {path}")
    with path.open() as stream:
        return np.array([entry["color"] for entry in json.load(stream)])


class ShapeNetPart(Dataset):
    def __init__(self, num_points, partition="trainval", class_choice=None, depth=4):
        self.data, self.label, self.seg = load_data_partseg(partition)
        self.cat2id = {name: index for index, name in enumerate(CATEGORIES)}
        self.cat2id["motor"] = self.cat2id["motorbike"]
        self.seg_num = list(PART_COUNTS)
        self.index_start = list(PART_STARTS)
        self.depth = depth
        self.num_points = num_points
        self.partition = partition
        self.class_choice = class_choice
        self.seg_num_all = sum(PART_COUNTS)
        self.seg_start_index = 0
        if class_choice is not None:
            category = self.cat2id[class_choice]
            mask = self.label.reshape(-1) == category
            self.data = self.data[mask]
            self.label = self.label[mask]
            self.seg = self.seg[mask]
            self.seg_num_all = PART_COUNTS[category]
            self.seg_start_index = PART_STARTS[category]

    @cached_property
    def partseg_colors(self):
        return load_color_partseg()

    def _sample(self, item):
        points = self.data[item, : self.num_points]
        parts = self.seg[item, : self.num_points]
        if self.partition == "trainval":
            indices = np.random.permutation(len(points))
            points, parts = points[indices], parts[indices]
        octree = octree_one_hot(points, self.depth).unsqueeze(0)
        return octree, points, self.label[item], parts

    def __getitem__(self, item):
        octree, _, label, parts = self._sample(item)
        return octree, label, parts

    def __len__(self):
        return len(self.data)
