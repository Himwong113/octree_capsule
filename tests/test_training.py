"""Offline dataset, metric and checkpoint regression tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
import torch.nn.functional as F

import data
import data_v2
from main_partseg import calculate_shape_IoU
from octree_levels import stack_levels
from training import checkpoints, parse_bool
from util import cal_loss


class TrainingTests(unittest.TestCase):
    def test_level_alignment(self):
        keys = torch.arange(4681).reshape(1, 1, -1)
        cls = stack_levels(keys, 4, include_root=False).flatten(3)
        xyz = stack_levels(keys, 4, include_root=True).flatten(3)
        self.assertEqual(cls[0, 0, :, 0].tolist(), [0, 8, 72, 584])
        self.assertEqual(xyz[0, 0, :, 0].tolist(), [0, 1, 9, 73, 585])
        self.assertEqual(cls[0, 0, 0, :16].tolist(), list(range(8)) * 2)
        self.assertEqual(xyz[0, 0, -1, -1].item(), 4680)

    def test_dataset_contracts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "DATA_DIR", Path(tmp)):
            folder = Path(tmp) / data.SHAPENET / "hdf5_data"
            folder.mkdir(parents=True)
            points = np.random.default_rng(3).uniform(-0.8, 0.8, (1, 16, 3)).astype("f4")
            for split, category in [("train", 0), ("val", 1), ("test", 1)]:
                with h5py.File(folder / f"ply_data_{split}0.h5", "w") as shard:
                    shard["data"] = points
                    shard["label"] = [[category]]
                    shard["pid"] = np.full((1, 16), data.PART_STARTS[category])
            base = data.ShapeNetPart(16, "trainval")
            self.assertEqual(len(base), 2)
            self.assertEqual(len(base[0]), 3)
            single = data_v2.ShapeNetPart(16, "test", class_choice="bag")
            self.assertEqual(len(single), 1)
            self.assertEqual((single.seg_num_all, single.seg_start_index), (2, 4))
            octree, xyz, label, parts = single[0]
            np.testing.assert_array_equal(xyz, points[0])
            self.assertEqual(octree.shape, (1, 4681))
            self.assertEqual(label.item(), 1)
            self.assertTrue(np.all(parts == 4))

    def test_iou_for_single_shape(self):
        label = np.array([[1]])
        pred = np.array([[4, 4, 5]])
        truth = np.array([[4, 5, 5]])
        self.assertEqual(calculate_shape_IoU(pred, truth, label, None), [0.5])
        self.assertEqual(calculate_shape_IoU(pred - 4, truth - 4, label, "bag"), [0.5])
        self.assertEqual(calculate_shape_IoU(pred, pred, label, None), [1.0])

    def test_loss_modes(self):
        logits = torch.tensor([[1.0, 2.0, -1.0]])
        target = torch.tensor([1])
        expected = F.cross_entropy(logits, torch.tensor([[0.1, 0.8, 0.1]]))
        for mode in ("cls", "seg"):
            torch.testing.assert_close(cal_loss(logits, target, mode=mode), expected)
            torch.testing.assert_close(
                cal_loss(logits, target, False, mode), F.cross_entropy(logits, target)
            )

    def test_checkpoint_order_and_cli(self):
        self.assertFalse(parse_bool("False"))
        self.assertTrue(parse_bool("True"))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("model_12.pt", "model_2.pt", "old_model_14.pt", "model_13.pt.tmp"):
                (Path(tmp) / name).touch()
            self.assertEqual([epoch for epoch, _ in checkpoints(tmp)], [2, 12])
