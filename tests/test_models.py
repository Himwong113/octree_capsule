"""CPU forward checks for the three documented entry points."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model_octree_capsule_cls_v8c import OctreeCaps
from model_octree_partseg_v1 import OctreeCaps_partseg as AttentionModel
from model_octree_partseg_v9 import OctreeCaps_partseg as XYZModel


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.octree = torch.rand(1, 1, 4681)
        self.label = F.one_hot(torch.tensor([1]), 16).float()
        self.args = SimpleNamespace(treedepth=4, dropout=0.5, num_points=1024, no_cuda=True)

    @torch.no_grad()
    def test_classification(self):
        model = OctreeCaps(self.args).eval()
        self.assertEqual(model(self.octree).shape, (1, 40))

    @torch.no_grad()
    def test_attention_segmentation(self):
        model = AttentionModel(self.args, output_channel=16).eval()
        self.assertEqual(model(self.octree, self.label).shape, (1, 50, 1024))

    @torch.no_grad()
    def test_xyz_segmentation(self):
        self.args.num_points = 2048
        model = XYZModel(self.args, output_channel=16).eval()
        result = model(self.octree, torch.rand(1, 2048, 3), self.label)
        self.assertEqual(result.shape, (1, 50, 2048))
        self.assertTrue(torch.isfinite(result).all())
