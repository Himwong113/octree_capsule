"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: data.py
@Time: 2018/10/13 6:21 PM

ShapeNet samples with the original XYZ coordinates for the v9 model.
"""

import torch

from data import (
    ModelNet40,
    download,
    download_shapenetpart,
    jitter_pointcloud,
    key2tensor,
    load_color_partseg,
    load_data,
    load_data_partseg,
    octree_one_hot,
    translate_pointcloud,
)
from data import ShapeNetPart as BaseShapeNetPart

__all__ = [
    "ModelNet40",
    "PointCloudProcessor",
    "ShapeNetPart",
    "download",
    "download_shapenetpart",
    "jitter_pointcloud",
    "key2tensor",
    "load_color_partseg",
    "load_data",
    "load_data_partseg",
    "octree_one_hot",
    "translate_pointcloud",
]


class ShapeNetPart(BaseShapeNetPart):
    def __getitem__(self, item):
        return self._sample(item)


class PointCloudProcessor:
    def __init__(self, point_cloud, num_points, max_depth=4):
        self.num_points = num_points
        self.max_depth = max_depth + 1
        self.pcd = point_cloud
        self.index_vec = [[] for _ in range(num_points)]
        self.tensor_data = None

    def create_zero_tensor(self, n):
        size = [8] * n
        return torch.zeros(*size)

    def traverse_callback(self, node, node_info):
        import open3d as o3d

        if isinstance(node, o3d.geometry.OctreeInternalPointNode):
            for index in node.indices:
                self.index_vec[index].append(node_info.child_index)

        return False  # No early stopping

    def process_point_cloud(self):
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.pcd)
        octree = o3d.geometry.Octree(max_depth=self.max_depth)
        octree.convert_from_point_cloud(pcd, size_expand=0.01)
        octree.traverse(self.traverse_callback)

    def generate_tensors(self):
        for i in range(len(self.index_vec)):
            temp = self.create_zero_tensor(self.max_depth)
            if self.index_vec[i]:  # Ensure list is not empty
                temp[tuple(self.index_vec[i])] = 1
            temp = temp.flatten()
            self.index_vec[i] = temp
        self.tensor_data = torch.stack(self.index_vec)

    def get_tensor_data(self):
        if self.tensor_data is None:
            self.process_point_cloud()
            self.generate_tensors()

        return self.tensor_data[:, : 8 ** (self.max_depth - 1)]
