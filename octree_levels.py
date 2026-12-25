"""Convert a flattened octree to the depth stack used by the 3D convolutions."""

from math import isqrt

import torch


def stack_levels(data, depth, *, include_root):
    """Tile entire levels in key order, preserving each model's original offsets."""
    side = isqrt(8**depth)
    if side * side != 8**depth:
        raise ValueError("The convolution grid needs an even octree depth")
    # The v8c classifier reads from offset zero but starts with an eight-key
    # slice. Keep this alignment for its existing checkpoints.
    start = 0
    grids = []
    for level in range(0 if include_root else 1, depth + 1):
        size = 8**level
        keys = data[:, :, start : start + size]
        grids.append(keys.repeat(1, 1, 8 ** (depth - level)))
        start += size
    return torch.cat(grids, dim=1).view(data.size(0), 1, len(grids), side, side)
