"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: util
@Time: 4/5/19 3:47 PM
"""

import torch
import torch.nn.functional as F


def cal_loss(pred, gold, smoothing=True, mode="cls"):
    """Cross entropy for class logits or flattened point-wise part logits."""
    if mode not in ("cls", "seg"):
        raise ValueError(f"Unknown loss mode: {mode}")
    gold = gold.reshape(-1)
    if not smoothing:
        return F.cross_entropy(pred, gold)

    # Assign the remaining mass only to the incorrect classes.
    eps = 0.2
    targets = torch.zeros_like(pred).scatter_(1, gold[:, None], 1)
    targets = targets * (1 - eps) + (1 - targets) * eps / (pred.size(1) - 1)
    return -(targets * F.log_softmax(pred, dim=1)).sum(dim=1).mean()


class IOStream:
    def __init__(self, path):
        self.f = open(path, "a")  # noqa: SIM115 - closed by the training entry point

    def cprint(self, text):
        print(text)
        self.f.write(text + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
