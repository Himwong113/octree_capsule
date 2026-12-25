"""Train the v9 ShapeNetPart model with octrees, XYZ coordinates and category labels."""

from main_partseg import calculate_shape_IoU
from main_partseg import main as run_partseg

__all__ = ["calculate_shape_IoU", "main"]


def main():
    run_partseg(use_xyz=True)


if __name__ == "__main__":
    main()
