# ocnn_capsule

[Architecture page](docs/model-architecture.html) · [Detailed block diagram](docs/model-architecture.svg)

![OctreeCaps overview for ModelNet40 and ShapeNetPart](docs/model-overview.svg)

## Run the models

Use a PyTorch environment with the packages in `requirements.txt`. Run the commands from the repository root. Use different experiment names for the two segmentation models because they share the same output directory.

| Task | Command | Model weights |
| --- | --- | --- |
| ModelNet40 classification | `python main_cls.py --exp_name cls --visdom False` | `checkpoints/cls/models/` |
| ShapeNetPart with attention | `python main_partseg.py --exp_name parts_v1 --visdom False` | `outputs/parts_v1/models/` |
| ShapeNetPart with XYZ features | `python main_partseg_v2.py --exp_name parts_v9 --visdom False` | `outputs/parts_v9/models/` |

Open `docs/model-architecture.html` locally in a browser to see both diagrams and the layer dimensions. The model links in the table lead to the implementations used by each entry point.

## Data and evaluation

The loaders look for extracted HDF5 files under `data/modelnet40_ply_hdf5_2048/` and `data/shapenet_part_seg_hdf5_data/`. ShapeNetPart also accepts a nested `hdf5_data/` folder. When the directories are missing, the loaders try a local ZIP and then the original Stanford download URL. The bundled ModelNet archive is incomplete. If the host is unavailable, place the extracted shards in these directories.

Add `--eval --model_path path/to/model_0.pt` to evaluate a checkpoint with the same model settings. Use `--workers 0` for single-process data loading. ShapeNetPart visualization with `--visu all` also needs `prepare_data/meta/partseg_colors.txt`.

Run the offline regression checks with `python -m unittest discover -s tests`.
