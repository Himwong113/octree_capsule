# OctreeCaps

OctreeCaps classifies 3D objects and labels their individual parts. Each model converts XYZ coordinates into a depth-4 octree with 4,681 occupancy values. The ModelNet40 classifier predicts one label per object. The ShapeNetPart models use the object category to predict a label for each point.

![OctreeCaps overview with the three paths from a point cloud to object or part scores](docs/model-overview.svg)

[Detailed block diagram](docs/model-architecture.svg) · [Architecture page](docs/model-architecture.html) · [Sample point cloud](airplane_0001.ply)

## Choose a model

| Task | Entry point | Implementation | Default output per shape | Trainable parameters |
| --- | --- | --- | --- | ---: |
| ModelNet40 classification | [main_cls.py](main_cls.py) | [v8c · 3D convolutions and shared MLP](model_octree_capsule_cls_v8c.py) | 40 class scores | 164,097 |
| ShapeNetPart segmentation | [main_partseg.py](main_partseg.py) | [v1 · capsules and attention](model_octree_partseg_v1.py) | 50 parts × 1,024 points | 24,115,942 |
| ShapeNetPart segmentation with XYZ | [main_partseg_v2.py](main_partseg_v2.py) | [v9 · capsules and point coordinates](model_octree_partseg_v9.py) | 50 parts × 2,048 points | 67,385,468 |

The counts use each script’s defaults and all categories. The v9 model also takes the original XYZ coordinates. Both segmentation scripts share the training and evaluation loop in [main_partseg.py](main_partseg.py).

Open `docs/model-architecture.html` in a browser after cloning to see both diagrams, intermediate tensor dimensions and links to the layers.

## Set up and check the installation

Run these commands from the repository root in a Python virtual environment. Install PyTorch for your CPU or GPU first. Install the remaining packages for training and testing from [requirements.txt](requirements.txt) as shown below.

```bash
python -m pip install ocnn==2.2.1 numpy h5py tqdm scikit-learn visdom plyfile
python -m unittest discover -s tests -v
```

The tests run on CPU using generated inputs and temporary HDF5 files. You can check the model outputs and data loaders before downloading either dataset.

## Prepare the data

Place extracted HDF5 shards in the folders shown below. You only need the dataset for your task.

```text
data/
├── modelnet40_ply_hdf5_2048/
│   ├── ply_data_train*.h5
│   └── ply_data_test*.h5
└── shapenet_part_seg_hdf5_data/
    ├── *train*.h5
    ├── *val*.h5
    └── *test*.h5
```

ModelNet40 shards contain `data` and `label`. ShapeNetPart also requires `pid` for the part labels and accepts a nested `hdf5_data/` directory. Segmentation training combines the train and validation splits.

When a dataset directory is missing, [data.py](data.py) checks for a ZIP of the same name in the repository root and then tries the original Stanford host. **The bundled ModelNet40 ZIP is incomplete.** If the download fails, put the extracted shards in the directories above.

## Train

Pick one command. The examples disable Visdom so you can train without a dashboard. Choose distinct experiment names for the two segmentation models because they share the same output directory.

```bash
python main_cls.py --exp_name cls --visdom False
python main_partseg.py --exp_name parts_v1 --visdom False
python main_partseg_v2.py --exp_name parts_v9 --visdom False
```

For a short run, add `--epochs 1 --batch_size 2 --workers 0`. Add `--no_cuda` to force CPU execution. Run any script with `--help` to list its options. The v9 model needs at least two shapes per training batch for batch normalization.

| Entry point | Checkpoint directory | Save and restart behavior |
| --- | --- | --- |
| Classification | `checkpoints/cls/models/` | Saves on a new or tied best test accuracy and every nine epochs from epoch zero. Reloads the latest weights on restart. |
| Segmentation v1 | `outputs/parts_v1/models/` | Saves every epoch and starts from epoch zero on each training run. |
| Segmentation v9 | `outputs/parts_v9/models/` | Saves at epochs 0, 4, 8 and so on. Reloads the latest weights on restart. |

Checkpoints contain model weights. Classification and v9 continue from the next epoch with a new optimizer and learning-rate scheduler. Use a fresh `--exp_name` to start a separate run.

## Evaluate

Use the same model settings and experiment name you trained with. To evaluate one saved checkpoint, pass its path explicitly.

```bash
python main_cls.py --exp_name cls --eval --model_path checkpoints/cls/models/model_0.pt --visdom False
python main_partseg.py --exp_name parts_v1 --eval --model_path outputs/parts_v1/models/model_0.pt --visdom False
python main_partseg_v2.py --exp_name parts_v9 --eval --model_path outputs/parts_v9/models/model_0.pt --visdom False
```

Without `--model_path`, classification evaluates all numbered checkpoints in epoch order. Segmentation evaluates the latest checkpoint and reports point accuracy, balanced accuracy and mean shape IoU.

To train and evaluate a single ShapeNetPart category, use the same `--class_choice` in both commands, for example `--class_choice chair`. The model then predicts only the parts for that category. To export colored point clouds, add `--visu all --visu_format ply` during evaluation and provide the color map at `prepare_data/meta/partseg_colors.txt`.
