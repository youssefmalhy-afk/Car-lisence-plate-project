# Data

The images and annotations are **not stored in this repo** (see `.gitignore`). Download them and put them in the folder shown below.

## Dataset

| | |
|---|---|
| Name | Car License Plate Detection |
| Source | Kaggle: https://www.kaggle.com/datasets/andrewmvd/car-plate-detection |
| Original source | Make ML: https://makeml.app/datasets/cars-license-plates |
| Size | 433 images (302 unique after removing exact duplicates) |
| Annotations | Pascal VOC XML, one file per image, with the plate bounding box(es) |
| Licence | Public domain |

## How to get it

1. Download the zip from the Kaggle link above (a free Kaggle account is needed).
2. Unzip it. You get two folders: `images/` and `annotations/`.
3. Put them here, so the layout is:

```
data/raw/LicensePlateDataset/
├── images/        (433 image files)
└── annotations/   (433 .xml files)
```

This is the path in `configs/base.yaml` (`dataset_path`). `data/raw/` is git-ignored, so the files never get committed.

## Quick check

```bash
python -c "from src.data import build_dataframe, clean_dataframe; from src.utils import load_config; import os; c=load_config('configs/base.yaml'); p=c['dataset_path']; df=clean_dataframe(build_dataframe(os.path.join(p,'images'), os.path.join(p,'annotations'))); print(len(df))"
```

It should print `302`. The split then gives 211 / 45 / 46 (train / val / test).

## Citation

```
@misc{make ml,
  title={Car License Plates Dataset},
  url={https://makeml.app/datasets/cars-license-plates},
  journal={Make ML}}
```
