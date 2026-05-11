# EO-SAR Binary Change Detection System

## Project Title & Description

Binary Change Detection on EO-SAR Image Pairs. This repository implements an end-to-end pipeline for pixel-level change detection using co-registered Electro-Optical (EO) and Synthetic Aperture Radar (SAR) pre-event and post-event image pairs. The model predicts binary change masks where `1` indicates change and `0` indicates no-change.

The approach stacks EO and SAR inputs into a combined multi-channel tensor and trains a U-Net segmentation model with BCE + Dice loss to address class imbalance.

## Requirements

- Python 3.10
- Git
- Dependencies pinned in `requirements.txt`

## Environment Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/GangaBalaSagar/EO-SAR-Change-Detection.git
   cd EO-SAR-Change-Detection
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Structure

The dataset is expected in the repository `data` directory with the provided split layout:
```
data/
├── train/
│   └── train/
│       ├── pre-event/
│       ├── post-event/
│       └── target/
├── val/
│   └── val/
│       ├── pre-event/
│       ├── post-event/
│       └── target/
└── test/
    └── test/
        ├── pre-event/
        ├── post-event/
        └── target/
```

The current dataset uses RGB EO pre-event images, single-channel SAR-like post-event images, and binary mask annotations after remapping.

Only the provided dataset is used for training and evaluation; no external imagery is required.

## Training Instructions

Train the model from scratch with the provided configuration file `configs/config.yaml`:
```bash
python train.py --config configs/config.yaml
```

The configuration file includes all hyperparameters used for training, including `data_path`, `image_size`, `batch_size`, `epochs`, optimizer, loss, scheduler, and random seed.

## Evaluation Instructions

Evaluate using the saved checkpoint and the configuration file:
```bash
python eval.py --config configs/config.yaml --weights outputs/checkpoints/best.pth
```

The provided `configs/config.yaml` points evaluation to the visible test split in `data/test`.

## Results

| Split | IoU | Precision | Recall | F1 |
|------:|----:|---------:|------:|---:|
| Val   | 0.2757 | 0.5344 | 0.3628 | 0.4322 |
| Test  | 0.0015 | 0.0048 | 0.0023 | 0.0031 |

> Note: test metrics are reported on the provided visible test split only.

## Model Weights

Public model weights are available at the link below:

Model weights link: https://drive.google.com/file/d/1sWk8xQi9WciNPbMxyDnBkLhRQJVlndWp/view?usp=sharing

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-net: Convolutional networks for biomedical image segmentation. In International Conference on Medical image computing and computer-assisted intervention (pp. 234-241). Springer, Cham.
- Segmentation Models PyTorch: https://github.com/qubvel/segmentation_models.pytorch
- Albumentations: https://albumentations.ai/