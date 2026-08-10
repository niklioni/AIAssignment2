# Facial Expression Recognition with ResNet50

Transfer learning with a pretrained **ResNet50** to classify facial expressions into six emotion classes, trained on **FER-2013** and evaluated for cross-dataset generalization on **CK+** and **JAFFE**.

## Overview

- **Classes:** `anger`, `fear`, `happy`, `neutral`, `sadness`, `surprise`
- **Backbone:** ResNet50 (ImageNet-pretrained), backbone frozen except for `layer4`, plus a new dropout + linear classifier head
- **Training data:** FER-2013 (stratified 90/10 train/validation split), with data augmentation (flips, rotation, affine, color jitter)
- **Out-of-domain evaluation:** CK+ and JAFFE, using OpenCV Haar-cascade face detection to crop faces (FER-2013 images are already cropped, so detection is skipped there)
- **Training setup:** Adam optimizer, `ReduceLROnPlateau` scheduler, early stopping on validation accuracy
- An **ablation study** compares frozen vs. fine-tuned backbone, with and without augmentation

All of this lives in a single notebook: [`sample.ipynb`](./sample.ipynb).

## Results

Best model (fine-tuned `layer4`, with augmentation), best checkpoint selected by validation accuracy (69.34% at epoch 28, early stopping):

| Test set | Accuracy |
|---|---|
| FER-2013 (in-domain) | ~67.6% |
| CK+ (out-of-domain) | ~75–79% |
| JAFFE (out-of-domain) | ~33–40% |

Accuracy drops noticeably on JAFFE, which is expected: it's a small, stylistically different dataset (Japanese female subjects, studio lighting, posed expressions) compared to the "in-the-wild" FER-2013 training data. Per-class precision/recall/F1 and confusion matrices for all three test sets are computed in the notebook (Section 7).

## Repository structure

```
.
├── sample.ipynb        # main notebook: data loading, training, evaluation, ablation study
├── requirements.txt    # Python dependencies
└── README.md
```

Not tracked in git (see `.gitignore`), but expected at runtime:

```
data/
├── FER/
│   ├── train/<class_name>/*.jpg
│   └── test/<class_name>/*.jpg
├── CK+/
│   ├── train/<class_name>/*.jpg
│   └── test/<class_name>/*.jpg
└── JAFFE/
    ├── train/<class_name>/*.jpg
    └── test/<class_name>/*.jpg
```

Each dataset uses one subfolder per emotion class, containing the corresponding images. `best_model.pth` (the saved best checkpoint) is also produced locally by the training cell and is not tracked in git.

## Setup

Requires Python 3.9+ and (recommended) a CUDA-capable GPU — training also runs on CPU, just much slower.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Dependencies: `torch`, `torchvision`, `opencv-python`, `numpy`, `matplotlib`, `scikit-learn`.

## Usage

1. Download FER-2013, CK+, and JAFFE and arrange them under `./data/` as shown above (each split into `train`/`test` folders with one subfolder per emotion class).
2. Open `sample.ipynb` (e.g. in PyCharm, JupyterLab, or VS Code) and run the cells top to bottom:
   - **Sections 1–2** set up imports and load the datasets.
   - **Section 3–4** build the model and run training (30 epochs max, with early stopping — this is the slow part; a GPU is strongly recommended).
   - **Section 5–8** evaluate the best checkpoint on all three test sets, with classification reports, confusion matrices, and a few example predictions.
   - **Section 9** runs the ablation study (trains 4 additional models from scratch, ~15 epochs each).
3. The best checkpoint is saved to `best_model.pth` in the working directory.

## Notes

- Face detection (Haar cascade) is only applied to CK+ and JAFFE, since FER-2013 images are already tightly cropped to the face.
- The CK+/JAFFE loaders are redefined partway through the notebook to include both their `train` and `test` splits combined (since the model is only trained on FER-2013, both splits serve purely as held-out evaluation data). This means the CK+/JAFFE accuracy printed right after training and the accuracy printed in the "Final Evaluation" section further down are computed on slightly different (differently-sized) sets — see the comment in Section 5.
