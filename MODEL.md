# MODEL.md — Satellite Building Footprint Detection

## Overview
Binary semantic segmentation model that detects building footprints in satellite imagery. Built on the WHU Building Dataset, used for tiled inference and GeoTIFF export on new satellite images.

## Architecture
- Framework: PyTorch, via `segmentation_models_pytorch` (`smp`)
- Model: `smp.DeepLabV3Plus`
- Encoder: `resnet34`, initialized with `encoder_weights='imagenet'`
- Input: 3-channel RGB
- Output: 1 class (building vs. background), `activation=None` — model returns raw logits; `sigmoid()` is applied externally at inference time
- Parameter count is printed at load time (Cell 8) and varies slightly by `segmentation-models-pytorch` version — not hardcoded here

## Data
- Dataset: WHU Building Dataset
- Directory layout expected: `<DATA_PATH>/{train,val,test}/{Image,Mask}/`
- Masks are binarized with a fixed threshold: `mask > 127` → `{0,1}`
- One file is explicitly excluded from training: `train_3103.png` (`SKIP_FILES`)
- Data path used in this notebook: `/content/drive/MyDrive/WHU_Building_Dataset/WHU`

## Preprocessing / Augmentation
- Image size: 256×256 (`IMG_SIZE`)
- Batch size: 8 (`BATCH_SIZE`)
- Train-time augmentation (Albumentations): `HorizontalFlip(0.5)`, `VerticalFlip(0.5)`, `RandomRotate90(0.5)`, `RandomBrightnessContrast(0.3)`, `GaussNoise(0.2)`
- Normalization (all splits + inference): ImageNet stats — mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`
- Val/test/inference transform: resize + normalize only, no augmentation

## Training
This notebook **loads a pre-trained checkpoint** (`building_detector_resnet34.pth`) — it does not contain the training loop. Optimizer, loss function, learning rate, LR schedule, and epoch count are not present in this file and need to be pulled from whichever notebook originally trained the model.
- Platform used for this pipeline: Google Colab, GPU: T4
- Mixed precision (`torch.amp.autocast`) is used at inference time when CUDA is available

## Checkpoint Loading
- Expected file: `building_detector_resnet34.pth`, loaded from Google Drive
- Loader (Cell 9) handles three formats defensively:
  - a raw `state_dict`
  - a wrapped dict with the state under `model_state_dict`, `state_dict`, or `model`
  - a `DataParallel`-saved checkpoint (strips the `module.` prefix)
- Uses `weights_only=False` explicitly (PyTorch 2.x)

## Evaluation
- Pixel-wise IoU and F1/Dice, computed on the test set at a fixed decision threshold of **0.5** (Cell 11)
- Confusion matrix (TP/FP/FN/TN) with accuracy, precision, recall, F1 (Cell 12), also at threshold 0.5
- Numeric results (mean IoU, mean F1, accuracy, etc.) are computed at runtime and printed/plotted — not hardcoded in the notebook, so they aren't reproduced here. Paste the latest run's output into this section once available.

## Inference

### Single image (Cell 13)
- Multi-scale test-time augmentation: runs at **256px and 512px**, each with all 4 combinations of horizontal/vertical flip (8 forward passes total), averaged
- Decision threshold: **0.35** — intentionally lower than the 0.5 used in evaluation, to improve recall on new satellite imagery the model wasn't trained on
- Post-processing: morphological opening (3×3 ellipse kernel) + connected-component filtering, dropping blobs smaller than `MIN_AREA = 20` px
- Enforces `uint8` input (guards against uint16 satellite images breaking normalization)

### Tiled inference for large images (Cell 15)
- Tile size 512px, overlap 128px, same multi-scale (256/512) approach as single-image inference
- Gaussian-weighted blending across tile boundaries to avoid seam artifacts
- `MIN_AREA = 30` px for the connected-component cleanup pass
- Produces: binary mask PNG, overlay PNG, and a GeoTIFF, plus a combined summary figure

## GeoTIFF Export (Cells 14/15/16)
- Exports the binary mask (uint8), confidence heatmap (float32), and RGB detection overlay (uint8) as GeoTIFFs
- **No `nodata` value is set** on the binary mask — an earlier version used `nodata=255`, which caused GIS tools (QGIS/ArcGIS) to render the file as blank, since actual mask values are only 0/1 and never touch the nodata value
- If no source GeoTIFF is supplied for CRS/transform, defaults to `EPSG:4326` with a 1:1 pixel-coordinate transform — i.e., not real-world georeferenced unless a source raster is provided

## Known Limitations / Open Items
- Training procedure (optimizer, LR, schedule, loss, epochs) is undocumented here — lives in a separate training notebook not included in this file
- Inference threshold (0.35) is a hardcoded global, not a function parameter
- No caching layer for tiled inference — tiles are recomputed from scratch on every run
- No automated tests for the preprocessing pipeline
- No batch-mode error handling — this notebook processes one image at a time; a corrupted/unreadable image raises immediately rather than being logged and skipped

## How to Retrain
Not covered by this notebook, which is inference/evaluation-only against a pre-trained checkpoint. If you have the original training notebook, its optimizer/loss/scheduler/epoch cells should be merged into this section.
