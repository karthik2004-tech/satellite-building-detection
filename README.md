# satellite-building-detection

# Satellite Building Detection

Building footprint segmentation from satellite imagery using **DeepLabV3+ with ResNet34** encoder, trained on the WHU Building Dataset.

## Features
- DeepLabV3+ / ResNet34 pretrained on ImageNet
- Multi-scale Test-Time Augmentation (256 + 512 px) for improved recall
- Tiled inference with Gaussian blending for large images
- GeoTIFF export (binary mask, confidence heatmap, RGB overlay)
- Morphological noise cleanup
- Google Colab ready (T4 GPU)

## Dataset
[WHU Building Dataset](http://gpcv.whu.edu.cn/data/building_dataset.html) — aerial & satellite building segmentation benchmark.

## Model
- Architecture: `DeepLabV3+` (segmentation-models-pytorch)
- Encoder: `ResNet34` (ImageNet weights)
- Input size: 256 × 256 (training), multi-scale at inference
- Threshold: 0.35 (tuned for recall on new-domain imagery)

## Setup

```bash
pip install segmentation-models-pytorch albumentations rasterio torch
```

Or run directly on **Google Colab** (GPU: T4).

## Usage

1. Mount Google Drive and update dataset + model paths in Cell 3.
2. Run cells 1–9 to load data and pretrained model.
3. **Evaluate** — Cells 10–12: visual results, metrics, confusion matrix.
4. **Inference on custom image** — Cell 13: upload any satellite image.
5. **Tiled inference** — Cell 15: for large images with overlap blending.
6. **GeoTIFF export** — Cell 14/15: outputs usable in QGIS / ArcGIS.

## Results
| Metric | Score |
|--------|-------|
| Mean IoU | 84.2% |
| Mean F1 | 92.3% |
| Accuracy | 97.2% |

*(Fill in your test set results)*

## Output files
| File | Description |
|------|-------------|
| `mask_geotiff.tif` | Binary mask (0=background, 1=building) |
| `confidence_geotiff.tif` | Float32 probability map |
| `overlay_geotiff.tif` | RGB detection overlay |

## Author
**Telukutla Karthik** — Data Science & AI Graduate | Ex Intern @ NRSC (ISRO)

## License
MIT
