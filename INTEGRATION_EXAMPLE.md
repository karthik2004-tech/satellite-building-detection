# Confidence Score Integration Guide

## Overview
This guide demonstrates how to integrate the `ConfidenceThresholdValidator` into the existing building detection pipeline to filter predictions based on configurable confidence thresholds.

## Quick Start

### Basic Usage
```python
import numpy as np
from prediction_validator import ConfidenceThresholdValidator

# Initialize validator with 80% confidence threshold
validator = ConfidenceThresholdValidator(confidence_threshold=0.80)

# Extract confidence from model logits using sigmoid
raw_logits = model.predict(image)  # Raw model output
confidence_scores = validator.extract_confidence_from_logits(raw_logits)

# Filter predictions
binary_predictions = (raw_logits > 0).astype(int)
filtered_predictions, accepted_scores = validator.validate_predictions(
    confidence_scores, 
    binary_predictions
)

# Get statistics
stats = validator.compute_statistics(confidence_scores)
print(f"Accepted predictions: {stats.high_confidence}/{stats.total_predictions}")
print(f"Mean confidence: {stats.mean_confidence:.4f}")
```

## Integration with Inference Pipeline

### For Single Image Inference
```python
import torch
from prediction_validator import ConfidenceThresholdValidator, ConfidenceVisualizer

# Load model
model = load_model('building_detector_resnet34.pth')
validator = ConfidenceThresholdValidator(confidence_threshold=0.80)

# Inference
with torch.no_grad():
    raw_output = model(image_tensor)  # Shape: (1, 1, H, W)

# Extract and validate
raw_logits = raw_output.squeeze().cpu().numpy()
confidence_scores = validator.extract_confidence_from_logits(raw_logits)

# Filter predictions
binary_mask = (raw_logits > 0).astype(int)
filtered_mask, accepted_scores = validator.validate_predictions(
    confidence_scores, 
    binary_mask
)

# Get statistics
stats = validator.compute_statistics(confidence_scores)
print(stats.to_dict())
```

### For Batch Processing
```python
from prediction_validator import ConfidenceThresholdValidator
import numpy as np

validator = ConfidenceThresholdValidator(confidence_threshold=0.80)

for image_path in image_paths:
    image = load_image(image_path)
    
    # Run inference
    raw_logits = model.predict(image)
    confidence_scores = validator.extract_confidence_from_logits(raw_logits)
    
    # Validate and filter
    predictions = (raw_logits > 0).astype(int)
    filtered_predictions, _ = validator.validate_predictions(
        confidence_scores,
        predictions
    )
    
    # Save filtered result
    save_result(filtered_predictions, image_path)

# Get overall report
report = validator.get_report()
print(f"Overall acceptance rate: {report['acceptance_rate']:.1f}%")
```

## Visualization

### Confidence Heatmap
```python
from prediction_validator import ConfidenceVisualizer
import cv2

# Create heatmap visualization (red=low confidence, green=high confidence)
heatmap = ConfidenceVisualizer.create_confidence_heatmap(confidence_scores)
cv2.imwrite('confidence_heatmap.png', cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
```

### Threshold Application Visualization
```python
# Visualize which predictions pass the threshold
viz = ConfidenceVisualizer.threshold_mask_visualization(
    binary_predictions,
    confidence_scores,
    threshold=0.80
)
# Green = accepted, Red = rejected
cv2.imwrite('threshold_viz.png', cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
```

## Configuration

### Adjustable Thresholds
```python
# Conservative threshold (fewer false positives)
validator_conservative = ConfidenceThresholdValidator(confidence_threshold=0.90)

# Aggressive threshold (fewer false negatives)
validator_aggressive = ConfidenceThresholdValidator(confidence_threshold=0.70)

# Dynamically adjust threshold
validator.set_threshold(0.85)
print(f"Threshold updated to: {validator.confidence_threshold}")
```

## Statistics and Reporting

### Get Detailed Statistics
```python
stats = validator.compute_statistics(confidence_scores)

print(f"Total predictions: {stats.total_predictions}")
print(f"High confidence (>= 0.80): {stats.high_confidence}")
print(f"Low confidence (< 0.80): {stats.low_confidence}")
print(f"Mean confidence: {stats.mean_confidence:.4f}")
print(f"Median confidence: {stats.median_confidence:.4f}")
print(f"Range: {stats.min_confidence:.4f} - {stats.max_confidence:.4f}")
```

### Get Validation Report
```python
report = validator.get_report()

print(f"Confidence threshold: {report['confidence_threshold']}")
print(f"Accepted predictions: {report['accepted_predictions']}")
print(f"Rejected predictions: {report['rejected_predictions']}")
print(f"Acceptance rate: {report['acceptance_rate']:.1f}%")

# View rejected prediction details
for idx, score in report['rejected_details'][:10]:
    print(f"Rejected prediction {idx}: confidence={score:.4f}")
```

## Benefits

1. **Reduced False Positives**: Filters out uncertain predictions
2. **Configurable Thresholds**: Adjust threshold for different use cases
3. **Comprehensive Logging**: Tracks all rejected predictions
4. **Quality Metrics**: Detailed statistics on prediction confidence
5. **Visualization Support**: Visual feedback on prediction quality
6. **Easy Integration**: Drop-in module requiring minimal code changes

## Testing

Run the unit tests to verify the implementation:
```bash
python3 -m unittest test_prediction_validator -v
```

All 20 tests validate:
- Threshold configuration and validation
- Prediction filtering accuracy
- Sigmoid activation correctness
- Statistics computation
- Visualization generation
- Edge cases (extreme values, scalar inputs, shape validation)
