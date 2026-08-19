"""
Prediction validation module with confidence score filtering.
Adds confidence thresholds and validation to model outputs (Issue #1).

Provides:
- Confidence score extraction from raw model outputs
- Configurable confidence thresholds for prediction filtering
- Logging and reporting of low-confidence predictions
- Confidence visualization utilities
- Metrics tracking for prediction quality
"""

import numpy as np
import logging
from typing import Tuple, Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class PredictionStats:
    """Statistics for a batch of predictions."""
    total_predictions: int
    high_confidence: int
    low_confidence: int
    rejected_predictions: int
    min_confidence: float
    max_confidence: float
    mean_confidence: float
    median_confidence: float
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'total_predictions': self.total_predictions,
            'high_confidence': self.high_confidence,
            'low_confidence': self.low_confidence,
            'rejected_predictions': self.rejected_predictions,
            'min_confidence': float(self.min_confidence),
            'max_confidence': float(self.max_confidence),
            'mean_confidence': float(self.mean_confidence),
            'median_confidence': float(self.median_confidence),
            'acceptance_rate': 100.0 * self.high_confidence / max(self.total_predictions, 1),
            'timestamp': self.timestamp,
        }


class ConfidenceThresholdValidator:
    """
    Validates predictions against configurable confidence thresholds.

    Filters model outputs based on confidence scores, logs rejected predictions,
    and provides detailed statistics on prediction quality.
    """

    def __init__(self, confidence_threshold: float = 0.80, log_rejected: bool = True):
        """
        Initialize validator.

        Args:
            confidence_threshold: Minimum confidence score (0.0-1.0) to accept prediction.
                                  Default 0.80 (80% confidence)
            log_rejected: Whether to log rejected predictions at WARNING level
        """
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(f'Confidence threshold must be 0.0-1.0, got {confidence_threshold}')

        self.confidence_threshold = confidence_threshold
        self.log_rejected = log_rejected
        self.rejected_count = 0
        self.accepted_count = 0
        self.rejected_predictions: List[Tuple[int, float]] = []

    def set_threshold(self, new_threshold: float):
        """Update confidence threshold."""
        if not 0.0 <= new_threshold <= 1.0:
            raise ValueError(f'Confidence threshold must be 0.0-1.0, got {new_threshold}')
        logger.info(f'Confidence threshold updated: {self.confidence_threshold:.2f} -> {new_threshold:.2f}')
        self.confidence_threshold = new_threshold

    def validate_predictions(self, confidence_scores: np.ndarray,
                           predictions: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter predictions based on confidence thresholds.

        Args:
            confidence_scores: Array of confidence scores (0.0-1.0)
            predictions: Optional array of binary predictions (0/1).
                        If provided, returned filtered in same shape as input.
                        If None, boolean mask is returned indicating which predictions pass.

        Returns:
            Tuple of:
            - Filtered predictions (or boolean mask if predictions=None)
            - Confidence scores for accepted predictions
        """
        if confidence_scores.ndim == 0:
            confidence_scores = confidence_scores.reshape(1)

        valid_mask = confidence_scores >= self.confidence_threshold

        if predictions is not None:
            filtered_predictions = predictions.copy()
            filtered_predictions[~valid_mask] = 0
        else:
            filtered_predictions = valid_mask

        rejected_indices = np.where(~valid_mask)[0]
        self.rejected_count += len(rejected_indices)
        self.accepted_count += np.sum(valid_mask)

        if self.log_rejected and len(rejected_indices) > 0:
            for idx in rejected_indices:
                score = confidence_scores[idx]
                self.rejected_predictions.append((idx, float(score)))
                logger.warning(
                    f'Prediction rejected: index={idx}, confidence={score:.4f} '
                    f'(below threshold {self.confidence_threshold:.2f})'
                )

        return filtered_predictions, confidence_scores[valid_mask]

    def extract_confidence_from_logits(self, raw_logits: np.ndarray) -> np.ndarray:
        """
        Extract confidence scores from raw model logits using sigmoid activation.

        Args:
            raw_logits: Raw model output (unbounded values)

        Returns:
            Confidence scores (0.0-1.0) after sigmoid activation
        """
        return self._sigmoid(raw_logits)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Apply sigmoid activation: 1 / (1 + exp(-x))."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def compute_statistics(self, confidence_scores: np.ndarray) -> PredictionStats:
        """Compute and log prediction quality statistics."""
        total = len(confidence_scores)
        high_conf = np.sum(confidence_scores >= self.confidence_threshold)
        low_conf = total - high_conf

        stats = PredictionStats(
            total_predictions=int(total),
            high_confidence=int(high_conf),
            low_confidence=int(low_conf),
            rejected_predictions=self.rejected_count,
            min_confidence=float(np.min(confidence_scores)) if total > 0 else 0.0,
            max_confidence=float(np.max(confidence_scores)) if total > 0 else 0.0,
            mean_confidence=float(np.mean(confidence_scores)) if total > 0 else 0.0,
            median_confidence=float(np.median(confidence_scores)) if total > 0 else 0.0,
            timestamp=datetime.now().isoformat(),
        )

        logger.info(
            f'Prediction statistics: {high_conf}/{total} passed threshold '
            f'(mean confidence: {stats.mean_confidence:.4f})'
        )

        return stats

    def get_report(self) -> Dict[str, Any]:
        """Get comprehensive validation report."""
        return {
            'confidence_threshold': self.confidence_threshold,
            'accepted_predictions': self.accepted_count,
            'rejected_predictions': self.rejected_count,
            'total_processed': self.accepted_count + self.rejected_count,
            'acceptance_rate': 100.0 * self.accepted_count / max(self.accepted_count + self.rejected_count, 1),
            'rejected_details': self.rejected_predictions[:100],
            'rejection_samples_shown': min(100, len(self.rejected_predictions)),
        }

    def reset(self):
        """Reset counters and history."""
        self.rejected_count = 0
        self.accepted_count = 0
        self.rejected_predictions.clear()
        logger.info('Validator state reset')


class ConfidenceVisualizer:
    """Utilities for visualizing confidence scores."""

    @staticmethod
    def create_confidence_heatmap(confidence_scores: np.ndarray) -> np.ndarray:
        """
        Convert confidence scores to a visual heatmap (RGB).

        High confidence = green, low confidence = red.

        Args:
            confidence_scores: 2D array of confidence scores (0.0-1.0)

        Returns:
            RGB heatmap array (values 0-255)
        """
        if confidence_scores.ndim != 2:
            raise ValueError(f'Expected 2D array, got shape {confidence_scores.shape}')

        heatmap = np.zeros((*confidence_scores.shape, 3), dtype=np.uint8)

        for i in range(confidence_scores.shape[0]):
            for j in range(confidence_scores.shape[1]):
                conf = confidence_scores[i, j]
                red = int(255 * (1.0 - conf))
                green = int(255 * conf)
                heatmap[i, j] = [red, green, 0]

        return heatmap

    @staticmethod
    def threshold_mask_visualization(predictions: np.ndarray,
                                     confidence_scores: np.ndarray,
                                     threshold: float) -> np.ndarray:
        """
        Create visualization showing predictions with threshold applied.

        Green = accepted, red = rejected.

        Args:
            predictions: Binary predictions (0/1)
            confidence_scores: Confidence scores matching predictions
            threshold: Confidence threshold

        Returns:
            RGB visualization array
        """
        if predictions.shape != confidence_scores.shape:
            raise ValueError(f'Shape mismatch: {predictions.shape} vs {confidence_scores.shape}')

        if predictions.ndim != 2:
            raise ValueError(f'Expected 2D arrays, got shape {predictions.shape}')

        viz = np.zeros((*predictions.shape, 3), dtype=np.uint8)
        accepted_mask = confidence_scores >= threshold

        for i in range(predictions.shape[0]):
            for j in range(predictions.shape[1]):
                if predictions[i, j] > 0:
                    if accepted_mask[i, j]:
                        viz[i, j] = [0, 255, 0]
                    else:
                        viz[i, j] = [255, 0, 0]

        return viz


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    example_confidences = np.array([0.95, 0.72, 0.88, 0.65, 0.91, 0.78, 0.83])
    print('\n=== CONFIDENCE VALIDATION EXAMPLE ===\n')
    print(f'Input confidences: {example_confidences}\n')

    validator = ConfidenceThresholdValidator(confidence_threshold=0.80)
    filtered_predictions, accepted_scores = validator.validate_predictions(example_confidences)

    print(f'Threshold: {validator.confidence_threshold}')
    print(f'Filtered mask: {filtered_predictions}')
    print(f'Accepted scores: {accepted_scores}\n')

    stats = validator.compute_statistics(example_confidences)
    print(f'Statistics:\n{stats.to_dict()}\n')

    report = validator.get_report()
    print(f'Report:\n')
    for key, value in report.items():
        if key != 'rejected_details':
            print(f'  {key}: {value}')
