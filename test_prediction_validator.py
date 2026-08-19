"""
Unit tests for prediction_validator module.

Tests confidence filtering, statistics computation, and visualization.
"""

import unittest
import numpy as np
import logging
from prediction_validator import (
    ConfidenceThresholdValidator,
    ConfidenceVisualizer,
    PredictionStats,
)

logging.basicConfig(level=logging.WARNING)


class TestConfidenceThresholdValidator(unittest.TestCase):
    """Test confidence threshold validation."""

    def setUp(self):
        """Initialize test validator."""
        self.validator = ConfidenceThresholdValidator(confidence_threshold=0.80)

    def test_initialization_valid_threshold(self):
        """Test validator initialization with valid threshold."""
        validator = ConfidenceThresholdValidator(confidence_threshold=0.75)
        self.assertEqual(validator.confidence_threshold, 0.75)

    def test_initialization_invalid_threshold_too_high(self):
        """Test that threshold > 1.0 raises ValueError."""
        with self.assertRaises(ValueError):
            ConfidenceThresholdValidator(confidence_threshold=1.5)

    def test_initialization_invalid_threshold_negative(self):
        """Test that threshold < 0.0 raises ValueError."""
        with self.assertRaises(ValueError):
            ConfidenceThresholdValidator(confidence_threshold=-0.1)

    def test_set_threshold_valid(self):
        """Test setting a valid threshold."""
        self.validator.set_threshold(0.90)
        self.assertEqual(self.validator.confidence_threshold, 0.90)

    def test_set_threshold_invalid(self):
        """Test that invalid threshold raises ValueError."""
        with self.assertRaises(ValueError):
            self.validator.set_threshold(1.5)

    def test_validate_predictions_filtering(self):
        """Test prediction filtering with confidence scores."""
        confidences = np.array([0.95, 0.72, 0.88, 0.65, 0.91])
        predictions = np.array([1, 1, 1, 1, 1])

        filtered, accepted_scores = self.validator.validate_predictions(
            confidences, predictions
        )

        expected_mask = np.array([True, False, True, False, True])
        expected_predictions = np.array([1, 0, 1, 0, 1])

        np.testing.assert_array_equal(filtered, expected_predictions)
        np.testing.assert_array_almost_equal(accepted_scores, [0.95, 0.88, 0.91])

    def test_validate_predictions_no_input_predictions(self):
        """Test validation returning boolean mask when predictions=None."""
        confidences = np.array([0.95, 0.72, 0.88, 0.65, 0.91])

        mask, accepted_scores = self.validator.validate_predictions(confidences)

        expected_mask = np.array([True, False, True, False, True])
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_almost_equal(accepted_scores, [0.95, 0.88, 0.91])

    def test_sigmoid_activation(self):
        """Test sigmoid activation for logit conversion."""
        logits = np.array([0.0, 2.0, -2.0, 5.0, -5.0])
        confidences = self.validator.extract_confidence_from_logits(logits)

        self.assertAlmostEqual(confidences[0], 0.5, places=4)
        self.assertTrue(0.87 < confidences[1] < 0.90)
        self.assertTrue(0.11 < confidences[2] < 0.13)
        self.assertTrue(confidences[3] > 0.99)
        self.assertTrue(confidences[4] < 0.01)

    def test_sigmoid_extreme_values(self):
        """Test sigmoid handles extreme logit values."""
        extreme_logits = np.array([-1000, 1000, -500, 500])
        confidences = self.validator.extract_confidence_from_logits(extreme_logits)

        self.assertTrue(np.all(confidences >= 0.0))
        self.assertTrue(np.all(confidences <= 1.0))
        self.assertTrue(confidences[0] < 0.01)
        self.assertTrue(confidences[1] > 0.99)

    def test_compute_statistics(self):
        """Test statistics computation."""
        confidences = np.array([0.95, 0.72, 0.88, 0.65, 0.91, 0.78, 0.83])

        stats = self.validator.compute_statistics(confidences)

        self.assertEqual(stats.total_predictions, 7)
        self.assertEqual(stats.high_confidence, 4)
        self.assertEqual(stats.low_confidence, 3)
        self.assertAlmostEqual(stats.min_confidence, 0.65, places=4)
        self.assertAlmostEqual(stats.max_confidence, 0.95, places=4)
        self.assertAlmostEqual(stats.mean_confidence, np.mean(confidences), places=4)
        self.assertAlmostEqual(stats.median_confidence, np.median(confidences), places=4)

    def test_get_report(self):
        """Test report generation."""
        confidences = np.array([0.95, 0.72])
        self.validator.validate_predictions(confidences)

        report = self.validator.get_report()

        self.assertEqual(report['confidence_threshold'], 0.80)
        self.assertEqual(report['accepted_predictions'], 1)
        self.assertEqual(report['rejected_predictions'], 1)
        self.assertEqual(report['total_processed'], 2)

    def test_reset(self):
        """Test validator state reset."""
        confidences = np.array([0.95, 0.72])
        self.validator.validate_predictions(confidences)

        self.assertGreater(self.validator.accepted_count, 0)

        self.validator.reset()

        self.assertEqual(self.validator.accepted_count, 0)
        self.assertEqual(self.validator.rejected_count, 0)
        self.assertEqual(len(self.validator.rejected_predictions), 0)

    def test_scalar_input(self):
        """Test handling scalar confidence input."""
        confidences = np.array(0.85)
        filtered, accepted = self.validator.validate_predictions(confidences)

        self.assertTrue(filtered)
        np.testing.assert_array_almost_equal(accepted, [0.85])


class TestConfidenceVisualizer(unittest.TestCase):
    """Test confidence visualization utilities."""

    def test_create_confidence_heatmap(self):
        """Test heatmap generation."""
        confidences = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.5]])

        heatmap = ConfidenceVisualizer.create_confidence_heatmap(confidences)

        self.assertEqual(heatmap.shape, (2, 3, 3))
        self.assertEqual(heatmap.dtype, np.uint8)

        np.testing.assert_array_equal(heatmap[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(heatmap[0, 2], [0, 255, 0])

    def test_heatmap_invalid_input_shape(self):
        """Test that 3D input raises ValueError."""
        confidences = np.random.rand(2, 3, 4)

        with self.assertRaises(ValueError):
            ConfidenceVisualizer.create_confidence_heatmap(confidences)

    def test_threshold_mask_visualization(self):
        """Test threshold mask visualization."""
        predictions = np.array([[1, 0, 1], [1, 1, 0]])
        confidences = np.array([[0.95, 0.72, 0.88], [0.65, 0.91, 0.78]])
        threshold = 0.80

        viz = ConfidenceVisualizer.threshold_mask_visualization(
            predictions, confidences, threshold
        )

        self.assertEqual(viz.shape, (2, 3, 3))
        self.assertEqual(viz.dtype, np.uint8)

        np.testing.assert_array_equal(viz[0, 0], [0, 255, 0])
        np.testing.assert_array_equal(viz[0, 1], [0, 0, 0])
        np.testing.assert_array_equal(viz[0, 2], [0, 255, 0])
        np.testing.assert_array_equal(viz[1, 0], [255, 0, 0])
        np.testing.assert_array_equal(viz[1, 1], [0, 255, 0])
        np.testing.assert_array_equal(viz[1, 2], [0, 0, 0])

    def test_visualization_shape_mismatch(self):
        """Test that mismatched shapes raise ValueError."""
        predictions = np.ones((2, 3))
        confidences = np.ones((3, 4))

        with self.assertRaises(ValueError):
            ConfidenceVisualizer.threshold_mask_visualization(
                predictions, confidences, 0.80
            )

    def test_visualization_invalid_dimensions(self):
        """Test that 1D arrays raise ValueError."""
        predictions = np.array([1, 0, 1])
        confidences = np.array([0.95, 0.72, 0.88])

        with self.assertRaises(ValueError):
            ConfidenceVisualizer.threshold_mask_visualization(
                predictions, confidences, 0.80
            )


class TestPredictionStats(unittest.TestCase):
    """Test PredictionStats dataclass."""

    def test_stats_creation(self):
        """Test creating statistics object."""
        stats = PredictionStats(
            total_predictions=100,
            high_confidence=85,
            low_confidence=15,
            rejected_predictions=5,
            min_confidence=0.65,
            max_confidence=0.98,
            mean_confidence=0.82,
            median_confidence=0.84,
            timestamp='2024-01-01T00:00:00',
        )

        self.assertEqual(stats.total_predictions, 100)
        self.assertEqual(stats.high_confidence, 85)

    def test_stats_to_dict(self):
        """Test converting stats to dictionary."""
        stats = PredictionStats(
            total_predictions=100,
            high_confidence=80,
            low_confidence=20,
            rejected_predictions=5,
            min_confidence=0.65,
            max_confidence=0.98,
            mean_confidence=0.82,
            median_confidence=0.84,
            timestamp='2024-01-01T00:00:00',
        )

        stats_dict = stats.to_dict()

        self.assertEqual(stats_dict['total_predictions'], 100)
        self.assertEqual(stats_dict['acceptance_rate'], 80.0)
        self.assertIn('timestamp', stats_dict)


if __name__ == '__main__':
    unittest.main()
