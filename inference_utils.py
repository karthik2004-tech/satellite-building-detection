"""
Inference utilities with robust error handling
Adds error recovery to image processing pipelines (Issue #5)

Provides:
- Safe image loading with validation
- Batch processing with skip-on-error logic
- Comprehensive error reporting
- Retry mechanism for transient failures
"""

import os
import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict, Any
import time

logger = logging.getLogger(__name__)


class ImageLoader:
    """
    Robust image loader with error handling and retry logic.

    Handles corrupted images gracefully without crashing the pipeline.
    """

    def __init__(self, max_retries: int = 3, retry_delay: float = 0.5):
        """
        Initialize image loader.

        Args:
            max_retries: Number of times to retry loading a corrupted image
            retry_delay: Delay in seconds between retries
        """
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.failed_loads: List[Tuple[str, str]] = []
        self.successful_loads = 0

    def load_image(self, path: str, require_rgb: bool = True) -> Optional[np.ndarray]:
        """
        Load image with retry logic and error handling.

        Args:
            path: Path to image file
            require_rgb: If True, convert BGR to RGB

        Returns:
            Image array or None if loading fails
        """
        for attempt in range(self.max_retries):
            try:
                if not os.path.exists(path):
                    self._log_error(path, f'File not found')
                    return None

                # Try to load image
                image = cv2.imread(path)

                if image is None:
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        self._log_error(path, 'Image file is corrupted or unreadable')
                        return None

                # Validate image
                if len(image.shape) != 3 or image.shape[2] != 3:
                    self._log_error(path, f'Invalid shape: {image.shape}')
                    return None

                # Convert to RGB if requested
                if require_rgb:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Enforce uint8 (some satellite images may be uint16)
                if image.dtype != np.uint8:
                    image = (image / image.max() * 255).astype(np.uint8)

                self.successful_loads += 1
                return image

            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.debug(f'Retry {attempt + 1}/{self.max_retries} for {path}: {e}')
                    time.sleep(self.retry_delay)
                else:
                    self._log_error(path, f'Exception: {str(e)}')
                    return None

        return None

    def _log_error(self, path: str, reason: str):
        """Log a failed image load."""
        filename = os.path.basename(path)
        self.failed_loads.append((filename, reason))
        logger.warning(f'Failed to load {filename}: {reason}')

    def get_report(self) -> Dict[str, Any]:
        """Get loading error report."""
        total = self.successful_loads + len(self.failed_loads)
        return {
            'successful': self.successful_loads,
            'failed': len(self.failed_loads),
            'total': total,
            'success_rate': 100 * self.successful_loads / max(total, 1),
            'failed_files': self.failed_loads,
        }


class BatchProcessor:
    """
    Process batch of images with error recovery.

    Skips corrupted images and provides summary of processing results.
    """

    def __init__(self):
        self.loader = ImageLoader()
        self.processed = 0
        self.skipped = 0
        self.errors: List[Tuple[str, str]] = []

    def process_batch(self, image_paths: List[str],
                     processor_fn=None) -> Tuple[List[np.ndarray], List[str]]:
        """
        Process batch of images, skipping corrupted ones.

        Args:
            image_paths: List of paths to images
            processor_fn: Optional function to apply to each loaded image

        Returns:
            Tuple of (processed images list, processed paths list)
        """
        results = []
        valid_paths = []

        for path in image_paths:
            try:
                # Load image with error handling
                image = self.loader.load_image(path)

                if image is None:
                    self.skipped += 1
                    self.errors.append((os.path.basename(path), 'Failed to load'))
                    continue

                # Apply processor if provided
                if processor_fn:
                    try:
                        image = processor_fn(image)
                    except Exception as e:
                        logger.warning(f'Failed to process {path}: {e}')
                        self.skipped += 1
                        self.errors.append((os.path.basename(path), f'Processing error: {e}'))
                        continue

                results.append(image)
                valid_paths.append(path)
                self.processed += 1

            except Exception as e:
                logger.error(f'Unexpected error processing {path}: {e}')
                self.skipped += 1
                self.errors.append((os.path.basename(path), f'Unexpected: {e}'))

        return results, valid_paths

    def get_summary(self) -> Dict[str, Any]:
        """Get processing summary report."""
        total = self.processed + self.skipped
        return {
            'processed': self.processed,
            'skipped': self.skipped,
            'total': total,
            'success_rate': 100 * self.processed / max(total, 1),
            'errors': self.errors,
            'loader_report': self.loader.get_report(),
        }

    def print_summary(self):
        """Print formatted summary report."""
        summary = self.get_summary()
        print('\n' + '=' * 60)
        print('BATCH PROCESSING SUMMARY')
        print('=' * 60)
        print(f'✅ Processed: {summary["processed"]:4d} images')
        print(f'❌ Skipped:   {summary["skipped"]:4d} images')
        print(f'📊 Total:     {summary["total"]:4d} images')
        print(f'📈 Success rate: {summary["success_rate"]:.1f}%')

        if summary['errors']:
            print(f'\n❌ Errors ({len(summary["errors"])}):')
            for filename, reason in summary['errors'][:10]:
                print(f'   - {filename:30s} → {reason}')
            if len(summary['errors']) > 10:
                print(f'   ... and {len(summary["errors"]) - 10} more errors')
        print('=' * 60 + '\n')


if __name__ == '__main__':
    # Example usage
    import sys
    if len(sys.argv) > 1:
        image_dir = sys.argv[1]
        if os.path.isdir(image_dir):
            image_paths = [os.path.join(image_dir, f)
                          for f in os.listdir(image_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif'))]

            processor = BatchProcessor()
            results, valid_paths = processor.process_batch(image_paths)
            processor.print_summary()
