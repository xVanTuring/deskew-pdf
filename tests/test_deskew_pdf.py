"""Test module for deskew-pdf."""

import numpy as np

import deskew_pdf
from deskew_pdf.projection import (
    compute_projection_score,
    deskew,
    find_best_angle,
    horizontal_projection,
    preprocess_image,
    rotate_image,
)


def test_version():
    """Test the version is defined."""
    assert deskew_pdf.__version__ == "0.1.0"


def test_exports():
    """Test main functions are exported."""
    assert callable(deskew_pdf.deskew)
    assert callable(deskew_pdf.deskew_with_min_area_rect)


class TestPreprocessImage:
    """Test image preprocessing."""

    def test_grayscale_input(self):
        """Test with grayscale input."""
        gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = preprocess_image(gray)
        assert result.shape == (100, 100)
        assert result.dtype == np.uint8
        assert set(np.unique(result)).issubset({0, 255})

    def test_bgr_input(self):
        """Test with BGR color input."""
        bgr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_image(bgr)
        assert result.shape == (100, 100)
        assert result.dtype == np.uint8


class TestHorizontalProjection:
    """Test horizontal projection calculation."""

    def test_empty_image(self):
        """Test with empty image."""
        binary = np.zeros((10, 10), dtype=np.uint8)
        projection = horizontal_projection(binary)
        assert len(projection) == 10
        assert np.all(projection == 0)

    def test_full_image(self):
        """Test with full white image."""
        binary = np.ones((10, 20), dtype=np.uint8) * 255
        projection = horizontal_projection(binary)
        assert len(projection) == 10
        assert np.all(projection == 20 * 255)


class TestComputeProjectionScore:
    """Test projection score computation."""

    def test_different_angles(self):
        """Test that different angles give different scores."""
        # Create a simple image with horizontal lines
        binary = np.zeros((100, 100), dtype=np.uint8)
        binary[20:25, :] = 255
        binary[50:55, :] = 255
        binary[80:85, :] = 255

        score_0 = compute_projection_score(binary, 0)
        score_45 = compute_projection_score(binary, 45)

        # 0 degrees should have higher variance (aligned with lines)
        assert score_0 > score_45


class TestFindBestAngle:
    """Test angle finding."""

    def test_find_horizontal_lines(self):
        """Test finding angle for horizontal lines."""
        # Create image with slight rotation
        binary = np.zeros((100, 100), dtype=np.uint8)
        binary[20:25, :] = 255
        binary[50:55, :] = 255

        angle = find_best_angle(binary, angle_range=(-5, 5), angle_step=1)

        # Should find angle close to 0
        assert abs(angle) < 2


class TestRotateImage:
    """Test image rotation."""

    def test_rotate_0_degrees(self):
        """Test 0 degree rotation."""
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        rotated = rotate_image(image, 0)
        # Size should stay similar (might expand due to bounds)
        assert rotated.shape[0] >= 100
        assert rotated.shape[1] >= 100

    def test_rotate_90_degrees(self):
        """Test 90 degree rotation."""
        image = np.random.randint(0, 255, (100, 50, 3), dtype=np.uint8)
        rotated = rotate_image(image, 90)
        # Aspect ratio should swap
        assert rotated.shape[0] >= 50
        assert rotated.shape[1] >= 100


class TestDeskew:
    """Test main deskew function."""

    def test_deskew_horizontal(self):
        """Test deskew with already horizontal lines."""
        # Create image with horizontal lines
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image[20:25, :, :] = 0
        image[50:55, :, :] = 0

        rotated, angle = deskew(image, angle_range=(-5, 5), angle_step=1)

        assert abs(angle) < 3
        assert rotated.shape[0] > 0
        assert rotated.shape[1] > 0
