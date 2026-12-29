from typing import cast

import numpy as np
import pytest

from nutrition_label_scanner.imaging.perspective import (
    order_quadrilateral_points,
    perspective_crop,
)


def test_orders_points_independently_of_input_order():
    points = np.array(
        [
            [120, 125],
            [30, 20],
            [20, 120],
            [130, 25],
        ],
        dtype=np.float32,
    )

    expected = np.array(
        [
            [30, 20],
            [130, 25],
            [120, 125],
            [20, 120],
        ],
        dtype=np.float32,
    )

    ordered = order_quadrilateral_points(points)

    np.testing.assert_allclose(ordered, expected)


def test_rejects_wrong_number_of_points():
    points = np.array(
        [[0, 0], [10, 0], [10, 10]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="exactly four points"):
        order_quadrilateral_points(points)


def test_rejects_duplicate_points():
    points = np.array(
        [[0, 0], [10, 0], [10, 10], [0, 0]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="distinct"):
        order_quadrilateral_points(points)


def test_rejects_non_finite_points():
    points = np.array(
        [[0, 0], [10, 0], [10, 10], [0, np.nan]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="finite"):
        order_quadrilateral_points(points)


def test_rejects_non_convex_quadrilateral():
    points = np.array(
        [[0, 0], [4, 0], [4, 4], [1, 1]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="convex"):
        order_quadrilateral_points(points)


def test_perspective_crop_returns_expected_dimensions():
    image = np.zeros((150, 150, 3), dtype=np.uint8)
    quadrilateral = np.array(
        [[20, 20], [120, 20], [120, 100], [20, 100]],
        dtype=np.float32,
    )

    crop = perspective_crop(image, quadrilateral)

    assert crop.shape == (80, 100, 3)
    assert crop.dtype == np.uint8


def test_perspective_crop_clips_small_boundary_overshoot():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    quadrilateral = np.array(
        [[-1, 10], [80, 10], [80, 80], [-1, 80]],
        dtype=np.float32,
    )

    crop = perspective_crop(image, quadrilateral)

    assert crop.shape == (70, 80, 3)


def test_perspective_crop_rejects_large_boundary_overshoot():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    quadrilateral = np.array(
        [[-10, 10], [80, 10], [80, 80], [-10, 80]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="inside the image"):
        perspective_crop(image, quadrilateral)


def test_perspective_crop_rejects_grayscale_image():
    image = np.zeros((100, 100), dtype=np.uint8)
    quadrilateral = np.array(
        [[10, 10], [80, 10], [80, 80], [10, 80]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="three-channel"):
        perspective_crop(image, quadrilateral)


def test_perspective_crop_rejects_non_uint8_image():
    image = np.zeros((100, 100, 3), dtype=np.uint16)
    quadrilateral = np.array(
        [[10, 10], [80, 10], [80, 80], [10, 80]],
        dtype=np.float32,
    )

    with pytest.raises(TypeError, match="uint8"):
        perspective_crop(
            cast(np.ndarray, image),
            quadrilateral,
        )
