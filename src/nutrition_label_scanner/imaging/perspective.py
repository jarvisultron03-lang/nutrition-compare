from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray


def order_quadrilateral_points(
    points: NDArray[np.number],
) -> NDArray[np.float32]:
    """Order four quadrilateral points as top-left, top-right,
    bottom-right, bottom-left.
    """

    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Expected exactly four points with shape (4, 2).")

    if not np.isfinite(points).all():
        raise ValueError("Quadrilateral points must all be finite.")

    if len(np.unique(points, axis=0)) != 4:
        raise ValueError("Quadrilateral points must be distinct.")

    center = points.mean(axis=0)
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0],
    )
    ordered = points[np.argsort(angles)]

    # Start at the point closest to the top-left corner of the image.
    start_index = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -start_index, axis=0)

    contour = ordered.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise ValueError("The four points must form a convex quadrilateral.")

    return ordered.astype(np.float32)


def perspective_crop(
    image: NDArray[np.uint8],
    quadrilateral: NDArray[np.number],
) -> NDArray[np.uint8]:
    """Transform a quadrilateral region into a rectangular crop."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel image.")

    if image.size == 0:
        raise ValueError("Image must not be empty.")

    if image.dtype != np.uint8:
        raise TypeError("Image must have dtype uint8.")

    image_height, image_width = image.shape[:2]
    points = order_quadrilateral_points(quadrilateral)

    tolerance = max(1.0, min(image_width, image_height) * 0.01)

    if (
        (points[:, 0] < -tolerance).any()
        or (points[:, 0] > image_width - 1 + tolerance).any()
        or (points[:, 1] < -tolerance).any()
        or (points[:, 1] > image_height - 1 + tolerance).any()
    ):
        raise ValueError("Quadrilateral points must lie inside the image.")

    points = np.clip(
        points,
        [0, 0],
        [image_width - 1, image_height - 1],
    )
    points = order_quadrilateral_points(points)

    top_left, top_right, bottom_right, bottom_left = points

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)
    height_right = np.linalg.norm(bottom_right - top_right)
    height_left = np.linalg.norm(bottom_left - top_left)

    output_width = round(max(width_top, width_bottom))
    output_height = round(max(height_left, height_right))

    if output_width < 2 or output_height < 2:
        raise ValueError("Quadrilateral is too small to crop.")

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(points, destination)

    return cast(
        NDArray[np.uint8],
        cv2.warpPerspective(
            image,
            transform,
            (output_width, output_height),
        ),
    )
