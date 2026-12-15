from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results

from nutrition_label_scanner.imaging.perspective import (
    order_quadrilateral_points,
)


@dataclass(frozen=True)
class Detection:
    """One oriented bounding-box detection."""

    confidence: float
    class_id: int
    class_name: str
    quadrilateral: NDArray[np.float32]


class YOLOOBBDetector:
    """Detect nutrition-label regions using a YOLO OBB model."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        device: int | str = 0,
    ) -> None:
        weights_path = Path(weights_path)

        if not weights_path.is_file():
            raise FileNotFoundError(f"YOLO weights file not found: {weights_path}")

        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        if image_size <= 0:
            raise ValueError("Image size must be positive.")

        self._model = YOLO(str(weights_path))
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.device = device

        self._class_names = self._model.names

        if isinstance(self._class_names, dict):
            class_items = self._class_names.items()
        else:
            class_items = enumerate(self._class_names)

        nutrition_label_class_ids = [
            class_id
            for class_id, class_name in class_items
            if class_name == "nutrition_label"
        ]

        if not nutrition_label_class_ids:
            raise ValueError("YOLO model does not contain the 'nutrition_label' class.")

        if len(nutrition_label_class_ids) > 1:
            raise ValueError(
                "YOLO model contains multiple 'nutrition_label' class IDs."
            )

        self._nutrition_label_class_id = nutrition_label_class_ids[0]

    def predict(self, image_path: str | Path) -> list[Detection]:
        """Return all nutrition-label detections for one image."""

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Detection input image not found: {image_path}")

        raw_results = self._model.predict(
            source=str(image_path),
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
            stream=False,
        )

        results = list(raw_results)

        if len(results) != 1:
            raise RuntimeError(
                f"Expected one prediction result, received {len(results)}."
            )

        result = results[0]

        if not isinstance(result, Results):
            raise TypeError(
                "YOLO returned an unexpected prediction result type: "
                f"{type(result).__name__}."
            )

        obb = result.obb

        if obb is None or len(obb) == 0:
            return []

        corner_points = np.asarray(obb.xyxyxyxy, dtype=np.float32)
        confidences = np.asarray(obb.conf, dtype=np.float32)
        class_ids = np.asarray(obb.cls, dtype=np.int64)

        detections = []

        for points, confidence, class_id in zip(
            corner_points,
            confidences,
            class_ids,
            strict=True,
        ):
            if not 0 <= class_id < len(self._class_names):
                raise RuntimeError(f"YOLO returned an unknown class ID: {class_id}.")

            if class_id != self._nutrition_label_class_id:
                continue

            class_name = "nutrition_label"
            quadrilateral = np.asarray(points, dtype=np.float32)

            if quadrilateral.shape != (4, 2):
                raise RuntimeError("YOLO returned an invalid OBB quadrilateral.")

            if not np.isfinite(quadrilateral).all():
                raise RuntimeError("YOLO returned non-finite OBB coordinates.")

            quadrilateral = order_quadrilateral_points(quadrilateral)

            detections.append(
                Detection(
                    confidence=float(confidence),
                    class_id=class_id,
                    class_name=class_name,
                    quadrilateral=quadrilateral,
                )
            )

        return detections
