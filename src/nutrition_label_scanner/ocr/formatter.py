import math

import numpy as np


def build_ocr_input(
    ocr_result,
    *,
    image_id,
    crop_width,
    crop_height,
    orientation_transform,
    detection_model,
    recognition_model,
    engine_version,
    model_settings,
    document_orientation_angle=None,
):
    """
    Convert a PaddleOCR result into the standardized OCR-to-LLM
    input contract (version 1.0.0).

    Validates OCR data and document metadata.
    Does not modify the original PaddleOCR result.
    """

    # 1. Validate document metadata

    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a non-empty string.")

    if (
        not isinstance(crop_width, int)
        or isinstance(crop_width, bool)
        or crop_width <= 0
    ):
        raise ValueError("crop_width must be a positive integer.")

    if (
        not isinstance(crop_height, int)
        or isinstance(crop_height, bool)
        or crop_height <= 0
    ):
        raise ValueError("crop_height must be a positive integer.")

    if not isinstance(orientation_transform, str):
        raise TypeError("orientation_transform must be a string.")

    if document_orientation_angle is not None and (
        not isinstance(document_orientation_angle, int)
        or isinstance(document_orientation_angle, bool)
        or document_orientation_angle not in (0, 90, 180, 270)
    ):
        raise ValueError("document_orientation_angle must be None, 0, 90, 180, or 270.")

    if not isinstance(model_settings, dict):
        raise TypeError("model_settings must be a dictionary.")

    metadata_strings = {
        "detection_model": detection_model,
        "recognition_model": recognition_model,
        "engine_version": engine_version,
    }

    for field, value in metadata_strings.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")

    # 2. Validate required PaddleOCR fields

    if not isinstance(ocr_result, dict):
        raise TypeError("ocr_result must be a dictionary.")

    required_fields = ("rec_texts", "rec_scores", "rec_boxes")
    missing_fields = [field for field in required_fields if field not in ocr_result]

    if missing_fields:
        raise KeyError(f"Missing required PaddleOCR fields: {missing_fields}")

    texts = list(ocr_result["rec_texts"])
    scores = np.asarray(ocr_result["rec_scores"])
    boxes = np.asarray(ocr_result["rec_boxes"])

    polygons = ocr_result.get("rec_polys")
    if polygons is not None:
        polygons = np.asarray(polygons)

    # 3. Validate detection-array consistency

    detection_count = len(texts)

    if scores.ndim != 1 or len(scores) != detection_count:
        raise ValueError("Mismatch between rec_texts and rec_scores.")

    if boxes.shape != (detection_count, 4):
        raise ValueError(
            f"rec_boxes must have shape ({detection_count}, 4), got {boxes.shape}."
        )

    if polygons is not None and polygons.shape != (detection_count, 4, 2):
        raise ValueError(
            f"rec_polys must have shape ({detection_count}, 4, 2), "
            f"got {polygons.shape}."
        )

    # 4. Convert detections into standard Python dictionaries

    detections = []

    for index in range(detection_count):
        text = texts[index]

        if not isinstance(text, str):
            raise TypeError(f"Detection {index}: text must be a string.")

        confidence = float(scores[index])

        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"Detection {index}: invalid confidence {confidence}.")

        x_min, y_min, x_max, y_max = boxes[index].tolist()
        bbox_values = [x_min, y_min, x_max, y_max]

        if not all(math.isfinite(float(value)) for value in bbox_values):
            raise ValueError(
                f"Detection {index}: bounding box contains non-finite coordinates."
            )

        if x_min > x_max or y_min > y_max:
            raise ValueError(f"Detection {index}: invalid bounding box ordering.")

        if x_min < 0 or y_min < 0 or x_max > crop_width or y_max > crop_height:
            raise ValueError(
                f"Detection {index}: bounding box exceeds "
                f"crop dimensions ({crop_width} x {crop_height})."
            )

        detection = {
            "detection_id": index,
            "text": text,
            "confidence": confidence,
            "bbox": {
                "x_min": int(x_min),
                "y_min": int(y_min),
                "x_max": int(x_max),
                "y_max": int(y_max),
            },
        }

        # 5. Validate and include optional polygon

        if polygons is not None:
            polygon = polygons[index].tolist()

            polygon_coordinates = [
                coordinate for point in polygon for coordinate in point
            ]

            if not all(
                math.isfinite(float(coordinate)) for coordinate in polygon_coordinates
            ):
                raise ValueError(
                    f"Detection {index}: polygon contains non-finite coordinates."
                )

            for x, y in polygon:
                if x < 0 or y < 0 or x > crop_width or y > crop_height:
                    raise ValueError(
                        f"Detection {index}: polygon exceeds crop dimensions."
                    )

            detection["polygon"] = [[int(x), int(y)] for x, y in polygon]

        detections.append(detection)

    # 6. Construct standardized OCR input contract

    return {
        "contract_version": "1.0.0",
        "document": {
            "image_id": image_id,
            "crop_dimensions": {
                "width": crop_width,
                "height": crop_height,
            },
            "coordinate_system": "crop_pixel_coordinates",
            "orientation_transform": orientation_transform,
            "document_orientation_angle": document_orientation_angle,
        },
        "ocr": {
            "engine": "PaddleOCR",
            "engine_version": engine_version,
            "detection_model": detection_model,
            "recognition_model": recognition_model,
            "model_settings": model_settings,
            "detections": detections,
        },
    }
