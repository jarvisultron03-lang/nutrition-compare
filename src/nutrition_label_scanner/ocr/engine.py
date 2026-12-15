from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from paddleocr import PaddleOCR


@dataclass(frozen=True)
class OCRInference:
    """Raw OCR output and metadata from one image inference."""

    result: dict[str, Any]
    document_orientation_angle: int | None


class PaddleOCREngine:
    """Reusable PaddleOCR engine for nutrition-label crops."""

    def __init__(self) -> None:
        self._engine = PaddleOCR(
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )

        self.engine_version = version("paddleocr")

        self.detection_model = "PP-OCRv6_medium_det"
        self.recognition_model = "PP-OCRv6_medium_rec"

        self.model_settings = {
            "use_doc_orientation_classify": True,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
        }

    def predict(self, image_path: str | Path) -> OCRInference:
        """Run OCR on one existing image file."""

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"OCR input image not found: {image_path}")

        results = self._engine.predict(input=str(image_path))

        if not results:
            raise RuntimeError("PaddleOCR returned no prediction results.")

        if len(results) != 1:
            raise RuntimeError(
                f"Expected one prediction result, received {len(results)}."
            )

        result = results[0]

        preprocessor_result = result.get("doc_preprocessor_res") or {}
        orientation_angle = preprocessor_result.get("angle")

        if orientation_angle is not None:
            orientation_angle = int(orientation_angle)

        return OCRInference(
            result=result,
            document_orientation_angle=orientation_angle,
        )
