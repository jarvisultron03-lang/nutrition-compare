from unittest.mock import Mock

import pytest

from nutrition_label_scanner.ocr import engine as engine_module
from nutrition_label_scanner.ocr.engine import PaddleOCREngine


@pytest.fixture
def mock_paddleocr(monkeypatch):
    mock_instance = Mock()
    mock_class = Mock(return_value=mock_instance)

    monkeypatch.setattr(engine_module, "PaddleOCR", mock_class)
    monkeypatch.setattr(engine_module, "version", lambda _: "3.7.0")

    return mock_class, mock_instance


def test_initializes_paddleocr_with_production_settings(mock_paddleocr):
    mock_class, _ = mock_paddleocr

    ocr_engine = PaddleOCREngine()

    mock_class.assert_called_once_with(
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )

    assert ocr_engine.engine_version == "3.7.0"
    assert ocr_engine.detection_model == "PP-OCRv6_medium_det"
    assert ocr_engine.recognition_model == "PP-OCRv6_medium_rec"


def test_initializes_paddleocr_with_custom_settings(mock_paddleocr):
    mock_class, _ = mock_paddleocr

    ocr_engine = PaddleOCREngine(
        use_doc_orientation_classify=False,
        use_doc_unwarping=True,
        use_textline_orientation=False,
    )

    mock_class.assert_called_once_with(
        use_doc_orientation_classify=False,
        use_doc_unwarping=True,
        use_textline_orientation=False,
    )

    assert ocr_engine.model_settings == {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": True,
        "use_textline_orientation": False,
    }


def test_predict_returns_result_and_orientation_angle(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    image_path = tmp_path / "crop.jpg"
    image_path.touch()

    raw_result = {
        "rec_texts": ["Energy 900 kcal"],
        "doc_preprocessor_res": {"angle": 270},
    }
    mock_instance.predict.return_value = [raw_result]

    ocr_engine = PaddleOCREngine()
    inference = ocr_engine.predict(image_path)

    mock_instance.predict.assert_called_once_with(input=str(image_path))
    assert inference.result is raw_result
    assert inference.document_orientation_angle == 270


def test_predict_handles_zero_orientation_angle(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    image_path = tmp_path / "crop.jpg"
    image_path.touch()

    raw_result = {
        "rec_texts": ["Nutrition"],
        "doc_preprocessor_res": {"angle": 0},
    }
    mock_instance.predict.return_value = [raw_result]

    inference = PaddleOCREngine().predict(image_path)

    assert inference.document_orientation_angle == 0


def test_predict_handles_missing_orientation_metadata(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    image_path = tmp_path / "crop.jpg"
    image_path.touch()

    raw_result = {"rec_texts": ["Nutrition"]}
    mock_instance.predict.return_value = [raw_result]

    inference = PaddleOCREngine().predict(image_path)

    assert inference.document_orientation_angle is None


def test_predict_rejects_missing_image(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    ocr_engine = PaddleOCREngine()

    with pytest.raises(FileNotFoundError, match="OCR input image not found"):
        ocr_engine.predict(tmp_path / "missing.jpg")

    mock_instance.predict.assert_not_called()


def test_predict_rejects_empty_results(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    image_path = tmp_path / "crop.jpg"
    image_path.touch()
    mock_instance.predict.return_value = []

    with pytest.raises(RuntimeError, match="no prediction results"):
        PaddleOCREngine().predict(image_path)


def test_predict_rejects_multiple_results(mock_paddleocr, tmp_path):
    _, mock_instance = mock_paddleocr

    image_path = tmp_path / "crop.jpg"
    image_path.touch()
    mock_instance.predict.return_value = [{}, {}]

    with pytest.raises(RuntimeError, match="received 2"):
        PaddleOCREngine().predict(image_path)
