from unittest.mock import Mock

from fastapi.testclient import TestClient

from nutrition_label_scanner.api.app import create_app
from nutrition_label_scanner.config.settings import Settings


def _payload():
    return {
        "product_name": "Oat Biscuits",
        "brand": "Target Brand",
        "product_country": "India",
        "countries": ["GB", "FR"],
        "extraction": {
            "nutrients": [
                {
                    "original_name": "Fat",
                    "normalized_name": "fat",
                    "value": 5.0,
                    "unit": "g",
                    "basis": {"type": "per_100g"},
                    "status": "extracted",
                }
            ]
        },
    }


def test_comparison_endpoint_is_disabled_by_default(tmp_path):
    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(),
        ocr_factory=Mock(),
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/compare", json=_payload())
    assert response.status_code == 503


def test_comparison_endpoint_searches_and_returns_ranked_alternatives(tmp_path):
    app = create_app(
        Settings(
            _env_file=None,
            artifacts_dir=tmp_path,
            open_food_facts_enabled=True,
        ),
        detector_factory=Mock(),
        ocr_factory=Mock(),
    )
    fake_client = Mock()
    fake_client.search.return_value = [
        {
            "code": "123",
            "product_name": "Oat Biscuits",
            "brands": "Target Brand",
            "countries": "United Kingdom",
            "image_front_url": None,
            "nutriments": {"fat_100g": 4.0},
        }
    ]
    with TestClient(app) as client:
        app.state.open_food_facts_client = fake_client
        response = client.post("/api/v1/compare", json=_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["result_count"] == 1
    assert body["alternatives"][0]["match_type"] == "exact_match"
    assert (
        body["alternatives"][0]["nutrient_comparison"]["fat"]["absolute_difference"]
        == -1.0
    )
    fake_client.search.assert_called_once_with(
        "Oat Biscuits",
        ["GB", "FR"],
        brand="Target Brand",
        page_size=15,
    )
