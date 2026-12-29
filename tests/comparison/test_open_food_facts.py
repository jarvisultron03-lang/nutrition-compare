from nutrition_label_scanner.comparison.open_food_facts import (
    EUROPEAN_COUNTRIES,
    _brand_matches,
    rank_alternatives,
)


def test_brand_matching_handles_short_tokens_and_descriptors():
    assert _brand_matches("Brand A", {"brands": "Brand A"})
    assert not _brand_matches("Brand A", {"brands": "Brand B"})
    assert _brand_matches("Unibic", {"brands": "Unibic Foods"})
    assert not _brand_matches("Unibic", {"brands": "United Biscuits"})


def test_united_kingdom_is_a_supported_european_market():
    assert EUROPEAN_COUNTRIES["GB"] == "united-kingdom"


def test_ranker_distinguishes_exact_match_and_similar_alternative():
    target = {"fat": {"value": 5.0, "unit": "g", "basis": "per_100g"}}
    products = [
        {
            "code": "1",
            "product_name": "Oat Biscuits",
            "brands": "Brand A",
            "nutriments": {"fat_100g": 4.0},
        },
        {
            "code": "2",
            "product_name": "Oat Biscuits Original",
            "brands": "Brand B",
            "nutriments": {"fat_100g": 6.0},
        },
    ]
    result = rank_alternatives("Oat Biscuits", "Brand A", products, target)
    assert result[0]["match_type"] == "exact_match"
    assert result[0]["nutrient_comparison"]["fat"]["absolute_difference"] == -1.0
    assert result[1]["match_type"] == "similar_alternative"


def test_search_filters_results_to_selected_markets(monkeypatch):
    import io
    import json
    from unittest.mock import patch

    from nutrition_label_scanner.comparison.open_food_facts import OpenFoodFactsClient

    payload = {
        "products": [
            {"code": "uk", "countries_tags_en": ["en:united-kingdom"]},
            {"code": "us", "countries_tags_en": ["en:united-states"]},
        ]
    }
    response = io.BytesIO(json.dumps(payload).encode())
    with patch(
        "nutrition_label_scanner.comparison.open_food_facts.urlopen",
        return_value=response,
    ):
        products = OpenFoodFactsClient().search("oat biscuits", ["GB"])
    assert [product["code"] for product in products] == ["uk"]


def test_search_requests_at_most_15_products_by_default():
    import io
    from unittest.mock import patch
    from urllib.parse import parse_qs, urlparse

    from nutrition_label_scanner.comparison.open_food_facts import OpenFoodFactsClient

    with patch(
        "nutrition_label_scanner.comparison.open_food_facts.urlopen",
        return_value=io.BytesIO(b'{"products": []}'),
    ) as mocked_urlopen:
        OpenFoodFactsClient().search("oat biscuits", ["GB"])

    request = mocked_urlopen.call_args.args[0]
    params = parse_qs(urlparse(request.full_url).query)
    assert params["page_size"] == ["15"]


def test_search_retries_temporary_service_unavailable():
    import io
    from unittest.mock import patch
    from urllib.error import HTTPError

    from nutrition_label_scanner.comparison.open_food_facts import OpenFoodFactsClient

    temporary_error = HTTPError(
        "https://world.openfoodfacts.org/cgi/search.pl",
        503,
        "Service Unavailable",
        {},
        None,
    )

    with (
        patch(
            "nutrition_label_scanner.comparison.open_food_facts.urlopen",
            side_effect=[
                temporary_error,
                io.BytesIO(b'{"products": []}'),
            ],
        ) as mocked_urlopen,
        patch("time.sleep") as mocked_sleep,
    ):
        products = OpenFoodFactsClient().search("oat biscuits", ["GB"])

    assert products == []
    assert mocked_urlopen.call_count == 2
    mocked_sleep.assert_called_once_with(1)


def test_search_retries_rate_limit_response():
    from unittest.mock import patch
    from urllib.error import HTTPError

    import pytest

    from nutrition_label_scanner.comparison.open_food_facts import (
        OpenFoodFactsClient,
        OpenFoodFactsError,
    )

    rate_limit_error = HTTPError(
        "https://world.openfoodfacts.org/cgi/search.pl",
        429,
        "Too Many Requests",
        {},
        None,
    )

    with (
        patch(
            "nutrition_label_scanner.comparison.open_food_facts.urlopen",
            side_effect=rate_limit_error,
        ) as mocked_urlopen,
        patch("time.sleep") as mocked_sleep,
        pytest.raises(OpenFoodFactsError),
    ):
        OpenFoodFactsClient().search("oat biscuits", ["GB"])

    assert mocked_urlopen.call_count == 3
    assert [call.args[0] for call in mocked_sleep.call_args_list] == [1, 2]
