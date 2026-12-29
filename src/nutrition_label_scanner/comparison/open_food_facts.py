"""Read-only client for Open Food Facts product search."""

from __future__ import annotations

import json
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

EUROPEAN_COUNTRIES: dict[str, str] = {
    "AT": "austria",
    "BE": "belgium",
    "BG": "bulgaria",
    "HR": "croatia",
    "CY": "cyprus",
    "CZ": "czechia",
    "DK": "denmark",
    "EE": "estonia",
    "FI": "finland",
    "FR": "france",
    "DE": "germany",
    "GR": "greece",
    "HU": "hungary",
    "IS": "iceland",
    "IE": "ireland",
    "IT": "italy",
    "LV": "latvia",
    "LI": "liechtenstein",
    "LT": "lithuania",
    "LU": "luxembourg",
    "MT": "malta",
    "NL": "netherlands",
    "NO": "norway",
    "PL": "poland",
    "PT": "portugal",
    "RO": "romania",
    "SK": "slovakia",
    "SI": "slovenia",
    "ES": "spain",
    "SE": "sweden",
    "CH": "switzerland",
    "GB": "united-kingdom",
    "AL": "albania",
    "AD": "andorra",
    "BA": "bosnia-and-herzegovina",
    "FO": "faroe-islands",
    "GI": "gibraltar",
    "GG": "guernsey",
    "JE": "jersey",
    "IM": "isle-of-man",
    "XK": "kosovo",
    "MK": "north-macedonia",
    "MD": "moldova",
    "MC": "monaco",
    "ME": "montenegro",
    "SM": "san-marino",
    "RS": "serbia",
    "TR": "turkey",
    "UA": "ukraine",
    "VA": "vatican-city",
}

PRODUCT_FIELDS = (
    "code,product_name,brands,countries,countries_tags,countries_tags_en,image_url,"
    "image_front_url,quantity,product_quantity,product_quantity_unit,categories_tags_en,"
    "nutriments,nutrition_grades,nutrition_data_per"
)


class OpenFoodFactsError(RuntimeError):
    """Raised when Open Food Facts cannot return a usable response."""


def _tokens(value: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", value.lower()) if len(token) > 1
    }


def _brand_matches(target_brand: str | None, product: dict) -> bool:
    target_tokens = set(re.findall(r"[a-z0-9]+", (target_brand or "").casefold()))
    product_tokens = set(
        re.findall(r"[a-z0-9]+", str(product.get("brands") or "").casefold())
    )
    return bool(target_tokens and target_tokens.issubset(product_tokens))


class OpenFoodFactsClient:
    def __init__(
        self, *, timeout: float = 15.0, user_agent: str = "NutritionComparisonApp/1.0"
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent

    def _search_query(
        self, search_terms: str, selected_names: set[str], page_size: int
    ) -> list[dict]:
        params = urlencode(
            {
                "search_terms": search_terms,
                "search_simple": 1,
                "action": "process",
                "json": 1,
                "page_size": min(max(page_size, 1), 1000),
                "fields": PRODUCT_FIELDS,
            }
        )
        request = Request(
            f"https://world.openfoodfacts.org/cgi/search.pl?{params}",
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
        )

        for attempt in range(3):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except HTTPError as exc:
                if exc.code not in {429, 503} or attempt == 2:
                    raise OpenFoodFactsError(
                        "Open Food Facts product search failed"
                    ) from exc
                time.sleep(2**attempt)
            except Exception as exc:
                raise OpenFoodFactsError(
                    "Open Food Facts product search failed"
                ) from exc

        products = payload.get("products", []) if isinstance(payload, dict) else []
        filtered = []
        for product in products:
            tags = product.get("countries_tags_en") or []
            tags = {str(tag).lower().removeprefix("en:") for tag in tags}
            if tags.intersection(selected_names):
                filtered.append(product)
        return filtered

    def search(
        self,
        product_name: str,
        country_codes: list[str],
        *,
        brand: str | None = None,
        page_size: int = 15,
    ) -> list[dict]:
        if not product_name.strip():
            raise ValueError("product_name must not be empty")

        unknown = set(country_codes) - set(EUROPEAN_COUNTRIES)
        if unknown:
            raise ValueError(f"Unsupported European country codes: {sorted(unknown)}")

        selected = country_codes or list(EUROPEAN_COUNTRIES)
        selected_names = {EUROPEAN_COUNTRIES[code] for code in selected}
        results: list[dict] = []
        seen_codes: set[str] = set()
        limit = min(max(page_size, 1), 1000)

        # Search the requested brand first, retaining only confirmed brand matches.
        if brand and brand.strip():
            brand_products = self._search_query(
                f"{brand} {product_name}", selected_names, limit
            )
            for product in brand_products:
                if _brand_matches(brand, product):
                    code = str(product.get("code") or "")
                    if code and code not in seen_codes:
                        results.append(product)
                        seen_codes.add(code)

        # Fill remaining slots with general product-name alternatives.
        remaining = limit - len(results)
        if remaining > 0:
            general_products = self._search_query(
                product_name, selected_names, remaining
            )
            for product in general_products:
                code = str(product.get("code") or "")
                if code and code not in seen_codes:
                    results.append(product)
                    seen_codes.add(code)
                if len(results) >= limit:
                    break

        return results[:limit]


def _similarity(target_name: str, product: dict) -> tuple[float, str]:
    target = _tokens(target_name)
    candidate = _tokens(str(product.get("product_name") or ""))
    if not target or not candidate:
        return 0.0, ""

    score = len(target & candidate) / len(target | candidate)
    product_category = set()
    for category in product.get("categories_tags_en") or []:
        product_category.update(_tokens(str(category)))

    category_overlap = len(target & product_category) / max(len(target), 1)
    if category_overlap:
        score = min(1.0, score * 0.85 + category_overlap * 0.15)

    reason = (
        "Name and category overlap"
        if category_overlap
        else "Similar product-name terms"
    )
    return score, reason


def rank_alternatives(
    target_name: str,
    target_brand: str | None,
    products: list[dict],
    target_nutrients: dict,
) -> list[dict]:
    from nutrition_label_scanner.comparison.nutrition import (
        compare_nutrients,
        normalize_off_nutrients,
    )

    has_target_brand = bool((target_brand or "").strip())
    ranked = []
    seen_codes: set[str] = set()

    for product in products:
        code = str(product.get("code") or "")
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)

        name = str(product.get("product_name") or "").strip()
        if not name:
            continue

        brands = str(product.get("brands") or "")
        same_brand = _brand_matches(target_brand, product)
        exact = name.casefold() == target_name.casefold() and (
            same_brand or not has_target_brand
        )

        score, reason = _similarity(target_name, product)
        if not exact and not same_brand and score < 0.12:
            continue

        nutriments = normalize_off_nutrients(product.get("nutriments") or {})
        target_nutrient_count = max(len(target_nutrients), 1)
        nutrient_coverage = (
            sum(
                1
                for nutrient in target_nutrients
                if nutriments.get(nutrient) is not None
            )
            / target_nutrient_count
        )

        match_type = (
            "exact_match"
            if exact
            else "same_brand_match"
            if same_brand
            else "similar_alternative"
        )
        selection_reason = (
            "Exact product name and brand match"
            if exact
            else "Same brand; product name differs"
            if same_brand
            else reason
        )

        ranked.append(
            {
                "code": code,
                "product_name": name,
                "brands": brands or None,
                "countries": product.get("countries") or None,
                "image_url": product.get("image_front_url")
                or product.get("image_url")
                or None,
                "match_type": match_type,
                "similarity_score": round(score, 4),
                "nutrient_coverage": round(nutrient_coverage, 4),
                "selection_reason": selection_reason,
                "nutrition": nutriments,
                "nutrient_comparison": compare_nutrients(target_nutrients, nutriments),
            }
        )

    ranked.sort(
        key=lambda item: (
            item["match_type"] != "exact_match",
            item["match_type"] == "similar_alternative",
            -item["similarity_score"],
            -item["nutrient_coverage"],
        )
    )
    return ranked[:15]
