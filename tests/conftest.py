"""Shared fixtures. This module may import speasy (see tests/synthetic.py)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from synthetic import RecordedFetcher, npz_name

FIXTURES = Path(__file__).parent / "fixtures"
HOW_TO_RECORD = "CDAWeb down 2026-12-01; run tests/fixtures/record.py --only {only}"


def load_manifest() -> dict[str, Any]:
    path = FIXTURES / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {"products": {}}


def only_for(product: str) -> str:
    return "csa" if product.startswith("csa/") else "ssc" if product.startswith("ssc/") else "cda"


@pytest.fixture(scope="session")
def recorded_fetch() -> RecordedFetcher:
    return RecordedFetcher(FIXTURES)


@pytest.fixture(scope="session")
def manifest() -> dict[str, Any]:
    return load_manifest()


@pytest.fixture
def require_recorded(manifest: dict[str, Any]) -> Callable[..., None]:
    """Skip, with an explicit reason, the test if a fixture product is not recorded yet."""

    def check(*products: str) -> None:
        for product in products:
            if product not in manifest["products"] or not (FIXTURES / npz_name(product)).exists():
                pytest.skip(
                    f"fixture not recorded yet: {product}: "
                    + HOW_TO_RECORD.format(only=only_for(product))
                )

    return check
