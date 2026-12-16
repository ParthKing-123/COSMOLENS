"""Pytest session fixtures keeping the user's real Dataset/processed images clean during test runs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.config import get_settings


@pytest.fixture(autouse=True, scope="session")
def _isolate_processed_images_dir(tmp_path_factory: pytest.TempPathFactory):
    """Redirect PROCESSED_IMAGES_DIR during pytest unless a test inspects a custom path."""
    prev = os.environ.get("PROCESSED_IMAGES_DIR")
    test_processed = tmp_path_factory.mktemp("cosmolens_processed_images")
    os.environ["PROCESSED_IMAGES_DIR"] = str(test_processed)
    get_settings.cache_clear()
    try:
        yield Path(test_processed)
    finally:
        if prev is None:
            os.environ.pop("PROCESSED_IMAGES_DIR", None)
        else:
            os.environ["PROCESSED_IMAGES_DIR"] = prev
        get_settings.cache_clear()
