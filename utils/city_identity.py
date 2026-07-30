"""Stable identity helpers for the city collection."""

import re


def normalize_city(city: str) -> str:
    """Normalize formatting differences without merging different places."""
    if not isinstance(city, str):
        return ""
    return re.sub(r"[\s\u3000]+", "", city).strip()

