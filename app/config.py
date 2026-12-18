"""Dashboard configuration and client-side input validation helpers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class DashboardSettings:
    """Runtime settings for the Q-FraudX Streamlit frontend."""

    api_base_url: str
    request_timeout_sec: float


def get_dashboard_settings() -> DashboardSettings:
    """Load API URL and timeout from environment variables with safe local defaults."""
    raw_url = os.getenv("QFRAUDX_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    try:
        parsed = urlsplit(raw_url)
        valid = (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
        )
        _ = parsed.port
    except ValueError:
        valid = False
    if not valid:
        raw_url = "http://127.0.0.1:8000"

    raw_timeout = os.getenv("QFRAUDX_API_TIMEOUT", "15.0").strip()
    try:
        timeout = min(120.0, max(1.0, float(raw_timeout)))
    except ValueError:
        timeout = 15.0

    return DashboardSettings(api_base_url=raw_url, request_timeout_sec=timeout)


def validate_transaction_features(
    features: dict[str, float],
    expected_features: list[str] | None = None,
) -> tuple[bool, str]:
    """Validate transaction feature values before sending an HTTP request."""
    if not features:
        return False, "Transaction features cannot be empty."

    for key, val in features.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, f"Feature '{key}' must be a finite number."
        if abs(val) > 1e12 or (key == "Amount" and val < 0):
            return False, "Amount must be nonnegative and all inputs must be within ±10¹²."
        if not math.isfinite(float(val)):
            return False, f"Feature '{key}' contains NaN or Infinity."

    if expected_features is not None:
        missing = [f for f in expected_features if f not in features]
        extra = [f for f in features if f not in expected_features]
        if missing:
            return False, f"Missing required features ({len(missing)}): {', '.join(missing[:5])}"
        if extra:
            return False, f"Unexpected extra features ({len(extra)}): {', '.join(extra[:5])}"

    return True, ""
