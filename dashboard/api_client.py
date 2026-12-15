"""HTTP client and metadata loader for the WellScope Streamlit dashboard."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT = 45.0


class APIConnectionError(Exception):
    """Raised when the FastAPI backend cannot be reached or times out."""


class APIResponseError(Exception):
    """Raised when the FastAPI backend returns a non-2xx HTTP status code."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


def _read_streamlit_secret(key: str) -> str | None:
    """Safely read an optional setting from Streamlit secrets when running in Streamlit Cloud."""
    try:
        import streamlit as st

        secrets = st.secrets
        if key in secrets:
            value = secrets[key]
            return str(value).strip() if value is not None else None
        general = secrets.get("general") if hasattr(secrets, "get") else None
        if isinstance(general, dict) and key in general:
            value = general[key]
            return str(value).strip() if value is not None else None
    except Exception:
        return None
    return None


def get_api_base_url() -> str:
    """Resolve FastAPI base URL from WELLSCOPE_API_URL env var or Streamlit secrets."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    env_url = os.getenv("WELLSCOPE_API_URL", "").strip()
    secret_url = None if env_url else (_read_streamlit_secret("WELLSCOPE_API_URL") or "")
    url = env_url or secret_url or DEFAULT_API_URL
    return url.rstrip("/")


def get_api_timeout(default: float = DEFAULT_API_TIMEOUT) -> float:
    """Resolve HTTP timeout seconds (handles Render free-tier cold starts cleanly)."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    raw = os.getenv("WELLSCOPE_API_TIMEOUT", "").strip() or (_read_streamlit_secret("WELLSCOPE_API_TIMEOUT") or "")
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict:
    """Load saved Phase 3 model metadata JSON without loading the ML model."""
    if not metadata_path.exists():
        return {}
    with open(metadata_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class WellScopeAPIClient:
    """Thin HTTP client separating FastAPI calls from Streamlit UI pages."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = get_api_timeout() if timeout is None else float(timeout)
        self.transport = transport

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        is_local = "127.0.0.1" in self.base_url or "localhost" in self.base_url
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            hint = (
                "Ensure the API server is running."
                if is_local
                else "The hosted backend may be waking up from idle sleep; please retry in ~30-60 seconds."
            )
            raise APIConnectionError(
                f"Timed out connecting to FastAPI at {self.base_url}. {hint}"
            ) from exc
        except httpx.RequestError as exc:
            hint = (
                "Start it with 'python -m uvicorn src.api:app --reload'."
                if is_local
                else "The backend service may be temporarily unavailable or starting up; please retry shortly."
            )
            raise APIConnectionError(
                f"Cannot connect to FastAPI at {self.base_url}. {hint}"
            ) from exc

        if response.status_code >= 400:
            detail = response.text
            try:
                body = response.json()
                detail = body.get("detail", body)
            except Exception:
                pass
            raise APIResponseError(status_code=response.status_code, detail=str(detail))

        return response.json()

    def get_health(self) -> dict:
        """Query GET /health for API, model, and database readiness."""
        return self._request("GET", "/health")

    def predict(self, payload: dict) -> dict:
        """Submit validated feature payload to POST /predict."""
        return self._request("POST", "/predict", json=payload)

    def explain(self, payload: dict) -> dict:
        """Request non-persisting local log-odds feature explanations from POST /explain."""
        return self._request("POST", "/explain", json=payload)

    def get_predictions(self, limit: int = 50) -> dict:
        """Fetch stored prediction history from GET /predictions (1 <= limit <= 100)."""
        if not (1 <= int(limit) <= 100):
            raise ValueError("limit must be between 1 and 100 to match FastAPI constraints.")
        return self._request("GET", "/predictions", params={"limit": int(limit)})
