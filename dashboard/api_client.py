"""HTTP client and metadata loader for the WellScope Streamlit dashboard."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"


class APIConnectionError(Exception):
    """Raised when the FastAPI backend cannot be reached or times out."""


class APIResponseError(Exception):
    """Raised when the FastAPI backend returns a non-2xx HTTP status code."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


def get_api_base_url() -> str:
    """Resolve FastAPI base URL from WELLSCOPE_API_URL environment variable."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    url = os.getenv("WELLSCOPE_API_URL", DEFAULT_API_URL).strip()
    return (url or DEFAULT_API_URL).rstrip("/")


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
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout
        self.transport = transport

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Timed out connecting to FastAPI at {self.base_url}. Ensure the API server is running."
            ) from exc
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Cannot connect to FastAPI at {self.base_url}. Start it with 'python -m uvicorn src.api:app --reload'."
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
