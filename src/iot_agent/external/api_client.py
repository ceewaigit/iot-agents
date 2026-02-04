"""Generic async HTTP client for fetching data from any URL."""

import json
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import structlog

logger = structlog.get_logger()


class HTTPClient:
    """Generic async HTTP client for fetching data from URLs.

    The LLM can use this to fetch data from any public API or data source,
    then process it with the Python sandbox for visualization.
    """

    def __init__(self, timeout: float = 30.0):
        """Initialize the HTTP client.

        Args:
            timeout: Request timeout in seconds
        """
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers={
                    "User-Agent": "IoT-Agent/1.0 (Data Fetcher)",
                    "Accept": "application/json, text/csv, text/plain, */*",
                },
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def fetch(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict[str, str]] = None,
        params: Optional[dict[str, Any]] = None,
        body: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Fetch data from any URL.

        Args:
            url: The URL to fetch
            method: HTTP method (GET, POST, etc.)
            headers: Optional additional headers
            params: Optional query parameters
            body: Optional JSON body for POST/PUT requests

        Returns:
            Dictionary with:
            - success: bool
            - status_code: int
            - content_type: str
            - data: parsed data (JSON object, or text string)
            - raw_text: raw response text (for non-JSON)
            - error: error message if failed
        """
        try:
            # Validate URL
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return {"success": False, "error": f"Invalid URL: {url}"}

            if parsed.scheme not in ("http", "https"):
                return {"success": False, "error": f"Unsupported scheme: {parsed.scheme}"}

            client = await self._get_client()

            # Build request
            request_headers = headers or {}

            # Make request
            if method.upper() == "GET":
                response = await client.get(url, headers=request_headers, params=params)
            elif method.upper() == "POST":
                response = await client.post(
                    url, headers=request_headers, params=params, json=body
                )
            else:
                return {"success": False, "error": f"Unsupported method: {method}"}

            content_type = response.headers.get("content-type", "")
            raw_text = response.text

            # Try to parse response
            data = None
            if "application/json" in content_type or raw_text.strip().startswith(("{", "[")):
                try:
                    data = response.json()
                except json.JSONDecodeError:
                    data = raw_text
            elif "text/csv" in content_type or url.endswith(".csv"):
                # Return as text, LLM can parse with pandas in sandbox
                data = raw_text
            else:
                data = raw_text

            # Truncate very large responses
            if isinstance(data, str) and len(data) > 50000:
                data = data[:50000] + "\n... [truncated, total length: {}]".format(len(raw_text))

            return {
                "success": True,
                "status_code": response.status_code,
                "content_type": content_type,
                "data": data,
                "url": str(response.url),  # Final URL after redirects
            }

        except httpx.TimeoutException:
            logger.error("Request timeout", url=url)
            return {"success": False, "error": f"Request timeout after {self._timeout}s"}
        except httpx.RequestError as e:
            logger.error("Request failed", url=url, error=str(e))
            return {"success": False, "error": f"Request failed: {str(e)}"}
        except Exception as e:
            logger.error("Fetch failed", url=url, error=str(e))
            return {"success": False, "error": str(e)}


# Global client instance
_http_client: Optional[HTTPClient] = None


def get_http_client() -> HTTPClient:
    """Get or create the global HTTP client instance."""
    global _http_client
    if _http_client is None:
        _http_client = HTTPClient()
    return _http_client


def set_http_client(client: HTTPClient) -> None:
    """Set the global HTTP client instance (for testing/injection)."""
    global _http_client
    _http_client = client
