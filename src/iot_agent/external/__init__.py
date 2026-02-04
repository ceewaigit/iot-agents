"""Generic HTTP client and API discovery for fetching data from any URL."""

from .api_client import HTTPClient, get_http_client, set_http_client
from .discovery import APIDiscovery, get_api_discovery

__all__ = [
    "HTTPClient",
    "get_http_client",
    "set_http_client",
    "APIDiscovery",
    "get_api_discovery",
]
