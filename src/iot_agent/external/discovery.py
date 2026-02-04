"""API Discovery module for finding and exploring public APIs dynamically.

This module enables agentic API discovery - the LLM can:
1. Search for APIs by category or keyword
2. Get details about specific APIs
3. Explore API documentation
4. Find APIs that don't require authentication
"""

from typing import Any, Optional
from urllib.parse import quote

import structlog

from .api_client import get_http_client

logger = structlog.get_logger()

# Public API registries
PUBLIC_APIS_BASE = "https://api.publicapis.org"
APIS_GURU_BASE = "https://api.apis.guru/v2"


class APIDiscovery:
    """Discover and explore public APIs dynamically.

    Uses multiple registries:
    - PublicAPIs.org: Simple categorized list with auth info
    - APIs.guru: OpenAPI specs for detailed schemas
    """

    def __init__(self):
        self._client = get_http_client()
        self._cache: dict[str, Any] = {}

    async def search_apis(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        auth: str = "No",  # No, apiKey, OAuth
        https: bool = True,
    ) -> dict[str, Any]:
        """Search for public APIs matching criteria.

        Args:
            query: Search term for API name/description
            category: Category filter (Weather, Environment, Science, etc.)
            auth: Authentication type - "No" for free APIs, "apiKey", "OAuth"
            https: Require HTTPS support

        Returns:
            List of matching APIs with name, description, URL, auth requirements
        """
        try:
            # Build query URL
            params = []
            if query:
                params.append(f"title={quote(query)}")
            if category:
                params.append(f"category={quote(category)}")
            if auth:
                params.append(f"auth={quote(auth)}")
            if https:
                params.append("https=true")

            url = f"{PUBLIC_APIS_BASE}/entries"
            if params:
                url += "?" + "&".join(params)

            result = await self._client.fetch(url)

            if not result.get("success"):
                return {"error": result.get("error", "Failed to search APIs")}

            data = result.get("data", {})
            entries = data.get("entries", [])

            # Format results for LLM consumption
            apis = []
            for entry in entries[:20]:  # Limit to top 20
                apis.append({
                    "name": entry.get("API"),
                    "description": entry.get("Description"),
                    "url": entry.get("Link"),
                    "auth": entry.get("Auth", "Unknown"),
                    "https": entry.get("HTTPS", False),
                    "cors": entry.get("Cors", "unknown"),
                    "category": entry.get("Category"),
                })

            # Check if any APIs require authentication
            apis_needing_auth = [a for a in apis if a.get("auth") not in ("", "No", None)]

            response = {
                "success": True,
                "count": len(apis),
                "total_available": data.get("count", len(apis)),
                "apis": apis,
                "search_params": {
                    "query": query,
                    "category": category,
                    "auth": auth,
                },
            }

            # Add helpful tips based on results
            if apis_needing_auth:
                response["warning"] = (
                    f"{len(apis_needing_auth)} APIs in results require authentication (apiKey/OAuth). "
                    "You cannot use these without valid API keys. "
                    "For weather/air quality data, use get_iot_apis instead - it returns FREE APIs with ready-to-use URLs."
                )

            # Always add tip for weather-related searches
            if category and category.lower() in ("weather", "environment"):
                response["tip"] = (
                    "For weather and environment data, use get_iot_apis for curated FREE APIs "
                    "with ready-to-use example URLs (Open-Meteo, OpenAQ). No API keys needed!"
                )

            return response

        except Exception as e:
            logger.error("API search failed", error=str(e))
            return {"error": str(e)}

    async def get_categories(self) -> dict[str, Any]:
        """Get list of available API categories.

        Returns:
            List of category names for filtering searches
        """
        try:
            result = await self._client.fetch(f"{PUBLIC_APIS_BASE}/categories")

            if not result.get("success"):
                return {"error": result.get("error", "Failed to get categories")}

            data = result.get("data", {})
            categories = data.get("categories", [])

            # Highlight IoT-relevant categories
            iot_relevant = [
                "Weather", "Environment", "Science", "Geocoding",
                "Health", "Open Data", "Government", "Transportation"
            ]

            return {
                "success": True,
                "categories": categories,
                "iot_relevant": [c for c in categories if c in iot_relevant],
                "total": len(categories),
            }

        except Exception as e:
            logger.error("Get categories failed", error=str(e))
            return {"error": str(e)}

    async def get_random_api(self, auth: str = "No") -> dict[str, Any]:
        """Get a random API (useful for exploration).

        Args:
            auth: Filter by authentication type

        Returns:
            Random API details
        """
        try:
            url = f"{PUBLIC_APIS_BASE}/random"
            if auth:
                url += f"?auth={quote(auth)}"

            result = await self._client.fetch(url)

            if not result.get("success"):
                return {"error": result.get("error", "Failed to get random API")}

            data = result.get("data", {})
            entries = data.get("entries", [])

            if not entries:
                return {"error": "No API found"}

            entry = entries[0]
            return {
                "success": True,
                "api": {
                    "name": entry.get("API"),
                    "description": entry.get("Description"),
                    "url": entry.get("Link"),
                    "auth": entry.get("Auth", "Unknown"),
                    "https": entry.get("HTTPS", False),
                    "cors": entry.get("Cors", "unknown"),
                    "category": entry.get("Category"),
                },
            }

        except Exception as e:
            logger.error("Get random API failed", error=str(e))
            return {"error": str(e)}

    async def explore_openapi_registry(
        self,
        provider: Optional[str] = None,
    ) -> dict[str, Any]:
        """Explore APIs with OpenAPI specifications from APIs.guru.

        Args:
            provider: Optional provider name to filter (e.g., "openweathermap.org")

        Returns:
            List of APIs with OpenAPI specs available
        """
        try:
            if provider:
                url = f"{APIS_GURU_BASE}/{quote(provider)}.json"
            else:
                url = f"{APIS_GURU_BASE}/providers.json"

            result = await self._client.fetch(url)

            if not result.get("success"):
                return {"error": result.get("error", "Failed to query APIs.guru")}

            data = result.get("data", {})

            if provider:
                # Return specific provider details
                return {
                    "success": True,
                    "provider": provider,
                    "apis": data,
                }
            else:
                # Return list of providers
                providers = data.get("data", data) if isinstance(data, dict) else data
                if isinstance(providers, list):
                    return {
                        "success": True,
                        "providers": providers[:50],  # Limit
                        "total": len(providers),
                    }
                return {
                    "success": True,
                    "data": data,
                }

        except Exception as e:
            logger.error("OpenAPI registry query failed", error=str(e))
            return {"error": str(e)}

    async def get_suggested_apis_for_iot(self) -> dict[str, Any]:
        """Get suggested APIs specifically useful for IoT/sensor projects.

        Returns curated list of APIs for:
        - Weather data
        - Air quality
        - Environmental monitoring
        - Geolocation
        - Time/timezone
        """
        suggestions = {
            "weather": [
                {
                    "name": "Open-Meteo",
                    "url": "https://open-meteo.com/en/docs",
                    "api_base": "https://api.open-meteo.com/v1",
                    "auth": "No",
                    "description": "Free weather API with forecasts, historical data, air quality. No API key needed.",
                    "example": "https://api.open-meteo.com/v1/forecast?latitude=1.29&longitude=103.85&current_weather=true",
                },
                {
                    "name": "Open-Meteo Air Quality",
                    "url": "https://open-meteo.com/en/docs/air-quality-api",
                    "api_base": "https://air-quality-api.open-meteo.com/v1",
                    "auth": "No",
                    "description": "Free air quality forecasts - PM2.5, PM10, ozone, etc.",
                    "example": "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=1.29&longitude=103.85&current=pm2_5,pm10",
                },
            ],
            "environment": [
                {
                    "name": "OpenAQ",
                    "url": "https://docs.openaq.org/",
                    "api_base": "https://api.openaq.org/v2",
                    "auth": "No",
                    "description": "Real-time and historical air quality data from global monitoring stations.",
                    "example": "https://api.openaq.org/v2/latest?limit=10&country=SG",
                },
            ],
            "geocoding": [
                {
                    "name": "Open-Meteo Geocoding",
                    "url": "https://open-meteo.com/en/docs/geocoding-api",
                    "api_base": "https://geocoding-api.open-meteo.com/v1",
                    "auth": "No",
                    "description": "Convert city names to coordinates.",
                    "example": "https://geocoding-api.open-meteo.com/v1/search?name=Singapore",
                },
            ],
            "time": [
                {
                    "name": "WorldTimeAPI",
                    "url": "http://worldtimeapi.org/",
                    "api_base": "https://worldtimeapi.org/api",
                    "auth": "No",
                    "description": "Current time for any timezone.",
                    "example": "https://worldtimeapi.org/api/timezone/Asia/Singapore",
                },
            ],
        }

        return {
            "success": True,
            "description": "Curated APIs for IoT projects - all FREE, NO API KEYS needed",
            "categories": suggestions,
            "usage": (
                "IMPORTANT: Use the 'example' URLs directly with fetch_url - they work immediately! "
                "Just modify latitude/longitude for different locations. "
                "Do NOT use OpenWeatherMap or other APIs that require API keys."
            ),
            "tip": "Example: fetch_url('https://api.open-meteo.com/v1/forecast?latitude=1.29&longitude=103.85&current_weather=true')",
        }


# Global instance
_discovery: Optional[APIDiscovery] = None


def get_api_discovery() -> APIDiscovery:
    """Get or create the global API discovery instance."""
    global _discovery
    if _discovery is None:
        _discovery = APIDiscovery()
    return _discovery
