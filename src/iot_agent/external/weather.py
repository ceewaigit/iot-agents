"""Weather API with automatic fallback between multiple free providers.

This module provides resilient weather data fetching by trying multiple
free weather APIs in sequence until one succeeds. This handles:
- Rate limiting
- API downtime
- Authentication errors
- Network issues

Supported APIs (in order of preference):
1. Open-Meteo (primary) - No API key needed, reliable, detailed data
2. wttr.in (fallback) - No API key needed, simple format
3. 7timer (fallback) - No API key needed, basic forecast
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import structlog

from .api_client import get_http_client

logger = structlog.get_logger()


@dataclass
class WeatherData:
    """Standardized weather data format across all providers."""

    temperature: float  # Celsius
    humidity: Optional[float]  # Percent
    conditions: str  # Human-readable description
    wind_speed: Optional[float]  # km/h
    wind_direction: Optional[str]  # Compass direction
    pressure: Optional[float]  # hPa
    cloud_cover: Optional[int]  # Percent
    precipitation: Optional[float]  # mm
    uv_index: Optional[float]
    visibility: Optional[float]  # km
    feels_like: Optional[float]  # Celsius
    source: str  # Which API provided the data
    location: str  # Location name or coordinates
    timestamp: str  # ISO format
    raw_data: Optional[dict] = None  # Original API response for debugging

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "temperature": self.temperature,
            "temperature_unit": "celsius",
            "humidity": self.humidity,
            "humidity_unit": "percent" if self.humidity else None,
            "conditions": self.conditions,
            "wind_speed": self.wind_speed,
            "wind_speed_unit": "km/h" if self.wind_speed else None,
            "wind_direction": self.wind_direction,
            "pressure": self.pressure,
            "pressure_unit": "hPa" if self.pressure else None,
            "cloud_cover": self.cloud_cover,
            "cloud_cover_unit": "percent" if self.cloud_cover else None,
            "precipitation": self.precipitation,
            "precipitation_unit": "mm" if self.precipitation else None,
            "uv_index": self.uv_index,
            "visibility": self.visibility,
            "visibility_unit": "km" if self.visibility else None,
            "feels_like": self.feels_like,
            "feels_like_unit": "celsius" if self.feels_like else None,
            "source": self.source,
            "location": self.location,
            "timestamp": self.timestamp,
        }


# Weather code mappings for Open-Meteo
OPEN_METEO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

# 7timer weather code mappings
SEVEN_TIMER_WEATHER_CODES = {
    "clear": "Clear sky",
    "pcloudy": "Partly cloudy",
    "mcloudy": "Mostly cloudy",
    "cloudy": "Cloudy",
    "humid": "Humid",
    "lightrain": "Light rain",
    "oshower": "Occasional showers",
    "ishower": "Isolated showers",
    "lightsnow": "Light snow",
    "rain": "Rain",
    "snow": "Snow",
    "rainsnow": "Rain and snow",
    "ts": "Thunderstorm",
    "tsrain": "Thunderstorm with rain",
}


async def _fetch_open_meteo(
    latitude: float,
    longitude: float,
    location_name: str,
) -> Optional[WeatherData]:
    """Fetch weather from Open-Meteo API (primary provider).

    Open-Meteo is preferred because:
    - No API key required
    - High reliability
    - Comprehensive data including humidity, pressure, UV
    - Good rate limits for free tier
    """
    client = get_http_client()

    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,"
        f"weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,"
        f"precipitation,uv_index"
    )

    logger.info("Trying Open-Meteo weather API", latitude=latitude, longitude=longitude)

    try:
        result = await client.fetch(url)

        if not result.get("success"):
            logger.warning(
                "Open-Meteo request failed",
                error=result.get("error"),
                status_code=result.get("status_code"),
            )
            return None

        data = result.get("data", {})
        current = data.get("current", {})

        if not current:
            logger.warning("Open-Meteo returned no current weather data")
            return None

        # Map weather code to description
        weather_code = current.get("weather_code", 0)
        conditions = OPEN_METEO_WEATHER_CODES.get(weather_code, f"Unknown (code {weather_code})")

        # Map wind direction degrees to compass
        wind_dir_deg = current.get("wind_direction_10m")
        wind_direction = _degrees_to_compass(wind_dir_deg) if wind_dir_deg is not None else None

        weather = WeatherData(
            temperature=current.get("temperature_2m"),
            humidity=current.get("relative_humidity_2m"),
            conditions=conditions,
            wind_speed=current.get("wind_speed_10m"),
            wind_direction=wind_direction,
            pressure=current.get("pressure_msl"),
            cloud_cover=current.get("cloud_cover"),
            precipitation=current.get("precipitation"),
            uv_index=current.get("uv_index"),
            visibility=None,  # Not provided by Open-Meteo current
            feels_like=current.get("apparent_temperature"),
            source="Open-Meteo",
            location=location_name or f"{latitude}, {longitude}",
            timestamp=current.get("time", datetime.now().isoformat()),
            raw_data=data,
        )

        logger.info(
            "Open-Meteo weather fetch successful",
            temperature=weather.temperature,
            conditions=weather.conditions,
        )
        return weather

    except Exception as e:
        logger.error("Open-Meteo exception", error=str(e))
        return None


async def _fetch_wttr_in(
    latitude: float,
    longitude: float,
    location_name: str,
) -> Optional[WeatherData]:
    """Fetch weather from wttr.in API (fallback 1).

    wttr.in is a simple weather service that:
    - No API key required
    - Supports coordinates and city names
    - JSON output available
    - Less detailed than Open-Meteo but reliable
    """
    client = get_http_client()

    # wttr.in accepts coordinates in lat,lon format
    location = f"{latitude},{longitude}"
    url = f"https://wttr.in/{location}?format=j1"

    logger.info("Trying wttr.in weather API", location=location)

    try:
        result = await client.fetch(url)

        if not result.get("success"):
            logger.warning(
                "wttr.in request failed",
                error=result.get("error"),
                status_code=result.get("status_code"),
            )
            return None

        data = result.get("data", {})

        # wttr.in returns current_condition as a list
        current_list = data.get("current_condition", [])
        if not current_list:
            logger.warning("wttr.in returned no current weather data")
            return None

        current = current_list[0]

        # Get location info
        nearest_area = data.get("nearest_area", [{}])[0]
        area_name = nearest_area.get("areaName", [{}])[0].get("value", "")
        country = nearest_area.get("country", [{}])[0].get("value", "")
        resolved_location = f"{area_name}, {country}" if area_name else location_name

        # Get weather description
        weather_desc_list = current.get("weatherDesc", [{}])
        conditions = weather_desc_list[0].get("value", "Unknown") if weather_desc_list else "Unknown"

        weather = WeatherData(
            temperature=float(current.get("temp_C", 0)),
            humidity=float(current.get("humidity", 0)) if current.get("humidity") else None,
            conditions=conditions,
            wind_speed=float(current.get("windspeedKmph", 0)) if current.get("windspeedKmph") else None,
            wind_direction=current.get("winddir16Point"),
            pressure=float(current.get("pressure", 0)) if current.get("pressure") else None,
            cloud_cover=int(current.get("cloudcover", 0)) if current.get("cloudcover") else None,
            precipitation=float(current.get("precipMM", 0)) if current.get("precipMM") else None,
            uv_index=float(current.get("uvIndex", 0)) if current.get("uvIndex") else None,
            visibility=float(current.get("visibility", 0)) if current.get("visibility") else None,
            feels_like=float(current.get("FeelsLikeC", 0)) if current.get("FeelsLikeC") else None,
            source="wttr.in",
            location=resolved_location or f"{latitude}, {longitude}",
            timestamp=datetime.now().isoformat(),
            raw_data=data,
        )

        logger.info(
            "wttr.in weather fetch successful",
            temperature=weather.temperature,
            conditions=weather.conditions,
        )
        return weather

    except Exception as e:
        logger.error("wttr.in exception", error=str(e))
        return None


async def _fetch_7timer(
    latitude: float,
    longitude: float,
    location_name: str,
) -> Optional[WeatherData]:
    """Fetch weather from 7timer API (fallback 2).

    7timer is a simple weather service that:
    - No API key required
    - Basic forecast data
    - Less detailed but always available
    """
    client = get_http_client()

    # 7timer civil endpoint provides basic weather
    url = f"https://www.7timer.info/bin/civil.php?lon={longitude}&lat={latitude}&unit=metric&output=json"

    logger.info("Trying 7timer weather API", latitude=latitude, longitude=longitude)

    try:
        result = await client.fetch(url)

        if not result.get("success"):
            logger.warning(
                "7timer request failed",
                error=result.get("error"),
                status_code=result.get("status_code"),
            )
            return None

        data = result.get("data", {})

        # 7timer returns dataseries with forecasts
        dataseries = data.get("dataseries", [])
        if not dataseries:
            logger.warning("7timer returned no weather data")
            return None

        # Get first entry (current/next hour)
        current = dataseries[0]

        # Map weather code
        weather_code = current.get("weather", "").lower()
        conditions = SEVEN_TIMER_WEATHER_CODES.get(weather_code, weather_code.title())

        # 7timer provides temperature as temp2m
        temp = current.get("temp2m")

        # Extract cloud cover from lifted index (approximation)
        cloud_cover = current.get("cloudcover")

        # Wind direction from 7timer
        wind10m = current.get("wind10m", {})
        wind_direction = wind10m.get("direction")
        wind_speed = wind10m.get("speed")

        # Convert wind speed from Beaufort scale to km/h (approximation)
        beaufort_to_kmh = {
            1: 2, 2: 10, 3: 17, 4: 26, 5: 36, 6: 47, 7: 59, 8: 73
        }
        if wind_speed is not None:
            wind_speed = beaufort_to_kmh.get(wind_speed, wind_speed * 10)

        weather = WeatherData(
            temperature=float(temp) if temp is not None else None,
            humidity=current.get("rh2m"),
            conditions=conditions,
            wind_speed=wind_speed,
            wind_direction=wind_direction,
            pressure=None,  # Not provided by 7timer
            cloud_cover=cloud_cover,
            precipitation=current.get("prec_amount"),
            uv_index=None,  # Not provided by 7timer
            visibility=None,  # Not provided by 7timer
            feels_like=None,  # Not provided by 7timer
            source="7timer",
            location=location_name or f"{latitude}, {longitude}",
            timestamp=datetime.now().isoformat(),
            raw_data=data,
        )

        logger.info(
            "7timer weather fetch successful",
            temperature=weather.temperature,
            conditions=weather.conditions,
        )
        return weather

    except Exception as e:
        logger.error("7timer exception", error=str(e))
        return None


def _degrees_to_compass(degrees: float) -> str:
    """Convert wind direction degrees to compass direction."""
    directions = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
    ]
    index = round(degrees / 22.5) % 16
    return directions[index]


async def _geocode_city(city: str) -> Optional[tuple[float, float, str]]:
    """Convert city name to coordinates using Open-Meteo geocoding.

    Returns:
        Tuple of (latitude, longitude, location_name) or None if not found
    """
    client = get_http_client()

    url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"

    logger.info("Geocoding city name", city=city)

    try:
        result = await client.fetch(url)

        if not result.get("success"):
            logger.warning("Geocoding failed", error=result.get("error"))
            return None

        data = result.get("data", {})
        results = data.get("results", [])

        if not results:
            logger.warning("No geocoding results for city", city=city)
            return None

        location = results[0]
        lat = location.get("latitude")
        lon = location.get("longitude")
        name = location.get("name", city)
        country = location.get("country", "")

        location_name = f"{name}, {country}" if country else name

        logger.info(
            "Geocoding successful",
            city=city,
            latitude=lat,
            longitude=lon,
            resolved=location_name,
        )
        return (lat, lon, location_name)

    except Exception as e:
        logger.error("Geocoding exception", error=str(e))
        return None


async def fetch_weather_with_fallback(
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    city: Optional[str] = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Fetch weather data with automatic fallback between providers.

    Tries multiple free weather APIs in sequence until one succeeds:
    1. Open-Meteo (most detailed, primary)
    2. wttr.in (good fallback, includes UV and visibility)
    3. 7timer (basic data, last resort)

    Args:
        latitude: Latitude coordinate (-90 to 90)
        longitude: Longitude coordinate (-180 to 180)
        city: City name (will be geocoded to coordinates)
        include_raw: Include raw API response in result

    Returns:
        Dictionary with standardized weather data and metadata about which
        API was used and which ones were tried.
    """
    # Validate input - need either coordinates or city
    if city:
        # Geocode city to coordinates
        geocode_result = await _geocode_city(city)
        if geocode_result:
            latitude, longitude, location_name = geocode_result
        else:
            return {
                "success": False,
                "error": f"Could not find coordinates for city: {city}",
                "suggestion": "Try using latitude and longitude directly, or check the city name spelling.",
            }
    elif latitude is not None and longitude is not None:
        location_name = f"{latitude}, {longitude}"
    else:
        return {
            "success": False,
            "error": "Must provide either 'city' or both 'latitude' and 'longitude'",
            "usage": {
                "by_coordinates": "fetch_weather(latitude=1.29, longitude=103.85)",
                "by_city": "fetch_weather(city='Singapore')",
            },
        }

    # Validate coordinate ranges
    if not (-90 <= latitude <= 90):
        return {"success": False, "error": f"Invalid latitude: {latitude}. Must be between -90 and 90."}
    if not (-180 <= longitude <= 180):
        return {"success": False, "error": f"Invalid longitude: {longitude}. Must be between -180 and 180."}

    # Track which APIs we tried
    apis_tried = []
    errors = []

    # Try Open-Meteo first (primary)
    apis_tried.append("Open-Meteo")
    weather = await _fetch_open_meteo(latitude, longitude, location_name)
    if weather:
        result = {
            "success": True,
            "weather": weather.to_dict(),
            "source": "Open-Meteo",
            "apis_tried": apis_tried,
            "message": "Weather data fetched successfully from Open-Meteo",
        }
        if include_raw:
            result["raw_data"] = weather.raw_data
        return result
    errors.append("Open-Meteo: Failed to fetch or parse response")

    # Try wttr.in as fallback
    apis_tried.append("wttr.in")
    weather = await _fetch_wttr_in(latitude, longitude, location_name)
    if weather:
        result = {
            "success": True,
            "weather": weather.to_dict(),
            "source": "wttr.in",
            "apis_tried": apis_tried,
            "message": "Weather data fetched from wttr.in (Open-Meteo was unavailable)",
            "note": "Open-Meteo failed, using wttr.in as fallback",
        }
        if include_raw:
            result["raw_data"] = weather.raw_data
        return result
    errors.append("wttr.in: Failed to fetch or parse response")

    # Try 7timer as last resort
    apis_tried.append("7timer")
    weather = await _fetch_7timer(latitude, longitude, location_name)
    if weather:
        result = {
            "success": True,
            "weather": weather.to_dict(),
            "source": "7timer",
            "apis_tried": apis_tried,
            "message": "Weather data fetched from 7timer (Open-Meteo and wttr.in were unavailable)",
            "note": "Using 7timer as last resort - data may be less detailed",
        }
        if include_raw:
            result["raw_data"] = weather.raw_data
        return result
    errors.append("7timer: Failed to fetch or parse response")

    # All APIs failed
    logger.error(
        "All weather APIs failed",
        latitude=latitude,
        longitude=longitude,
        apis_tried=apis_tried,
    )

    return {
        "success": False,
        "error": "All weather APIs failed",
        "apis_tried": apis_tried,
        "errors": errors,
        "suggestion": (
            "All free weather APIs are currently unavailable. "
            "This might be due to rate limiting or network issues. "
            "Please try again in a few minutes."
        ),
    }


# Convenience function for air quality with fallback
async def fetch_air_quality_with_fallback(
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    city: Optional[str] = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Fetch air quality data with automatic fallback between providers.

    Tries multiple free air quality APIs in sequence:
    1. Open-Meteo Air Quality (detailed forecasts)
    2. OpenAQ (real station measurements)

    Args:
        latitude: Latitude coordinate
        longitude: Longitude coordinate
        city: City name (will be geocoded)
        include_raw: Include raw API response

    Returns:
        Dictionary with air quality data
    """
    # Handle geocoding
    if city:
        geocode_result = await _geocode_city(city)
        if geocode_result:
            latitude, longitude, location_name = geocode_result
        else:
            return {
                "success": False,
                "error": f"Could not find coordinates for city: {city}",
            }
    elif latitude is not None and longitude is not None:
        location_name = f"{latitude}, {longitude}"
    else:
        return {
            "success": False,
            "error": "Must provide either 'city' or both 'latitude' and 'longitude'",
        }

    client = get_http_client()
    apis_tried = []
    errors = []

    # Try Open-Meteo Air Quality first
    apis_tried.append("Open-Meteo Air Quality")
    try:
        url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={latitude}&longitude={longitude}"
            f"&current=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi"
        )
        result = await client.fetch(url)

        if result.get("success"):
            data = result.get("data", {})
            current = data.get("current", {})

            if current:
                air_quality = {
                    "pm2_5": current.get("pm2_5"),
                    "pm2_5_unit": "ug/m3",
                    "pm10": current.get("pm10"),
                    "pm10_unit": "ug/m3",
                    "carbon_monoxide": current.get("carbon_monoxide"),
                    "nitrogen_dioxide": current.get("nitrogen_dioxide"),
                    "sulphur_dioxide": current.get("sulphur_dioxide"),
                    "ozone": current.get("ozone"),
                    "us_aqi": current.get("us_aqi"),
                    "location": location_name,
                    "timestamp": current.get("time", datetime.now().isoformat()),
                }

                response = {
                    "success": True,
                    "air_quality": air_quality,
                    "source": "Open-Meteo Air Quality",
                    "apis_tried": apis_tried,
                }
                if include_raw:
                    response["raw_data"] = data
                return response

        errors.append("Open-Meteo Air Quality: No data returned")
    except Exception as e:
        errors.append(f"Open-Meteo Air Quality: {str(e)}")

    # Try OpenAQ as fallback
    apis_tried.append("OpenAQ")
    try:
        # OpenAQ requires finding nearest station
        url = f"https://api.openaq.org/v2/latest?limit=1&coordinates={latitude},{longitude}&radius=50000"
        result = await client.fetch(url)

        if result.get("success"):
            data = result.get("data", {})
            results = data.get("results", [])

            if results:
                station = results[0]
                measurements = {m["parameter"]: m["value"] for m in station.get("measurements", [])}

                air_quality = {
                    "pm2_5": measurements.get("pm25"),
                    "pm10": measurements.get("pm10"),
                    "ozone": measurements.get("o3"),
                    "nitrogen_dioxide": measurements.get("no2"),
                    "sulphur_dioxide": measurements.get("so2"),
                    "carbon_monoxide": measurements.get("co"),
                    "location": station.get("location", location_name),
                    "station": station.get("location"),
                    "distance_km": "within 50km",
                    "timestamp": datetime.now().isoformat(),
                }

                response = {
                    "success": True,
                    "air_quality": air_quality,
                    "source": "OpenAQ",
                    "apis_tried": apis_tried,
                    "note": "Using real station measurements from OpenAQ",
                }
                if include_raw:
                    response["raw_data"] = data
                return response

        errors.append("OpenAQ: No stations found within 50km")
    except Exception as e:
        errors.append(f"OpenAQ: {str(e)}")

    return {
        "success": False,
        "error": "All air quality APIs failed",
        "apis_tried": apis_tried,
        "errors": errors,
    }
