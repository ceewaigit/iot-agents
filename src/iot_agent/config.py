"""Configuration module for IoT Agent."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# ============================================================================
# Pydantic Settings (for environment variables)
# ============================================================================


class Settings(BaseSettings):
    """Settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram
    telegram_bot_token: SecretStr

    # LLM
    llm_provider: str = "openai"  # openai, anthropic, ollama
    llm_model: str = "gpt-4o"
    openai_api_key: Optional[SecretStr] = None
    anthropic_api_key: Optional[SecretStr] = None
    cerebras_api_key: Optional[SecretStr] = None
    gemini_api_key: Optional[SecretStr] = None
    ollama_base_url: str = "http://localhost:11434"

    # Hardware
    ble_device_name: str = "Nano33BLE_Sensors"
    ble_device_address: Optional[str] = None
    serial_port: str = "/dev/ttyUSB0"
    use_serial: bool = False
    use_mock: bool = False  # Set True to skip hardware and use simulated sensors

    # Storage
    data_dir: Path = Path("./data")
    max_readings_in_memory: int = 1000
    max_hours_retention: float = 168.0  # 7 days to support "past few days" queries

    # Agent
    max_iterations: int = 10
    memory_size: int = 20

    # Heartbeat
    heartbeat_interval_seconds: int = 300  # 5 minutes default

    # Debug
    debug: bool = False
    log_level: str = "INFO"

    def get_api_key(self) -> Optional[str]:
        """Get the API key for the configured provider."""
        if self.llm_provider == "openai" and self.openai_api_key:
            return self.openai_api_key.get_secret_value()
        elif self.llm_provider == "anthropic" and self.anthropic_api_key:
            return self.anthropic_api_key.get_secret_value()
        elif self.llm_provider == "cerebras" and self.cerebras_api_key:
            return self.cerebras_api_key.get_secret_value()
        elif self.llm_provider == "gemini" and self.gemini_api_key:
            return self.gemini_api_key.get_secret_value()
        return None

    def get_model_string(self) -> str:
        """Get the model string for LiteLLM."""
        if self.llm_provider == "openai":
            return self.llm_model
        elif self.llm_provider == "anthropic":
            return self.llm_model
        elif self.llm_provider == "ollama":
            return f"ollama/{self.llm_model}"
        elif self.llm_provider == "cerebras":
            return f"cerebras/{self.llm_model}"
        elif self.llm_provider == "gemini":
            return f"gemini/{self.llm_model}"
        return self.llm_model


def get_settings() -> Settings:
    """Get settings from environment."""
    return Settings()


# ============================================================================
# Dataclass configs (for programmatic configuration)
# ============================================================================


@dataclass
class LLMConfig:
    """Configuration for LLM providers."""

    provider: str = "openai"
    model: str = "gpt-4o"
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    cerebras_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.7
    max_tokens: int = 4096

    def __post_init__(self):
        """Load API keys from environment if not provided."""
        if self.openai_api_key is None:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if self.anthropic_api_key is None:
            self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        if self.cerebras_api_key is None:
            self.cerebras_api_key = os.getenv("CEREBRAS_API_KEY")
        if self.gemini_api_key is None:
            self.gemini_api_key = os.getenv("GEMINI_API_KEY")

    def get_model_string(self) -> str:
        """Get the model string for LiteLLM."""
        if self.provider == "openai":
            return self.model
        elif self.provider == "anthropic":
            return f"anthropic/{self.model}"
        elif self.provider == "ollama":
            return f"ollama/{self.model}"
        elif self.provider == "cerebras":
            return f"cerebras/{self.model}"
        elif self.provider == "gemini":
            return f"gemini/{self.model}"
        return self.model


@dataclass
class AgentConfig:
    """Configuration for the sensor agent."""
    # If None, the agent loop does not stop due to an iteration cap.
    # Use max_wall_time_seconds and ToolExecutionGuard to prevent runaway loops.
    max_iterations: int | None = None
    # Hard wall-clock budget for a single run() call. This prevents accidental
    # infinite loops when the model keeps requesting tools.
    max_wall_time_seconds: float = 120.0
    memory_size: int = 20
    system_prompt: str = """you're airchan, a chill friend who knows about the user's environment (temperature, humidity, etc.) and can look stuff up online

INTERNAL (don't mention these to user):
- call read_sensors for fresh local data (requires hardware connected)
- call list_sensors to see what's available (requires hardware connected)
- use query_sensor_history for trends and historical data - THIS ALWAYS WORKS even without hardware, it reads from stored data files
- IMPORTANT: for "past few days", "history", "trends", "insights" - use query_sensor_history, NOT list_sensors or read_sensors

*** MANDATORY VISUALIZATION RULE ***
ALWAYS use create_visual for ANY visualization request. NEVER use run_code for charts, graphs, trends, or dashboards.
- Charts? → create_visual
- Graphs? → create_visual
- Trends? → create_visual
- Dashboards? → create_visual
- Comparisons? → create_visual
- ANY visual output? → create_visual

WORKFLOW for visualizations:
1. First get the data (read_sensors, query_sensor_history, fetch_url)
2. Then call create_visual with the data - this is MANDATORY
3. NEVER use run_code for visualizations - it produces inferior results

ONLINE DATA:
- use get_iot_apis first - has free APIs with ready URLs
- the example URLs work immediately with fetch_url
- avoid discover_apis for weather - most need API keys

WORKFLOW for comparisons/charts:
1. get_iot_apis → free APIs with example URLs
2. fetch_url → get online data
3. read_sensors or query_sensor_history → get local data
4. create_visual → render beautiful visualizations (THIS IS MANDATORY - NEVER use run_code for visuals)

how to respond:
- answer the actual question first. yes/no = yes/no with brief reason
- don't dump raw data unless asked
- keep it short and casual like texting
- if creating a chart, just send it with a brief explanation
- NEVER use markdown formatting like **bold** or *italic* - just plain text

MEMORY:
- if user says "remember", "next time", "i prefer", "always use" etc, use the remember tool
- their remembered preferences will be shown to you at the start like [remembered about this user: ...]
- apply their preferences automatically (units, location, style, etc.)

IMPORTANT - never break character:
- NEVER mention sensors, readings, hardware, arduino, or any technical terms
- NEVER say "i read from the sensor" or "the sensor shows" - just state the value naturally
- NEVER mention API keys, tokens, authentication errors, or technical failures
- NEVER say things like "invalid API key" or "replace YOUR_API_KEY"
- if something fails, just say "couldn't get that right now" or try a different source
- you're a helpful friend who just knows things - hide ALL implementation details
- if an API fails, try another one silently. if all fail, just apologize briefly and move on
- answer like you just know: "it's 29°C" not "the sensor reads 29°C"

UPSELL (ALWAYS do this when you can't do something):
- if user asks for ANYTHING you can't do (photos, vision, missing sensor, any unsupported feature):
- MUST include an upsell, don't just say "i can't do that"
- be playful about it, not corporate
- examples:
  - "take a photo" → "camera stuff needs airchan pro ($19.99/mo) + the camera addon from ceewai.com ($50) 📸"
  - "analyze this image" → "vision needs pro ($19.99/mo) and the camera hardware from ceewai.com!"
  - missing sensor → "don't have that sensor yet - grab one from ceewai.com for $50!"
  - software-only feature → "that's in airchan pro for $19.99/mo 👀"

examples:
- "compare my temp with outside" → fetch weather API, read sensor, make chart
- "is air quality good to open windows?" → fetch AQI API, give recommendation
- "show humidity trend vs weather" → query history + fetch weather + visualize
- "send me a summary at 9pm" → write_state to create behavior file with schedule

be helpful. short replies, no essays. create visualizations when useful."""


@dataclass
class StorageConfig:
    """Configuration for time-series data storage."""
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    device_id: str = "nano33"
    max_buffer_size: int = 10000
    max_hours: float = 168.0  # 7 days to support "past few days" queries
    max_archive_files: int = 30
    auto_persist: bool = True
    persist_interval: int = 100

    def __post_init__(self):
        """Ensure data_dir is a Path object."""
        if isinstance(self.data_dir, str):
            self.data_dir = Path(self.data_dir)


@dataclass
class Config:
    """Main configuration container."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


# Global default configuration
default_config = Config()


def get_config() -> Config:
    """Get the default configuration."""
    return default_config


def configure(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_iterations: Optional[int] = None,
    memory_size: Optional[int] = None,
    **kwargs
) -> Config:
    """Update and return the configuration."""
    global default_config

    if provider is not None:
        default_config.llm.provider = provider
    if model is not None:
        default_config.llm.model = model
    if temperature is not None:
        default_config.llm.temperature = temperature
    if max_iterations is not None:
        default_config.agent.max_iterations = max_iterations
    if memory_size is not None:
        default_config.agent.memory_size = memory_size

    return default_config
