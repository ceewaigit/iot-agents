# Bot module for Telegram integration
from iot_agent.bot.app import create_bot, run_bot
from iot_agent.bot.handlers import router, set_dependencies
from iot_agent.bot.registry import (
    get_bot,
    register_bot,
    send_message,
    send_photo,
    unregister_bot,
)

__all__ = [
    "create_bot",
    "run_bot",
    "router",
    "set_dependencies",
    # Registry exports for proactive messaging
    "register_bot",
    "get_bot",
    "unregister_bot",
    "send_message",
    "send_photo",
]
