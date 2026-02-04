"""
Telegram Bot Setup using aiogram 3.x

This module creates and configures the Telegram bot with dependency injection
for SensorAgent and SensorManager.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from iot_agent.bot.handlers import router, set_dependencies

if TYPE_CHECKING:
    from iot_agent.hardware.manager import SensorOrchestrator
    from iot_agent.llm.agent import SensorAgent


async def create_bot(
    token: str,
    sensor_agent: SensorAgent,
    sensor_manager: SensorOrchestrator,
) -> tuple[Bot, Dispatcher]:
    """
    Create and configure the Telegram bot with all dependencies.

    Args:
        token: Telegram bot API token
        sensor_agent: The LLM agent for handling queries
        sensor_manager: The hardware sensor manager

    Returns:
        Tuple of (Bot, Dispatcher) ready to run
    """
    # Create bot with HTML parse mode as default
    bot = Bot(
        token=token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    # Create dispatcher
    dp = Dispatcher()

    # Set dependencies for handlers
    set_dependencies(
        sensor_agent=sensor_agent,
        sensor_manager=sensor_manager,
    )

    # Include the router with all handlers
    dp.include_router(router)

    return bot, dp


async def run_bot(bot: Bot, dp: Dispatcher) -> None:
    """
    Run the bot polling loop.

    Args:
        bot: The Bot instance
        dp: The Dispatcher instance

    Note:
        We pass handle_signals=False to start_polling() because signal handling
        is managed by GracefulShutdown in main.py. This ensures that SIGINT/SIGTERM
        signals trigger our custom shutdown logic which calls dp.stop_polling().
    """
    try:
        # Delete any pending updates to start fresh
        await bot.delete_webhook(drop_pending_updates=True)
        # Start polling with handle_signals=False to let main.py manage shutdown
        await dp.start_polling(bot, handle_signals=False)
    finally:
        await bot.session.close()
