"""
Bot Registry - Singleton for proactive messaging.

This module provides a global registry for the Telegram bot instance,
allowing components like the heartbeat loop to send proactive messages
to users without having direct access to message handlers.

Usage:
    # At startup (in create_bot or main)
    from iot_agent.bot.registry import register_bot
    register_bot(bot)

    # From anywhere (heartbeat, scheduler, etc.)
    from iot_agent.bot.registry import send_message
    await send_message(user_id, "Alert: Temperature too high!")
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import structlog
from aiogram import Bot
from aiogram.enums import ParseMode
from aiogram.types import BufferedInputFile

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()

# Global singleton pattern
_bot_instance: Bot | None = None


def register_bot(bot: Bot) -> None:
    """
    Register the bot instance at startup.

    This should be called once during application initialization,
    typically in create_bot() or main().

    Args:
        bot: The aiogram Bot instance to register
    """
    global _bot_instance
    _bot_instance = bot
    logger.info("Bot registered in registry", bot_id=id(bot))


def get_bot() -> Bot | None:
    """
    Get the registered bot instance.

    Returns:
        The registered Bot instance, or None if not registered
    """
    return _bot_instance


def unregister_bot() -> None:
    """
    Unregister the bot instance.

    Call this during shutdown to clean up the registry.
    """
    global _bot_instance
    if _bot_instance is not None:
        logger.info("Bot unregistered from registry")
        _bot_instance = None


async def send_message(
    user_id: int,
    text: str,
    images: list[bytes] | None = None,
) -> bool:
    """
    Send a proactive message to a user with optional images.

    This function allows sending messages outside of the normal
    message handler context, useful for:
    - Scheduled alerts
    - Heartbeat notifications
    - Threshold alerts
    - System status updates

    Args:
        user_id: Telegram user ID to send to
        text: Message text (supports HTML formatting)
        images: Optional list of image bytes (PNG) to send as photos

    Returns:
        True if message (and all images) sent successfully, False otherwise

    Example:
        # Simple text message
        await send_message(123456, "Temperature alert: 35°C!")

        # Message with HTML formatting
        await send_message(123456, "<b>Alert:</b> Temperature <code>35°C</code>")

        # Message with images
        chart_png = generate_chart()
        await send_message(123456, "Here's your hourly report:", images=[chart_png])
    """
    bot = get_bot()
    if bot is None:
        logger.warning(
            "Cannot send message: bot not registered",
            user_id=user_id,
        )
        return False

    try:
        # Send the text message with HTML parse mode, with fallback escaping
        try:
            await bot.send_message(
                chat_id=user_id,
                text=text,
                parse_mode=ParseMode.HTML,
            )
        except Exception as e:
            # If Telegram rejects entities, retry with escaped text
            if "can't parse entities" in str(e).lower():
                await bot.send_message(
                    chat_id=user_id,
                    text=html.escape(text),
                    parse_mode=ParseMode.HTML,
                )
            else:
                raise
        logger.debug(
            "Sent proactive message",
            user_id=user_id,
            text_length=len(text),
        )

        # Send images if provided
        if images:
            for idx, image_data in enumerate(images):
                success = await send_photo(
                    user_id=user_id,
                    photo=image_data,
                )
                if not success:
                    logger.warning(
                        "Failed to send image in sequence",
                        user_id=user_id,
                        image_index=idx,
                        total_images=len(images),
                    )
                    # Continue sending remaining images even if one fails

        return True

    except Exception as e:
        logger.error(
            "Failed to send proactive message",
            user_id=user_id,
            error=str(e),
            error_type=type(e).__name__,
        )
        return False


async def send_photo(
    user_id: int,
    photo: bytes | BufferedInputFile,
    caption: str | None = None,
) -> bool:
    """
    Send a photo to a user.

    Args:
        user_id: Telegram user ID to send to
        photo: Photo data as bytes or BufferedInputFile
        caption: Optional caption for the photo (supports HTML)

    Returns:
        True if sent successfully, False otherwise

    Example:
        # Send from bytes
        with open("chart.png", "rb") as f:
            await send_photo(123456, f.read(), caption="Temperature chart")

        # Send with BufferedInputFile
        photo = BufferedInputFile(png_bytes, filename="report.png")
        await send_photo(123456, photo)
    """
    bot = get_bot()
    if bot is None:
        logger.warning(
            "Cannot send photo: bot not registered",
            user_id=user_id,
        )
        return False

    try:
        # Convert bytes to BufferedInputFile if needed
        if isinstance(photo, bytes):
            photo = BufferedInputFile(photo, filename="image.png")

        try:
            await bot.send_photo(
                chat_id=user_id,
                photo=photo,
                caption=caption,
                parse_mode=ParseMode.HTML if caption else None,
            )
        except Exception as e:
            if caption and "can't parse entities" in str(e).lower():
                await bot.send_photo(
                    chat_id=user_id,
                    photo=photo,
                    caption=html.escape(caption),
                    parse_mode=ParseMode.HTML,
                )
            else:
                raise
        logger.debug(
            "Sent proactive photo",
            user_id=user_id,
            has_caption=caption is not None,
        )
        return True

    except Exception as e:
        logger.error(
            "Failed to send proactive photo",
            user_id=user_id,
            error=str(e),
            error_type=type(e).__name__,
        )
        return False


async def send_document(
    user_id: int,
    document: bytes | BufferedInputFile,
    filename: str = "document",
    caption: str | None = None,
) -> bool:
    """
    Send a document to a user.

    Args:
        user_id: Telegram user ID to send to
        document: Document data as bytes or BufferedInputFile
        filename: Filename for the document (used when document is bytes)
        caption: Optional caption for the document (supports HTML)

    Returns:
        True if sent successfully, False otherwise
    """
    bot = get_bot()
    if bot is None:
        logger.warning(
            "Cannot send document: bot not registered",
            user_id=user_id,
        )
        return False

    try:
        # Convert bytes to BufferedInputFile if needed
        if isinstance(document, bytes):
            document = BufferedInputFile(document, filename=filename)

        try:
            await bot.send_document(
                chat_id=user_id,
                document=document,
                caption=caption,
                parse_mode=ParseMode.HTML if caption else None,
            )
        except Exception as e:
            if caption and "can't parse entities" in str(e).lower():
                await bot.send_document(
                    chat_id=user_id,
                    document=document,
                    caption=html.escape(caption),
                    parse_mode=ParseMode.HTML,
                )
            else:
                raise
        logger.debug(
            "Sent proactive document",
            user_id=user_id,
            filename=filename,
            has_caption=caption is not None,
        )
        return True

    except Exception as e:
        logger.error(
            "Failed to send proactive document",
            user_id=user_id,
            error=str(e),
            error_type=type(e).__name__,
        )
        return False
