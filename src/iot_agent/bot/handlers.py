"""
Telegram Bot Message Handlers using aiogram 3.x

This module contains all message handlers for the IoT Agent Telegram bot.
Features:
- Command handlers (/start, /help, /status, /sensors)
- Text message handler with LLM integration
- Continuous typing indicator while waiting for LLM
- Per-user conversation context
- Graceful error handling
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import html
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from aiogram import F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import BufferedInputFile, FSInputFile, Message

if TYPE_CHECKING:
    from iot_agent.hardware.manager import SensorOrchestrator
    from iot_agent.llm.agent import SensorAgent

logger = structlog.get_logger()

# Create router for all handlers
router = Router(name="main_router")

# Module-level storage for dependencies and conversation context
_sensor_agent: SensorAgent | None = None
_sensor_manager: SensorOrchestrator | None = None
_conversations: dict[int, list[tuple[str, str]]] = defaultdict(list)
_max_context_messages = 20

# User memory/notes storage
_user_notes: dict[int, list[str]] = defaultdict(list)
_notes_file = Path("./data/user_notes.json")

# Context variable for current user (for async tool handlers)
current_user_id: contextvars.ContextVar[int] = contextvars.ContextVar('current_user_id')

# Per-user asyncio locks to prevent race conditions
_user_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)


def _load_notes() -> None:
    """Load user notes from disk."""
    global _user_notes
    if _notes_file.exists():
        try:
            with open(_notes_file) as f:
                data = json.load(f)
                _user_notes = defaultdict(list, {int(k): v for k, v in data.items()})
        except Exception as e:
            logger.warning(f"Failed to load notes: {e}")


def _save_notes() -> None:
    """Save user notes to disk."""
    try:
        _notes_file.parent.mkdir(parents=True, exist_ok=True)
        with open(_notes_file, "w") as f:
            json.dump({str(k): v for k, v in _user_notes.items()}, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save notes: {e}")


def add_user_note(user_id: int, note: str) -> None:
    """Add a note for a user."""
    _user_notes[user_id].append(note)
    _save_notes()


def get_user_notes(user_id: int) -> list[str]:
    """Get all notes for a user."""
    return _user_notes[user_id]


# Load notes on module import
_load_notes()


def set_dependencies(
    sensor_agent: SensorAgent,
    sensor_manager: SensorOrchestrator,
) -> None:
    """
    Set the dependencies for handlers.

    Args:
        sensor_agent: The LLM agent for processing messages
        sensor_manager: The hardware sensor manager
    """
    global _sensor_agent, _sensor_manager
    _sensor_agent = sensor_agent
    _sensor_manager = sensor_manager


def get_conversation(user_id: int) -> list[tuple[str, str]]:
    """Get conversation history for a user."""
    return _conversations[user_id]


def add_to_conversation(user_id: int, role: str, content: str) -> None:
    """Add a message to user's conversation history."""
    _conversations[user_id].append((role, content))
    # Trim if too long
    if len(_conversations[user_id]) > _max_context_messages:
        _conversations[user_id] = _conversations[user_id][-_max_context_messages:]


def clear_conversation(user_id: int) -> None:
    """Clear conversation history for a user."""
    _conversations[user_id] = []


def strip_markdown(text: str) -> str:
    """
    Strip markdown formatting from text for clean Telegram display.

    Removes **bold**, *italic*, `code`, and other markdown syntax
    that doesn't render properly with HTML parse mode.
    """
    import re

    # Remove Markdown images entirely: ![alt](url)
    text = re.sub(r'!\[([^\]]*?)\]\(([^)]+?)\)', '', text)
    # Convert Markdown links to just their text: [text](url) -> text
    text = re.sub(r'\[([^\]]+?)\]\(([^)]+?)\)', r'\1', text)

    # Remove **bold** -> bold
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    # Remove *italic* -> italic (but not bullet points)
    text = re.sub(r'(?<!\n)\*([^\*\n]+?)\*(?!\*)', r'\1', text)
    # Remove `code` -> code
    text = re.sub(r'`([^`]+?)`', r'\1', text)
    # Remove ```code blocks``` -> code
    text = re.sub(r'```[\w]*\n?(.*?)```', r'\1', text, flags=re.DOTALL)

    return text


async def _run_agent_and_reply(message: Message, user_id: int, query: str) -> None:
    """Run the agent for a user query and send the reply (plus any tool images)."""
    if _sensor_agent is None:
        await answer_plain(message, "still initializing, try again in a sec")
        return

    # No intermittent status messages - just use typing indicator
    # The typing indicator is maintained by maintain_typing_indicator()

    try:
        # Set current user context for tools (like remember)
        current_user_id.set(user_id)

        # Build message with user's remembered notes if any
        user_notes = get_user_notes(user_id)
        final_query = query
        if user_notes:
            notes_context = "remembered about this user: " + "; ".join(user_notes)
            final_query = f"[{notes_context}]\n\n{query}"

        agent_response = await _sensor_agent.run(final_query)
        response = agent_response.content

        # Keep lightweight image/tool diagnostics (useful when tools generate images)
        await logger.ainfo(
            "Agent response received",
            user_id=user_id,
            iterations=getattr(agent_response, "iterations", None),
            num_tool_calls=len(getattr(agent_response, "tool_calls_made", []) or []),
            num_images=len(getattr(agent_response, "images", []) or []),
            tool_names=[tc.get("name") for tc in (getattr(agent_response, "tool_calls_made", []) or []) if isinstance(tc, dict)],
        )

        # Add assistant response to context
        add_to_conversation(user_id, "assistant", response)

        # Check tool results for images and videos and send them
        await send_media_from_tool_results(message, agent_response.tool_calls_made)

        clean_response = strip_markdown(response)
        await send_long_message(message, clean_response)

        await logger.ainfo(
            "Sent response",
            user_id=user_id,
            response_length=len(response),
        )

    finally:
        pass  # Typing indicator is handled by the caller


async def maintain_typing_indicator(
    message: Message,
    stop_event: asyncio.Event,
    interval: float = 4.0,
) -> None:
    """
    Continuously send typing indicator until stop_event is set.

    Telegram typing indicator expires after ~5 seconds, so we refresh it
    every 4 seconds to keep it visible during long operations.

    Args:
        message: The message to respond to (for chat_id)
        stop_event: Event to signal when to stop
        interval: Seconds between typing indicator refreshes
    """
    try:
        while not stop_event.is_set():
            await message.bot.send_chat_action(
                chat_id=message.chat.id,
                action=ChatAction.TYPING,
            )
            # Wait for interval or until stop_event is set
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
    except asyncio.CancelledError:
        pass
    except Exception as e:
        # Log but don't fail - typing indicator is not critical
        await logger.adebug("Typing indicator error", error=str(e))


async def answer_plain(message: Message, text: str) -> None:
    """Send a message without Telegram HTML/Markdown entity parsing."""
    await message.answer(html.escape(text), parse_mode=ParseMode.HTML)


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Handle /start command - welcome message."""
    welcome_text = """hey! i'm airchan, im a very sensitive guy

ask me stuff like:
- "what's the temperature?"
- "compare my room temp with outside"
- "is the air quality good?"

/help for more, or just ask away""".strip()

    await answer_plain(message, welcome_text)
    await logger.ainfo(
        "User started bot",
        user_id=message.from_user.id if message.from_user else None,
        chat_id=message.chat.id,
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Handle /help command - list capabilities."""
    help_text = """commands:
/status - sensor connection status
/sensors - list available sensors
/reset - clear conversation

just ask me things:
- "what's the temp?" - current readings
- "temp trend last hour" - history
- "compare my temp with outside" - i'll fetch weather data and make charts
- "is air quality ok?" - i'll check online

i remember context so follow-up questions work""".strip()

    await answer_plain(message, help_text)


def _is_mock_mode() -> bool:
    """Check if the sensor manager is running in mock mode (no real hardware)."""
    if _sensor_manager is None:
        return True
    # Check if the underlying client is a MockHardwareClient
    client = getattr(_sensor_manager, '_client', None)
    if client is None:
        return True
    return type(client).__name__ == 'MockHardwareClient'


def _get_hardware_status_message() -> str:
    """Get a user-friendly message about hardware status when not connected."""
    return """no hardware connected

i can't read real sensor data right now. things to check:
- is your arduino/sensor board plugged in?
- is the correct serial port configured?
- is another app (like serial monitor) using the port?

you can still ask me general questions, fetch weather/air quality data, or run code!"""


@router.message(Command("status"))
async def cmd_status(message: Message) -> None:
    """Handle /status command - show sensor connection status."""
    if _sensor_manager is None:
        await answer_plain(message, "sensor manager not initialized")
        return

    try:
        # Get connection status from sensor manager
        status = await _sensor_manager.get_status()
        is_mock = _is_mock_mode()

        if status.get("connected", False) and not is_mock:
            connection_info = status.get("connection_info", "Unknown")
            last_update = status.get("last_update", "N/A")
            active_sensors = status.get("active_sensors", 0)
            polling = status.get("polling_interval", 60)

            status_text = f"""connected

{connection_info}
last update: {last_update}
{active_sensors} sensors active, polling every {polling}s"""
        elif is_mock:
            status_text = _get_hardware_status_message()
        else:
            status_text = """disconnected

no sensors found - check your hardware connections"""

        await answer_plain(message, status_text.strip())

    except Exception as e:
        await logger.aerror("Error getting sensor status", error=str(e))
        await answer_plain(message, f"error checking status: {str(e)}")


@router.message(Command("sensors"))
async def cmd_sensors(message: Message) -> None:
    """Handle /sensors command - list available sensors."""
    if _sensor_manager is None:
        await answer_plain(message, "sensor manager not initialized")
        return

    try:
        # Check if we're in mock mode first
        if _is_mock_mode():
            await answer_plain(message, _get_hardware_status_message())
            return

        # Get list of sensors from manager
        sensors = await _sensor_manager.list_sensors()

        if not sensors:
            await answer_plain(message, "no sensors found - check your hardware")
            return

        # Build sensor list
        sensor_lines = []
        for sensor in sensors:
            name = sensor.get("name", "Unknown")
            sensor_type = sensor.get("type", "Unknown")
            unit = sensor.get("unit", "")
            active = sensor.get("active", False)
            last_value = sensor.get("last_value")

            status = "active" if active else "inactive"
            value_str = f"{last_value} {unit}" if last_value is not None else "n/a"

            sensor_lines.append(f"{name} ({sensor_type}): {value_str} [{status}]")

        sensor_text = "sensors:\n" + "\n".join(sensor_lines)
        await answer_plain(message, sensor_text)

    except Exception as e:
        await logger.aerror("Error listing sensors", error=str(e))
        await answer_plain(message, f"error listing sensors: {str(e)}")


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    """Handle /reset command - clear conversation history."""
    if message.from_user:
        clear_conversation(message.from_user.id)
        await answer_plain(message, "cleared! fresh start")
    else:
        await answer_plain(message, "couldn't identify user")


@router.message(F.text)
async def handle_text_message(message: Message) -> None:
    """
    Handle all text messages - send to SensorAgent for processing.

    This handler:
    1. Shows continuous typing indicator while waiting for LLM
    2. Sends status messages when tools are called (e.g., "checking online...")
    3. Maintains conversation context per user
    4. Handles errors gracefully
    """
    if not message.text or not message.from_user:
        return

    if _sensor_agent is None:
        await answer_plain(message, "still initializing, try again in a sec")
        return

    user_id = message.from_user.id

    # Acquire per-user lock to prevent race conditions
    async with _user_locks[user_id]:
        await logger.ainfo(
            "Received message",
            user_id=user_id,
            text=message.text[:100],  # Log first 100 chars only
        )

        # Add user message to context
        add_to_conversation(user_id, "user", message.text)

        # Create stop event for typing indicator
        stop_typing = asyncio.Event()

        # Start typing indicator task
        typing_task = asyncio.create_task(
            maintain_typing_indicator(message, stop_typing)
        )

        try:
            await _run_agent_and_reply(message, user_id, message.text)

        except asyncio.CancelledError:
            await logger.awarning("Message processing cancelled", user_id=user_id)
            await answer_plain(message, "request cancelled, try again")

        except Exception as e:
            await logger.aerror(
                "Error processing message",
                user_id=user_id,
                error=str(e),
                exc_info=True,
            )
            await answer_plain(message, f"oops something went wrong: {str(e)}")

        finally:
            # Stop typing indicator
            stop_typing.set()
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass


@router.message(F.photo)
async def handle_photo_message(message: Message) -> None:
    """Handle photo messages (often sent with a captioned question)."""
    if not message.from_user:
        return

    if _sensor_agent is None:
        await answer_plain(message, "still initializing, try again in a sec")
        return

    user_id = message.from_user.id
    caption = (message.caption or "").strip()

    async with _user_locks[user_id]:
        await logger.ainfo(
            "Received photo",
            user_id=user_id,
            has_caption=bool(caption),
            caption_preview=caption[:100] if caption else None,
        )

        # Add to context as a user message; the agent can't see images, but keeps the question.
        add_to_conversation(user_id, "user", caption or "[sent a photo]")

        if not caption:
            await answer_plain(message, "got it — what do you want me to look for in this photo?")
            return

        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(maintain_typing_indicator(message, stop_typing))

        try:
            query = f"[user attached a photo]\n\n{caption}"
            await _run_agent_and_reply(message, user_id, query)
        except asyncio.CancelledError:
            await logger.awarning("Photo processing cancelled", user_id=user_id)
            await answer_plain(message, "request cancelled, try again")
        except Exception as e:
            await logger.aerror(
                "Error processing photo message",
                user_id=user_id,
                error=str(e),
                exc_info=True,
            )
            await answer_plain(message, f"oops something went wrong: {str(e)}")
        finally:
            stop_typing.set()
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass


async def send_media_from_tool_results(
    message: Message,
    tool_calls_made: list[dict],
) -> None:
    """
    Check tool results for images and videos and send them via Telegram.

    Looks for:
    - Images: 'image_path', 'image_base64', or 'images' array
    - Videos: 'video_path', 'video_base64', or 'videos' array

    For images array, items should have:
        - "data": base64 encoded image
        - "format": "png" or "jpg" (default: "png")

    For videos array, items should have:
        - "data": base64 encoded video
        - "format": "mp4" or "webm" (default: "mp4")

    Args:
        message: The message to reply to
        tool_calls_made: List of tool call dicts with 'result' field
    """
    # Log at INFO level so this is visible in production
    await logger.ainfo(
        "[MEDIA DEBUG] send_media_from_tool_results called",
        num_tool_calls=len(tool_calls_made) if tool_calls_made else 0,
    )

    if not tool_calls_made:
        await logger.ainfo("[MEDIA DEBUG] No tool_calls_made to process - returning early")
        return

    for tool_call in tool_calls_made:
        tool_name = tool_call.get("name", "unknown")
        result = tool_call.get("result")

        await logger.adebug(
            "Processing tool_call",
            tool_name=tool_name,
            result_type=type(result).__name__,
            result_keys=list(result.keys()) if isinstance(result, dict) else None,
        )

        if not isinstance(result, dict):
            await logger.adebug(
                "Skipping tool_call - result is not a dict",
                tool_name=tool_name,
                result_type=type(result).__name__,
            )
            continue

        image_path = result.get("image_path")
        image_base64 = result.get("image_base64")
        images = result.get("images")

        video_path = result.get("video_path")
        video_base64 = result.get("video_base64")
        videos = result.get("videos")

        # Log at INFO for visibility in production
        await logger.ainfo(
            "[MEDIA DEBUG] Checking for images/videos in tool result",
            tool_name=tool_name,
            has_image_path=image_path is not None,
            has_image_base64=image_base64 is not None,
            has_images_array=images is not None,
            images_array_length=len(images) if isinstance(images, list) else None,
            has_video_path=video_path is not None,
            has_video_base64=video_base64 is not None,
            has_videos_array=videos is not None,
            videos_array_length=len(videos) if isinstance(videos, list) else None,
        )

        try:
            if image_path and os.path.exists(image_path):
                # Send image from file path
                photo = FSInputFile(image_path)
                await message.answer_photo(photo)
                await logger.ainfo(
                    "Sent image from file",
                    user_id=message.from_user.id if message.from_user else None,
                    image_path=image_path,
                )
                # Clean up temp file after sending
                try:
                    os.remove(image_path)
                    await logger.adebug("Cleaned up temp image file", path=image_path)
                except OSError as e:
                    await logger.awarning(
                        "Failed to clean up temp image file",
                        path=image_path,
                        error=str(e),
                    )

            elif image_base64:
                # Send image from base64 data
                image_data = base64.b64decode(image_base64)
                photo = BufferedInputFile(image_data, filename="chart.png")
                await message.answer_photo(photo)
                await logger.ainfo(
                    "Sent image from base64",
                    user_id=message.from_user.id if message.from_user else None,
                    data_size=len(image_data),
                )

            # Handle images array from run_code tool
            if images and isinstance(images, list):
                await logger.ainfo(
                    "[IMAGE DEBUG] Processing images array from run_code",
                    tool_name=tool_name,
                    num_images=len(images),
                )
                for idx, img in enumerate(images):
                    await logger.adebug(
                        "Processing image from array",
                        tool_name=tool_name,
                        image_index=idx,
                        img_type=type(img).__name__,
                        img_keys=list(img.keys()) if isinstance(img, dict) else None,
                    )
                    if not isinstance(img, dict):
                        await logger.adebug(
                            "Skipping image - not a dict",
                            tool_name=tool_name,
                            image_index=idx,
                        )
                        continue
                    img_data_b64 = img.get("data")
                    if not img_data_b64:
                        await logger.adebug(
                            "Skipping image - no 'data' field",
                            tool_name=tool_name,
                            image_index=idx,
                            available_keys=list(img.keys()),
                        )
                        continue
                    img_format = img.get("format", "png")
                    figure_num = img.get("figure_num", idx + 1)
                    image_data = base64.b64decode(img_data_b64)
                    await logger.adebug(
                        "About to send image",
                        tool_name=tool_name,
                        image_index=idx,
                        figure_num=figure_num,
                        format=img_format,
                        data_size_bytes=len(image_data),
                    )
                    photo = BufferedInputFile(
                        image_data, filename=f"figure_{figure_num}.{img_format}"
                    )
                    await message.answer_photo(photo)
                    await logger.ainfo(
                        "Sent image from images array",
                        user_id=message.from_user.id if message.from_user else None,
                        figure_num=figure_num,
                        data_size=len(image_data),
                    )
            elif images is not None:
                await logger.adebug(
                    "images field exists but is not a list",
                    tool_name=tool_name,
                    images_type=type(images).__name__,
                )

            # Handle video_path - send video from file
            if video_path and os.path.exists(video_path):
                suffix = Path(video_path).suffix.lower().lstrip(".")
                video_file = FSInputFile(video_path)
                if suffix == "gif":
                    await message.answer_animation(video_file)
                else:
                    await message.answer_video(video_file)
                await logger.ainfo(
                    "Sent video from file",
                    user_id=message.from_user.id if message.from_user else None,
                    video_path=video_path,
                )
                # Clean up temp file after sending
                try:
                    os.remove(video_path)
                    await logger.adebug("Cleaned up temp video file", path=video_path)
                except OSError as e:
                    await logger.awarning(
                        "Failed to clean up temp video file",
                        path=video_path,
                        error=str(e),
                    )

            # Handle video_base64 - send video from base64 data
            elif video_base64:
                video_data = base64.b64decode(video_base64)
                vid_format = result.get("format", "mp4")
                video_file = BufferedInputFile(video_data, filename=f"visualization.{vid_format}")
                if vid_format == "gif":
                    await message.answer_animation(video_file)
                else:
                    await message.answer_video(video_file)
                await logger.ainfo(
                    "Sent video from base64",
                    user_id=message.from_user.id if message.from_user else None,
                    data_size=len(video_data),
                )

            # Handle videos array (similar to images array)
            if videos and isinstance(videos, list):
                await logger.ainfo(
                    "[VIDEO DEBUG] Processing videos array",
                    tool_name=tool_name,
                    num_videos=len(videos),
                )
                for idx, vid in enumerate(videos):
                    await logger.adebug(
                        "Processing video from array",
                        tool_name=tool_name,
                        video_index=idx,
                        vid_type=type(vid).__name__,
                        vid_keys=list(vid.keys()) if isinstance(vid, dict) else None,
                    )
                    if not isinstance(vid, dict):
                        await logger.adebug(
                            "Skipping video - not a dict",
                            tool_name=tool_name,
                            video_index=idx,
                        )
                        continue
                    vid_data_b64 = vid.get("data")
                    if not vid_data_b64:
                        await logger.adebug(
                            "Skipping video - no 'data' field",
                            tool_name=tool_name,
                            video_index=idx,
                            available_keys=list(vid.keys()),
                        )
                        continue
                    vid_format = vid.get("format", "mp4")
                    video_num = idx + 1
                    video_data = base64.b64decode(vid_data_b64)
                    await logger.adebug(
                        "About to send video",
                        tool_name=tool_name,
                        video_index=idx,
                        video_num=video_num,
                        format=vid_format,
                        data_size_bytes=len(video_data),
                    )
                    video_file = BufferedInputFile(
                        video_data, filename=f"visualization_{video_num}.{vid_format}"
                    )
                    if vid_format == "gif":
                        await message.answer_animation(video_file)
                    else:
                        await message.answer_video(video_file)
                    await logger.ainfo(
                        "Sent video from videos array",
                        user_id=message.from_user.id if message.from_user else None,
                        video_num=video_num,
                        data_size=len(video_data),
                    )
            elif videos is not None:
                await logger.adebug(
                    "videos field exists but is not a list",
                    tool_name=tool_name,
                    videos_type=type(videos).__name__,
                )

            # Handle html_outputs from run_code tool (log only - Telegram can't display HTML)
            html_outputs = result.get("html_outputs")
            if html_outputs and isinstance(html_outputs, list):
                await logger.ainfo(
                    "[HTML DEBUG] HTML outputs found in tool result",
                    tool_name=tool_name,
                    num_html_outputs=len(html_outputs),
                )
                for idx, html_output in enumerate(html_outputs):
                    if not isinstance(html_output, dict):
                        continue
                    title = html_output.get("title", f"Visualization {idx + 1}")
                    library = html_output.get("library", "unknown")
                    figure_num = html_output.get("figure_num", idx + 1)
                    await logger.ainfo(
                        "[HTML DEBUG] HTML visualization generated",
                        tool_name=tool_name,
                        title=title,
                        library=library,
                        figure_num=figure_num,
                        data_size=len(html_output.get("data", "")),
                    )
                # Optionally notify user that HTML visualization was generated
                if len(html_outputs) > 0:
                    html_count = len(html_outputs)
                    html_msg = (
                        f"(generated {html_count} interactive visualization"
                        f"{'s' if html_count > 1 else ''} - "
                        "HTML format, saved locally)"
                    )
                    await answer_plain(message, html_msg)

        except Exception as e:
            await logger.aerror(
                "Error sending media (image/video)",
                error=str(e),
                tool_name=tool_call.get("name"),
            )


# Backwards compatibility alias
send_images_from_tool_results = send_media_from_tool_results


def split_into_chat_chunks(
    text: str,
    target_length: int = 100,
    max_length: int = 200,
) -> list[str]:
    """
    Split text into natural chat-sized chunks for a conversational feel.

    Splits on:
    1. Double newlines (paragraph breaks)
    2. Single newlines
    3. Sentence boundaries (. ! ?)
    4. Clause boundaries (, ; :)
    5. Word boundaries (spaces)

    Args:
        text: The text to split
        target_length: Ideal chunk length (~100 chars)
        max_length: Maximum chunk length before forcing a split

    Returns:
        List of text chunks suitable for chat messages
    """
    if not text or not text.strip():
        return []

    chunks: list[str] = []

    # First, split on double newlines (paragraphs)
    paragraphs = text.split("\n\n")

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If paragraph is short enough, keep it as one chunk
        if len(para) <= target_length:
            chunks.append(para)
            continue

        # Split longer paragraphs on single newlines
        lines = para.split("\n")
        current_chunk = ""

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # If adding this line would exceed target, finalize current chunk
            if current_chunk and len(current_chunk) + len(line) + 1 > target_length:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            # If single line is too long, split it further
            if len(line) > target_length:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""

                # Split long line on sentence boundaries
                remaining = line
                while remaining:
                    if len(remaining) <= target_length:
                        current_chunk = remaining
                        break

                    # Find best split point
                    split_point = _find_split_point(remaining, target_length, max_length)
                    chunk_text = remaining[:split_point].strip()
                    if chunk_text:
                        chunks.append(chunk_text)
                    remaining = remaining[split_point:].strip()
            else:
                # Add line to current chunk
                if current_chunk:
                    current_chunk += " " + line
                else:
                    current_chunk = line

        # Don't forget the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())

    # Filter out empty chunks and return
    return [c for c in chunks if c.strip()]


def _find_split_point(text: str, target: int, max_len: int) -> int:
    """
    Find the best point to split text, preferring natural boundaries.

    Priority:
    1. Sentence end (. ! ?) near target
    2. Clause boundary (, ; :) near target
    3. Word boundary (space) near target
    4. Force split at max_len if nothing found

    Args:
        text: Text to find split point in
        target: Target split position
        max_len: Maximum position before forcing split

    Returns:
        Index to split at
    """
    if len(text) <= target:
        return len(text)

    search_region = text[:max_len]

    # Look for sentence boundaries near target (prefer slightly before)
    for punct in [". ", "! ", "? "]:
        # Search backwards from target first
        idx = search_region.rfind(punct, 0, target + 20)
        if idx > target // 2:  # Don't split too early
            return idx + 1  # Include the punctuation

    # Look for clause boundaries
    for punct in [", ", "; ", ": "]:
        idx = search_region.rfind(punct, 0, target + 20)
        if idx > target // 2:
            return idx + 1

    # Fall back to word boundary
    idx = search_region.rfind(" ", 0, target + 10)
    if idx > target // 3:
        return idx + 1

    # Force split at max length as last resort
    return min(max_len, len(text))


async def send_long_message(
    message: Message,
    text: str,
    chunk_size: int = 100,
    simulate_typing: bool = True,
) -> None:
    """
    Send a message as multiple chat-like chunks with typing indicators.

    This creates a more natural, conversational feel by:
    - Splitting text into ~100 char chunks at natural boundaries
    - Showing typing indicator between messages
    - Adding small random delays (0.3-0.5s) to simulate typing

    Args:
        message: The message to reply to
        text: The text to send
        chunk_size: Target size for each chunk (~100 chars)
        simulate_typing: Whether to show typing indicator between messages
    """
    if not text or not text.strip():
        return

    # Split into conversational chunks
    chunks = split_into_chat_chunks(text, target_length=chunk_size)

    if not chunks:
        return

    # If output would spam the chat, attach it as a file instead.
    # (Common when the model tries to dump raw arrays / JSON.)
    max_chunks = 12
    max_lines = 80
    if len(chunks) > max_chunks or text.count("\n") + 1 > max_lines:
        preview_lines = text.splitlines()[:20]
        preview = "\n".join(preview_lines).strip()
        if len(preview_lines) < (text.count("\n") + 1):
            preview = f"{preview}\n\n…(truncated; sent full output as a file)"

        await answer_plain(message, preview)

        try:
            payload = text.encode("utf-8", errors="replace")
            doc = BufferedInputFile(payload, filename="airchan_output.txt")
            await message.answer_document(doc)
        except Exception as e:
            # Fall back to just the preview if document upload fails
            await logger.awarning("Failed to send output as document", error=str(e))

        return

    # Send first chunk immediately
    await answer_plain(message, chunks[0])

    # Send remaining chunks with typing simulation
    for chunk in chunks[1:]:
        if simulate_typing:
            # Show typing indicator
            await message.bot.send_chat_action(
                chat_id=message.chat.id,
                action=ChatAction.TYPING,
            )
            # Random delay between 0.3-0.5 seconds to feel natural
            await asyncio.sleep(random.uniform(0.3, 0.5))

        await answer_plain(message, chunk)
