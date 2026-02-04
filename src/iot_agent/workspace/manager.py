"""
Workspace Manager - File-based state management for IoT agent.

Manages a structured workspace directory for storing behaviors, metrics,
state files, and execution logs with async file I/O.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import aiofiles
import aiofiles.os
import structlog

if TYPE_CHECKING:
    pass

logger = structlog.get_logger(__name__)


class WorkspaceManager:
    """
    File-based state management system for the IoT agent.

    Manages a workspace directory structure:
        ~/.iot-agent/
        ├── behaviors/    # Scheduled behaviors (markdown with YAML frontmatter)
        ├── metrics/      # Custom metric definitions
        ├── state/        # Key-value state files (per-user subdirectories)
        └── logs/         # Execution logs

    All file operations are async and paths are sanitized to prevent
    directory traversal attacks.
    """

    # Standard directories managed by the workspace
    STANDARD_DIRS = ("behaviors", "metrics", "state", "logs")

    def __init__(self, base_path: Path | None = None) -> None:
        """
        Initialize the workspace manager.

        Args:
            base_path: Root directory for the workspace. Defaults to ~/.iot-agent
        """
        if base_path is None:
            base_path = Path.home() / ".iot-agent"

        self._base_path = base_path.resolve()
        self._log = logger.bind(workspace=str(self._base_path))
        self._log.debug("workspace_manager_initialized", base_path=str(self._base_path))

    @property
    def base_path(self) -> Path:
        """Return the resolved base path of the workspace."""
        return self._base_path

    def _sanitize_path(self, path: str) -> Path | None:
        """
        Sanitize and resolve a path, ensuring it stays within the workspace.

        Args:
            path: Relative path string to sanitize

        Returns:
            Resolved Path object if valid, None if path escapes workspace
        """
        # Normalize the path - remove leading/trailing slashes, normalize separators
        clean_path = path.strip().strip("/\\")

        # Reject empty paths
        if not clean_path:
            self._log.warning("path_sanitization_failed", reason="empty_path", path=path)
            return None

        # Build the full path
        try:
            full_path = (self._base_path / clean_path).resolve()
        except (ValueError, OSError) as e:
            self._log.warning(
                "path_sanitization_failed",
                reason="resolve_error",
                path=path,
                error=str(e)
            )
            return None

        # Ensure the resolved path is within the workspace
        try:
            full_path.relative_to(self._base_path)
        except ValueError:
            self._log.warning(
                "path_sanitization_failed",
                reason="path_escape_attempt",
                path=path,
                resolved=str(full_path)
            )
            return None

        return full_path

    async def ensure_dirs(self) -> None:
        """
        Create the base workspace directories if they don't exist.

        Creates:
            - behaviors/  - Scheduled behavior definitions
            - metrics/    - Custom metric definitions
            - state/      - Key-value state files
            - logs/       - Execution logs
        """
        self._log.debug("ensuring_directories")

        # Create base directory
        try:
            await aiofiles.os.makedirs(self._base_path, exist_ok=True)
        except OSError as e:
            self._log.error(
                "failed_to_create_base_directory",
                path=str(self._base_path),
                error=str(e)
            )
            raise

        # Create standard subdirectories
        for dir_name in self.STANDARD_DIRS:
            dir_path = self._base_path / dir_name
            try:
                await aiofiles.os.makedirs(dir_path, exist_ok=True)
                self._log.debug("directory_ensured", directory=dir_name)
            except OSError as e:
                self._log.error(
                    "failed_to_create_directory",
                    directory=dir_name,
                    path=str(dir_path),
                    error=str(e)
                )
                raise

        self._log.info("workspace_directories_ready", directories=list(self.STANDARD_DIRS))

    async def read(self, path: str) -> str | None:
        """
        Read file content from the workspace.

        Args:
            path: Relative path to the file within the workspace

        Returns:
            File content as string, or None if file doesn't exist or on error
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return None

        try:
            async with aiofiles.open(full_path, mode="r", encoding="utf-8") as f:
                content = await f.read()
            self._log.debug("file_read", path=path, size=len(content))
            return content
        except FileNotFoundError:
            self._log.debug("file_not_found", path=path)
            return None
        except PermissionError as e:
            self._log.warning("file_read_permission_denied", path=path, error=str(e))
            return None
        except OSError as e:
            self._log.error("file_read_error", path=path, error=str(e))
            return None
        except UnicodeDecodeError as e:
            self._log.warning("file_decode_error", path=path, error=str(e))
            return None

    async def write(self, path: str, content: str) -> bool:
        """
        Write content to a file in the workspace.

        Creates parent directories automatically if they don't exist.

        Args:
            path: Relative path to the file within the workspace
            content: Content to write to the file

        Returns:
            True if write succeeded, False on error
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return False

        # Create parent directories if needed
        parent_dir = full_path.parent
        try:
            await aiofiles.os.makedirs(parent_dir, exist_ok=True)
        except OSError as e:
            self._log.error(
                "failed_to_create_parent_directory",
                path=path,
                parent=str(parent_dir),
                error=str(e)
            )
            return False

        try:
            async with aiofiles.open(full_path, mode="w", encoding="utf-8") as f:
                await f.write(content)
            self._log.debug("file_written", path=path, size=len(content))
            return True
        except PermissionError as e:
            self._log.warning("file_write_permission_denied", path=path, error=str(e))
            return False
        except OSError as e:
            self._log.error("file_write_error", path=path, error=str(e))
            return False

    async def list(self, directory: str) -> list[str]:
        """
        List files and directories in a workspace directory.

        Args:
            directory: Relative path to the directory within the workspace

        Returns:
            List of file/directory names, or empty list if directory doesn't exist
        """
        full_path = self._sanitize_path(directory)
        if full_path is None:
            return []

        try:
            # Check if path is a directory
            if not full_path.is_dir():
                self._log.debug("not_a_directory", path=directory)
                return []

            # Use os.listdir via aiofiles.os.wrap for async operation
            entries = await aiofiles.os.listdir(full_path)

            # Sort for consistent ordering
            entries = sorted(entries)

            self._log.debug("directory_listed", path=directory, count=len(entries))
            return entries
        except FileNotFoundError:
            self._log.debug("directory_not_found", path=directory)
            return []
        except PermissionError as e:
            self._log.warning("directory_list_permission_denied", path=directory, error=str(e))
            return []
        except OSError as e:
            self._log.error("directory_list_error", path=directory, error=str(e))
            return []

    async def delete(self, path: str) -> bool:
        """
        Delete a file from the workspace.

        Args:
            path: Relative path to the file within the workspace

        Returns:
            True if file was deleted, False if file doesn't exist or on error
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return False

        try:
            # Only delete files, not directories (for safety)
            if full_path.is_dir():
                self._log.warning("delete_rejected_directory", path=path)
                return False

            await aiofiles.os.remove(full_path)
            self._log.debug("file_deleted", path=path)
            return True
        except FileNotFoundError:
            self._log.debug("file_not_found_for_delete", path=path)
            return False
        except PermissionError as e:
            self._log.warning("file_delete_permission_denied", path=path, error=str(e))
            return False
        except OSError as e:
            self._log.error("file_delete_error", path=path, error=str(e))
            return False

    async def exists(self, path: str) -> bool:
        """
        Check if a path exists in the workspace.

        Args:
            path: Relative path to check within the workspace

        Returns:
            True if path exists (file or directory), False otherwise
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return False

        try:
            exists = await aiofiles.os.path.exists(full_path)
            self._log.debug("path_existence_checked", path=path, exists=exists)
            return exists
        except OSError as e:
            self._log.error("path_existence_check_error", path=path, error=str(e))
            return False

    async def is_file(self, path: str) -> bool:
        """
        Check if a path is a file in the workspace.

        Args:
            path: Relative path to check within the workspace

        Returns:
            True if path is a file, False otherwise
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return False

        try:
            return await aiofiles.os.path.isfile(full_path)
        except OSError as e:
            self._log.error("is_file_check_error", path=path, error=str(e))
            return False

    async def is_dir(self, path: str) -> bool:
        """
        Check if a path is a directory in the workspace.

        Args:
            path: Relative path to check within the workspace

        Returns:
            True if path is a directory, False otherwise
        """
        full_path = self._sanitize_path(path)
        if full_path is None:
            return False

        try:
            return await aiofiles.os.path.isdir(full_path)
        except OSError as e:
            self._log.error("is_dir_check_error", path=path, error=str(e))
            return False

    def get_absolute_path(self, path: str) -> Path | None:
        """
        Get the absolute path for a relative workspace path.

        Useful when external tools need the full filesystem path.

        Args:
            path: Relative path within the workspace

        Returns:
            Absolute Path object, or None if path is invalid
        """
        return self._sanitize_path(path)
