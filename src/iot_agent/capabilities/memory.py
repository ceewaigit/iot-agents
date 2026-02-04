"""Episodic memory system for learning from task outcomes.

This module implements the Reflexion pattern: verbal self-reflection stored
in long-term memory enables rapid learning from prior mistakes.

Based on: "Reflexion: Language Agents with Verbal Reinforcement Learning"
https://arxiv.org/abs/2303.11366

Key insight: Verbal feedback is more informative than scalar rewards.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import aiosqlite
import asyncio
import json
import logging
import uuid

logger = logging.getLogger(__name__)


@dataclass
class Reflection:
    """A recorded reflection about a task outcome.

    Attributes:
        id: Unique identifier for this reflection.
        task: The original task or query that was attempted.
        task_keywords: Extracted keywords for similarity matching.
        outcome: Result status - "success", "partial", "failure", or "declined".
        reason: Explanation of why this outcome occurred.
        learned: Lesson or insight for handling similar tasks in the future.
        timestamp: When this reflection was recorded.
    """
    id: str
    task: str
    task_keywords: list[str]
    outcome: str
    reason: str
    learned: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        """Convert reflection to dictionary format for serialization."""
        return {
            "id": self.id,
            "task": self.task,
            "task_keywords": self.task_keywords,
            "outcome": self.outcome,
            "reason": self.reason,
            "learned": self.learned,
            "timestamp": self.timestamp.isoformat()
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Reflection":
        """Create a Reflection instance from a dictionary.

        Args:
            data: Dictionary containing reflection data.

        Returns:
            A new Reflection instance.
        """
        data = data.copy()
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


class ReflectionMemory:
    """Episodic memory for learning from task outcomes.

    Based on the Reflexion pattern: verbal self-reflection stored in
    long-term memory enables rapid learning from prior mistakes.

    Features:
    - Keyword-based similarity search (fast, no embeddings needed)
    - Verbal reflections for learning (Reflexion pattern)
    - SQLite storage for persistence across sessions
    - Can inform feasibility assessor about past failures

    Usage:
        memory = ReflectionMemory()
        await memory.initialize()

        # Record an outcome
        reflection = await memory.record(
            task="What is the temperature?",
            outcome="success",
            reason="Temperature sensor available and working"
        )

        # Recall similar past tasks
        similar = await memory.recall_similar("Show me the temperature trend")

        # Get failure patterns
        failures = await memory.recall_failures(limit=5)
    """

    # Valid outcome values
    VALID_OUTCOMES = {"success", "partial", "failure", "declined"}

    def __init__(self, db_path: str = "data/reflections.db"):
        """Initialize the reflection memory.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self._initialized = False
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize the SQLite database.

        Creates the database file and tables if they don't exist.
        This method is idempotent and safe to call multiple times.
        """
        async with self._lock:
            if self._initialized:
                return

            # Ensure the data directory exists
            db_dir = Path(self.db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)

            async with aiosqlite.connect(self.db_path) as db:
                await db.execute('''
                    CREATE TABLE IF NOT EXISTS reflections (
                        id TEXT PRIMARY KEY,
                        task TEXT NOT NULL,
                        task_keywords TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        learned TEXT NOT NULL,
                        timestamp TEXT NOT NULL
                    )
                ''')
                await db.execute('''
                    CREATE INDEX IF NOT EXISTS idx_keywords ON reflections(task_keywords)
                ''')
                await db.execute('''
                    CREATE INDEX IF NOT EXISTS idx_outcome ON reflections(outcome)
                ''')
                await db.execute('''
                    CREATE INDEX IF NOT EXISTS idx_timestamp ON reflections(timestamp)
                ''')
                await db.commit()

            self._initialized = True
            logger.info(f"ReflectionMemory initialized with database at {self.db_path}")

    async def record(
        self,
        task: str,
        outcome: str,
        reason: str,
        learned: Optional[str] = None
    ) -> Reflection:
        """Record a task outcome and generate reflection.

        Args:
            task: The original task or query that was attempted.
            outcome: Result status - "success", "partial", "failure", or "declined".
            reason: Explanation of why this outcome occurred.
            learned: Optional explicit lesson (auto-generated if not provided).

        Returns:
            The recorded Reflection instance.

        Raises:
            ValueError: If outcome is not a valid value.
        """
        if not self._initialized:
            await self.initialize()

        if outcome not in self.VALID_OUTCOMES:
            raise ValueError(
                f"Invalid outcome '{outcome}'. Must be one of: {self.VALID_OUTCOMES}"
            )

        keywords = self._extract_keywords(task)

        if learned is None:
            learned = self._generate_reflection(task, outcome, reason)

        reflection = Reflection(
            id=self._generate_id(),
            task=task,
            task_keywords=keywords,
            outcome=outcome,
            reason=reason,
            learned=learned
        )

        await self._save(reflection)
        logger.debug(f"Recorded reflection {reflection.id}: {outcome} - {task[:50]}...")
        return reflection

    async def recall_similar(self, task: str, limit: int = 3) -> list[Reflection]:
        """Find similar past tasks to inform current assessment.

        Uses keyword overlap for similarity (fast, no embeddings needed).
        Prioritizes reflections with higher keyword overlap and more recent timestamps.

        Args:
            task: The current task to find similar reflections for.
            limit: Maximum number of reflections to return.

        Returns:
            List of similar Reflections, ordered by relevance.
        """
        if not self._initialized:
            await self.initialize()

        keywords = self._extract_keywords(task)

        if not keywords:
            return []

        # Load all reflections and score by keyword overlap
        reflections = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                'SELECT * FROM reflections ORDER BY timestamp DESC'
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    # Calculate keyword overlap score
                    overlap = len(set(keywords) & set(reflection.task_keywords))
                    if overlap > 0:
                        reflections.append((overlap, reflection))

        # Sort by overlap (descending), then by timestamp (most recent first)
        reflections.sort(key=lambda x: (-x[0], x[1].timestamp), reverse=False)
        reflections.sort(key=lambda x: x[0], reverse=True)

        return [r[1] for r in reflections[:limit]]

    async def find_similar_failures(self, task: str, limit: int = 3) -> list[dict]:
        """Find similar past failures to inform feasibility assessment.

        This method is specifically for the FeasibilityAssessor to check if
        similar tasks have failed before. Returns dictionaries with 'reason'
        key for compatibility with the assessor.

        Args:
            task: The current task to find similar failures for.
            limit: Maximum number of failures to return.

        Returns:
            List of dictionaries with 'task', 'reason', and 'learned' keys.
        """
        if not self._initialized:
            await self.initialize()

        keywords = self._extract_keywords(task)

        if not keywords:
            return []

        # Load failures and score by keyword overlap
        failures = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                '''SELECT * FROM reflections
                   WHERE outcome = ?
                   ORDER BY timestamp DESC''',
                ("failure",)
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    # Calculate keyword overlap score
                    overlap = len(set(keywords) & set(reflection.task_keywords))
                    if overlap > 0:
                        failures.append((overlap, {
                            "task": reflection.task,
                            "reason": reflection.reason,
                            "learned": reflection.learned,
                        }))

        # Sort by overlap (descending)
        failures.sort(key=lambda x: x[0], reverse=True)

        return [f[1] for f in failures[:limit]]

    async def recall_failures(self, limit: int = 5) -> list[Reflection]:
        """Get recent failures for pattern analysis.

        Useful for identifying recurring issues and improving task assessment.

        Args:
            limit: Maximum number of failure reflections to return.

        Returns:
            List of Reflections with "failure" outcome, most recent first.
        """
        if not self._initialized:
            await self.initialize()

        reflections = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                '''SELECT * FROM reflections
                   WHERE outcome = ?
                   ORDER BY timestamp DESC
                   LIMIT ?''',
                ("failure", limit)
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    reflections.append(reflection)

        return reflections

    async def recall_by_outcome(
        self,
        outcome: str,
        limit: int = 10
    ) -> list[Reflection]:
        """Get reflections filtered by outcome type.

        Args:
            outcome: The outcome type to filter by.
            limit: Maximum number of reflections to return.

        Returns:
            List of Reflections with the specified outcome, most recent first.
        """
        if not self._initialized:
            await self.initialize()

        if outcome not in self.VALID_OUTCOMES:
            raise ValueError(
                f"Invalid outcome '{outcome}'. Must be one of: {self.VALID_OUTCOMES}"
            )

        reflections = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                '''SELECT * FROM reflections
                   WHERE outcome = ?
                   ORDER BY timestamp DESC
                   LIMIT ?''',
                (outcome, limit)
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    reflections.append(reflection)

        return reflections

    async def get_success_rate(self, keyword: Optional[str] = None) -> float:
        """Calculate success rate, optionally filtered by keyword.

        Args:
            keyword: Optional keyword to filter reflections.
                    If provided, only considers reflections containing this keyword.

        Returns:
            Success rate as a float between 0.0 and 1.0.
            Returns 0.0 if no matching reflections are found.
        """
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self.db_path) as db:
            if keyword:
                # Filter by keyword (search in task_keywords JSON)
                keyword_lower = keyword.lower()
                async with db.execute(
                    'SELECT outcome, task_keywords FROM reflections'
                ) as cursor:
                    total = 0
                    successes = 0
                    async for row in cursor:
                        keywords_json = row[1]
                        keywords_list = json.loads(keywords_json)
                        if keyword_lower in keywords_list:
                            total += 1
                            if row[0] == "success":
                                successes += 1

                    return successes / total if total > 0 else 0.0
            else:
                # Get overall success rate
                async with db.execute(
                    'SELECT COUNT(*) FROM reflections'
                ) as cursor:
                    row = await cursor.fetchone()
                    total = row[0] if row else 0

                async with db.execute(
                    'SELECT COUNT(*) FROM reflections WHERE outcome = ?',
                    ("success",)
                ) as cursor:
                    row = await cursor.fetchone()
                    successes = row[0] if row else 0

                return successes / total if total > 0 else 0.0

    async def get_statistics(self) -> dict:
        """Get overall statistics about recorded reflections.

        Returns:
            Dictionary containing:
            - total: Total number of reflections
            - by_outcome: Count of reflections per outcome type
            - success_rate: Overall success rate
            - most_common_failure_keywords: Top keywords in failed tasks
        """
        if not self._initialized:
            await self.initialize()

        stats = {
            "total": 0,
            "by_outcome": {},
            "success_rate": 0.0,
            "most_common_failure_keywords": []
        }

        async with aiosqlite.connect(self.db_path) as db:
            # Get total count
            async with db.execute('SELECT COUNT(*) FROM reflections') as cursor:
                row = await cursor.fetchone()
                stats["total"] = row[0] if row else 0

            # Get counts by outcome
            for outcome in self.VALID_OUTCOMES:
                async with db.execute(
                    'SELECT COUNT(*) FROM reflections WHERE outcome = ?',
                    (outcome,)
                ) as cursor:
                    row = await cursor.fetchone()
                    stats["by_outcome"][outcome] = row[0] if row else 0

            # Calculate success rate
            if stats["total"] > 0:
                stats["success_rate"] = stats["by_outcome"].get("success", 0) / stats["total"]

            # Get most common failure keywords
            keyword_counts: dict[str, int] = {}
            async with db.execute(
                'SELECT task_keywords FROM reflections WHERE outcome = ?',
                ("failure",)
            ) as cursor:
                async for row in cursor:
                    keywords = json.loads(row[0])
                    for kw in keywords:
                        keyword_counts[kw] = keyword_counts.get(kw, 0) + 1

            # Sort by count and get top 10
            sorted_keywords = sorted(
                keyword_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
            stats["most_common_failure_keywords"] = [
                {"keyword": kw, "count": count} for kw, count in sorted_keywords
            ]

        return stats

    async def get_recent(self, limit: int = 10) -> list[Reflection]:
        """Get the most recent reflections.

        Args:
            limit: Maximum number of reflections to return.

        Returns:
            List of recent Reflections, most recent first.
        """
        if not self._initialized:
            await self.initialize()

        reflections = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                'SELECT * FROM reflections ORDER BY timestamp DESC LIMIT ?',
                (limit,)
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    reflections.append(reflection)

        return reflections

    async def search(self, query: str, limit: int = 10) -> list[Reflection]:
        """Search reflections by task text.

        Performs a case-insensitive substring search on the task field.

        Args:
            query: Search query string.
            limit: Maximum number of reflections to return.

        Returns:
            List of matching Reflections, most recent first.
        """
        if not self._initialized:
            await self.initialize()

        reflections = []
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                '''SELECT * FROM reflections
                   WHERE task LIKE ?
                   ORDER BY timestamp DESC
                   LIMIT ?''',
                (f"%{query}%", limit)
            ) as cursor:
                async for row in cursor:
                    reflection = await self._load(row)
                    reflections.append(reflection)

        return reflections

    async def delete(self, reflection_id: str) -> bool:
        """Delete a reflection by ID.

        Args:
            reflection_id: The ID of the reflection to delete.

        Returns:
            True if a reflection was deleted, False if not found.
        """
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                'DELETE FROM reflections WHERE id = ?',
                (reflection_id,)
            )
            await db.commit()
            return cursor.rowcount > 0

    async def clear(self) -> int:
        """Delete all reflections from the database.

        Returns:
            Number of reflections deleted.
        """
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute('DELETE FROM reflections')
            await db.commit()
            count = cursor.rowcount
            logger.info(f"Cleared {count} reflections from memory")
            return count

    def _extract_keywords(self, task: str) -> list[str]:
        """Extract keywords from task for similarity matching.

        Simple approach: lowercase, remove stopwords, filter short words.
        This provides fast keyword-based similarity without requiring
        embedding models or external dependencies.

        Args:
            task: The task text to extract keywords from.

        Returns:
            List of extracted keywords.
        """
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "what",
            "how", "can", "could", "would", "should", "do", "does",
            "my", "your", "i", "you", "me", "to", "for", "of", "in",
            "and", "or", "but", "not", "this", "that", "it", "be",
            "have", "has", "had", "will", "would", "get", "got",
            "with", "from", "at", "by", "on", "about", "into",
            "through", "during", "before", "after", "above", "below",
            "between", "under", "again", "further", "then", "once",
            "here", "there", "when", "where", "why", "all", "each",
            "few", "more", "most", "other", "some", "such", "no",
            "nor", "only", "own", "same", "so", "than", "too", "very",
            "just", "also", "now", "please", "tell", "show", "give"
        }

        # Normalize: lowercase and split on whitespace and punctuation
        words = []
        current_word = []
        for char in task.lower():
            if char.isalnum():
                current_word.append(char)
            else:
                if current_word:
                    words.append("".join(current_word))
                    current_word = []
        if current_word:
            words.append("".join(current_word))

        # Filter stopwords and short words
        keywords = [w for w in words if w not in stopwords and len(w) > 2]

        # Remove duplicates while preserving order
        seen = set()
        unique_keywords = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique_keywords.append(kw)

        return unique_keywords

    def _generate_reflection(self, task: str, outcome: str, reason: str) -> str:
        """Generate verbal reflection about the outcome.

        This is the key insight from Reflexion: verbal feedback is more
        informative than scalar rewards. The generated reflection provides
        actionable guidance for handling similar tasks in the future.

        Args:
            task: The original task that was attempted.
            outcome: The result status.
            reason: Explanation of why this outcome occurred.

        Returns:
            A verbal reflection string with guidance for future tasks.
        """
        if outcome == "success":
            return f"Task completed successfully. The approach worked well: {reason}"
        elif outcome == "partial":
            return (
                f"Partially completed. {reason}. "
                "Next time, check capability availability first and "
                "set appropriate expectations with the user."
            )
        elif outcome == "declined":
            return (
                f"Correctly declined out-of-scope request. {reason}. "
                "This was the right decision to maintain focus on supported capabilities."
            )
        else:  # failure
            return (
                f"Task failed: {reason}. "
                "For similar tasks, consider alternative approaches, "
                "verify prerequisites before attempting, "
                "or inform the user of limitations upfront."
            )

    def _generate_id(self) -> str:
        """Generate a unique ID for a reflection.

        Returns:
            An 8-character unique identifier.
        """
        return str(uuid.uuid4())[:8]

    async def _save(self, reflection: Reflection) -> None:
        """Save a reflection to the database.

        Args:
            reflection: The Reflection instance to save.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute('''
                INSERT INTO reflections (id, task, task_keywords, outcome, reason, learned, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                reflection.id,
                reflection.task,
                json.dumps(reflection.task_keywords),
                reflection.outcome,
                reflection.reason,
                reflection.learned,
                reflection.timestamp.isoformat()
            ))
            await db.commit()

    async def _load(self, row) -> Reflection:
        """Load a reflection from a database row.

        Args:
            row: A database row (dict-like) containing reflection data.

        Returns:
            A Reflection instance.
        """
        return Reflection(
            id=row["id"],
            task=row["task"],
            task_keywords=json.loads(row["task_keywords"]),
            outcome=row["outcome"],
            reason=row["reason"],
            learned=row["learned"],
            timestamp=datetime.fromisoformat(row["timestamp"])
        )

    async def __aenter__(self) -> "ReflectionMemory":
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        # No cleanup needed for SQLite connections (they auto-close)
        pass
