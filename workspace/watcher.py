"""
File Watcher Module
Monitors file system changes for TUI updates

Uses polling (cross-platform) or inotify (Linux) for efficiency
"""

import asyncio
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Set, Dict, Callable, List
from enum import Enum
import hashlib


class WatchEvent(Enum):
    """Types of watch events"""
    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


@dataclass
class FileEvent:
    """A file system event"""
    event_type: WatchEvent
    path: str
    old_path: Optional[str] = None  # For renames
    timestamp: datetime = field(default_factory=datetime.now)
    is_directory: bool = False


class FileWatcher:
    """
    Async file system watcher

    Monitors directories for changes and emits events.
    Uses polling for simplicity and cross-platform support.

    Usage:
        watcher = FileWatcher("/path/to/project")

        # Add callback
        watcher.on_event(lambda e: print(f"{e.event_type}: {e.path}"))

        # Start watching
        await watcher.start()

        # ... later
        await watcher.stop()

    Or as context manager:
        async with FileWatcher("/path") as watcher:
            watcher.on_event(callback)
            await asyncio.sleep(60)  # Watch for 60 seconds
    """

    # Default ignore patterns
    DEFAULT_IGNORE = {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".ai_backups",
        ".pytest_cache",
        ".mypy_cache",
        "*.pyc",
        "*.pyo",
        ".DS_Store",
        "*.swp",
        "*.swo",
        "*~",
    }

    def __init__(
        self,
        root_path: str,
        poll_interval: float = 1.0,
        ignore_patterns: Optional[Set[str]] = None,
        recursive: bool = True,
    ):
        self.root_path = Path(root_path).resolve()
        self.poll_interval = poll_interval
        self.ignore_patterns = ignore_patterns or self.DEFAULT_IGNORE
        self.recursive = recursive

        self._callbacks: List[Callable[[FileEvent], None]] = []
        self._running = False
        self._task: Optional[asyncio.Task] = None

        # State tracking
        self._file_states: Dict[str, tuple[float, str]] = {}  # path -> (mtime, hash)
        self._known_paths: Set[str] = set()

    def on_event(self, callback: Callable[[FileEvent], None]) -> None:
        """Register event callback"""
        self._callbacks.append(callback)

    def _emit_event(self, event: FileEvent) -> None:
        """Emit event to all callbacks"""
        for callback in self._callbacks:
            try:
                callback(event)
            except Exception:
                pass

    def _should_ignore(self, path: Path) -> bool:
        """Check if path should be ignored"""
        name = path.name

        for pattern in self.ignore_patterns:
            if pattern.startswith("*"):
                # Glob pattern
                if name.endswith(pattern[1:]):
                    return True
            elif name == pattern:
                return True

        # Check parent directories
        for parent in path.parents:
            if parent.name in self.ignore_patterns:
                return True
            if parent == self.root_path:
                break

        return False

    def _get_file_hash(self, path: Path) -> str:
        """Get quick hash of file (first 8KB)"""
        try:
            with open(path, "rb") as f:
                return hashlib.md5(f.read(8192)).hexdigest()
        except Exception:
            return ""

    def _scan_directory(self) -> Dict[str, tuple[float, str]]:
        """Scan directory and get file states"""
        states = {}

        if self.recursive:
            paths = self.root_path.rglob("*")
        else:
            paths = self.root_path.glob("*")

        for path in paths:
            if self._should_ignore(path):
                continue

            rel_path = str(path.relative_to(self.root_path))

            try:
                stat = path.stat()
                mtime = stat.st_mtime

                # Only hash files, not directories
                if path.is_file():
                    file_hash = self._get_file_hash(path)
                else:
                    file_hash = "dir"

                states[rel_path] = (mtime, file_hash)

            except (OSError, PermissionError):
                continue

        return states

    async def _poll_loop(self) -> None:
        """Main polling loop"""
        # Initial scan
        self._file_states = self._scan_directory()
        self._known_paths = set(self._file_states.keys())

        while self._running:
            await asyncio.sleep(self.poll_interval)

            try:
                new_states = self._scan_directory()
                new_paths = set(new_states.keys())

                # Check for created files
                for path in new_paths - self._known_paths:
                    is_dir = new_states[path][1] == "dir"
                    self._emit_event(FileEvent(
                        event_type=WatchEvent.CREATED,
                        path=path,
                        is_directory=is_dir,
                    ))

                # Check for deleted files
                for path in self._known_paths - new_paths:
                    was_dir = self._file_states.get(path, (0, ""))[1] == "dir"
                    self._emit_event(FileEvent(
                        event_type=WatchEvent.DELETED,
                        path=path,
                        is_directory=was_dir,
                    ))

                # Check for modified files
                for path in new_paths & self._known_paths:
                    old_state = self._file_states.get(path)
                    new_state = new_states.get(path)

                    if old_state and new_state:
                        old_mtime, old_hash = old_state
                        new_mtime, new_hash = new_state

                        # Check if modified (mtime changed and content changed)
                        if new_mtime > old_mtime and new_hash != old_hash:
                            self._emit_event(FileEvent(
                                event_type=WatchEvent.MODIFIED,
                                path=path,
                                is_directory=new_hash == "dir",
                            ))

                # Update state
                self._file_states = new_states
                self._known_paths = new_paths

            except Exception:
                # Continue watching even on errors
                pass

    async def start(self) -> None:
        """Start watching"""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        """Stop watching"""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *args):
        await self.stop()

    def get_stats(self) -> Dict:
        """Get watcher statistics"""
        return {
            "root": str(self.root_path),
            "tracked_files": len(self._known_paths),
            "running": self._running,
            "poll_interval": self.poll_interval,
        }


class ChangeAccumulator:
    """
    Accumulates file changes and debounces rapid changes

    Useful for batching multiple rapid saves into single events.
    """

    def __init__(self, debounce_ms: int = 500):
        self.debounce_ms = debounce_ms
        self._pending: Dict[str, FileEvent] = {}
        self._callbacks: List[Callable[[List[FileEvent]], None]] = []
        self._flush_task: Optional[asyncio.Task] = None

    def on_batch(self, callback: Callable[[List[FileEvent]], None]) -> None:
        """Register callback for batched events"""
        self._callbacks.append(callback)

    def add_event(self, event: FileEvent) -> None:
        """Add event to accumulator"""
        # Later events overwrite earlier ones for same path
        self._pending[event.path] = event

        # Schedule flush
        if self._flush_task:
            self._flush_task.cancel()

        self._flush_task = asyncio.create_task(self._delayed_flush())

    async def _delayed_flush(self) -> None:
        """Flush after debounce delay"""
        await asyncio.sleep(self.debounce_ms / 1000)
        await self.flush()

    async def flush(self) -> None:
        """Flush all pending events"""
        if not self._pending:
            return

        events = list(self._pending.values())
        self._pending.clear()

        for callback in self._callbacks:
            try:
                callback(events)
            except Exception:
                pass
