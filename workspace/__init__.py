"""
Workspace Module
File operations and watching for AI-driven development

Safe file manipulation with:
- Automatic backups
- Atomic writes
- Change tracking
- File system watching
"""

from .file_ops import FileOperations, FileChange, FileAction
from .watcher import FileWatcher, FileEvent, WatchEvent, ChangeAccumulator

__all__ = [
    "FileOperations",
    "FileChange",
    "FileAction",
    "FileWatcher",
    "FileEvent",
    "WatchEvent",
    "ChangeAccumulator",
]
