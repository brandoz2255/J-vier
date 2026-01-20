"""
File Operations Module
Handles file creation, modification, deletion for AI-driven development

Safe operations with:
- Backup creation
- Atomic writes
- Path validation
- Change tracking for TUI
"""

import os
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from enum import Enum
import hashlib
import difflib


class FileAction(Enum):
    """Types of file operations"""
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"
    RENAME = "rename"
    MOVE = "move"


@dataclass
class FileChange:
    """Record of a file change"""
    action: FileAction
    path: str
    old_path: Optional[str] = None  # For rename/move
    content: Optional[str] = None
    old_content: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    backup_path: Optional[str] = None

    def get_diff(self) -> str:
        """Get unified diff of changes"""
        if self.action == FileAction.CREATE:
            return f"+++ {self.path}\n" + "\n".join(f"+ {line}" for line in (self.content or "").splitlines())
        elif self.action == FileAction.DELETE:
            return f"--- {self.path}\n" + "\n".join(f"- {line}" for line in (self.old_content or "").splitlines())
        elif self.action == FileAction.MODIFY and self.old_content and self.content:
            diff = difflib.unified_diff(
                self.old_content.splitlines(keepends=True),
                self.content.splitlines(keepends=True),
                fromfile=f"a/{self.path}",
                tofile=f"b/{self.path}",
            )
            return "".join(diff)
        return ""


class FileOperations:
    """
    Safe file operations for AI-driven development

    Features:
    - Automatic backups before modifications
    - Atomic writes (temp file + rename)
    - Change history tracking
    - Path sandboxing (optional)
    - Event callbacks for TUI integration

    Usage:
        ops = FileOperations(project_root="/path/to/project")

        # Set callback for TUI updates
        ops.on_change(lambda change: print(f"{change.action}: {change.path}"))

        # Create file
        ops.create_file("src/new_module.py", "# New module")

        # Modify file
        ops.write_file("src/existing.py", "# Updated content")

        # Get changes for undo
        changes = ops.get_history()
    """

    def __init__(
        self,
        project_root: Optional[str] = None,
        backup_dir: Optional[str] = None,
        sandbox: bool = True,
        max_history: int = 100,
    ):
        self.project_root = Path(project_root or ".").resolve()
        self.backup_dir = Path(backup_dir) if backup_dir else self.project_root / ".ai_backups"
        self.sandbox = sandbox  # If True, only allow operations within project_root
        self.max_history = max_history

        self._history: List[FileChange] = []
        self._callbacks: List[Callable[[FileChange], None]] = []

        # Ensure backup directory exists
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def on_change(self, callback: Callable[[FileChange], None]) -> None:
        """Register callback for file changes"""
        self._callbacks.append(callback)

    def _emit_change(self, change: FileChange) -> None:
        """Emit change to all callbacks"""
        self._history.append(change)
        if len(self._history) > self.max_history:
            self._history.pop(0)

        for callback in self._callbacks:
            try:
                callback(change)
            except Exception:
                pass

    def _validate_path(self, path: str) -> Path:
        """Validate and resolve path"""
        resolved = Path(path)

        if not resolved.is_absolute():
            resolved = self.project_root / resolved

        resolved = resolved.resolve()

        # Sandbox check
        if self.sandbox:
            try:
                resolved.relative_to(self.project_root)
            except ValueError:
                raise PermissionError(f"Path {path} is outside project root")

        return resolved

    def _create_backup(self, path: Path) -> Optional[str]:
        """Create backup of existing file"""
        if not path.exists():
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{path.name}.{timestamp}.bak"
        backup_path = self.backup_dir / backup_name

        shutil.copy2(path, backup_path)
        return str(backup_path)

    def _atomic_write(self, path: Path, content: str) -> None:
        """Write file atomically using temp file + rename"""
        path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file first
        fd, temp_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)

            # Atomic rename
            os.replace(temp_path, path)

        except Exception:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

    def exists(self, path: str) -> bool:
        """Check if file exists"""
        resolved = self._validate_path(path)
        return resolved.exists()

    def read_file(self, path: str) -> str:
        """Read file contents"""
        resolved = self._validate_path(path)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return resolved.read_text(encoding="utf-8")

    def create_file(self, path: str, content: str = "") -> FileChange:
        """
        Create a new file

        Raises FileExistsError if file already exists.
        """
        resolved = self._validate_path(path)

        if resolved.exists():
            raise FileExistsError(f"File already exists: {path}")

        self._atomic_write(resolved, content)

        change = FileChange(
            action=FileAction.CREATE,
            path=str(resolved.relative_to(self.project_root)),
            content=content,
        )
        self._emit_change(change)

        return change

    def write_file(self, path: str, content: str, create: bool = True) -> FileChange:
        """
        Write content to file

        If file exists, creates backup first.
        If create=True, creates file if it doesn't exist.
        """
        resolved = self._validate_path(path)

        old_content = None
        backup_path = None

        if resolved.exists():
            old_content = resolved.read_text(encoding="utf-8")
            backup_path = self._create_backup(resolved)
            action = FileAction.MODIFY
        elif create:
            action = FileAction.CREATE
        else:
            raise FileNotFoundError(f"File not found: {path}")

        self._atomic_write(resolved, content)

        change = FileChange(
            action=action,
            path=str(resolved.relative_to(self.project_root)),
            content=content,
            old_content=old_content,
            backup_path=backup_path,
        )
        self._emit_change(change)

        return change

    def append_file(self, path: str, content: str) -> FileChange:
        """Append content to existing file"""
        resolved = self._validate_path(path)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")

        old_content = resolved.read_text(encoding="utf-8")
        new_content = old_content + content

        backup_path = self._create_backup(resolved)
        self._atomic_write(resolved, new_content)

        change = FileChange(
            action=FileAction.MODIFY,
            path=str(resolved.relative_to(self.project_root)),
            content=new_content,
            old_content=old_content,
            backup_path=backup_path,
        )
        self._emit_change(change)

        return change

    def edit_file(self, path: str, old_content: str, new_content: str) -> FileChange:
        """
        Replace specific content in a file

        Args:
            path: File path to edit
            old_content: Exact text to find and replace
            new_content: Text to replace it with

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If old_content not found in file

        Returns:
            FileChange record
        """
        resolved = self._validate_path(path)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")

        current_content = resolved.read_text(encoding="utf-8")

        if old_content not in current_content:
            raise ValueError(f"Content to replace not found in {path}")

        # Create backup
        backup_path = self._create_backup(resolved)

        # Replace content
        updated_content = current_content.replace(old_content, new_content, 1)
        self._atomic_write(resolved, updated_content)

        change = FileChange(
            action=FileAction.MODIFY,
            path=str(resolved.relative_to(self.project_root)),
            content=updated_content,
            old_content=current_content,
            backup_path=backup_path,
        )
        self._emit_change(change)

        return change

    def delete_file(self, path: str, backup: bool = True) -> FileChange:
        """Delete a file"""
        resolved = self._validate_path(path)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")

        old_content = resolved.read_text(encoding="utf-8")
        backup_path = self._create_backup(resolved) if backup else None

        resolved.unlink()

        change = FileChange(
            action=FileAction.DELETE,
            path=str(resolved.relative_to(self.project_root)),
            old_content=old_content,
            backup_path=backup_path,
        )
        self._emit_change(change)

        return change

    def rename_file(self, old_path: str, new_path: str) -> FileChange:
        """Rename/move a file"""
        old_resolved = self._validate_path(old_path)
        new_resolved = self._validate_path(new_path)

        if not old_resolved.exists():
            raise FileNotFoundError(f"File not found: {old_path}")

        if new_resolved.exists():
            raise FileExistsError(f"Target already exists: {new_path}")

        content = old_resolved.read_text(encoding="utf-8")
        backup_path = self._create_backup(old_resolved)

        new_resolved.parent.mkdir(parents=True, exist_ok=True)
        old_resolved.rename(new_resolved)

        change = FileChange(
            action=FileAction.RENAME,
            path=str(new_resolved.relative_to(self.project_root)),
            old_path=str(old_resolved.relative_to(self.project_root)),
            content=content,
            backup_path=backup_path,
        )
        self._emit_change(change)

        return change

    def create_directory(self, path: str) -> FileChange:
        """Create a directory"""
        resolved = self._validate_path(path)

        if resolved.exists():
            if resolved.is_dir():
                return FileChange(action=FileAction.CREATE, path=str(resolved.relative_to(self.project_root)))
            raise FileExistsError(f"Path exists and is not a directory: {path}")

        resolved.mkdir(parents=True)

        change = FileChange(
            action=FileAction.CREATE,
            path=str(resolved.relative_to(self.project_root)),
        )
        self._emit_change(change)

        return change

    def delete_directory(self, path: str, recursive: bool = False) -> FileChange:
        """Delete a directory"""
        resolved = self._validate_path(path)

        if not resolved.exists():
            raise FileNotFoundError(f"Directory not found: {path}")

        if not resolved.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        if recursive:
            shutil.rmtree(resolved)
        else:
            resolved.rmdir()  # Only works if empty

        change = FileChange(
            action=FileAction.DELETE,
            path=str(resolved.relative_to(self.project_root)),
        )
        self._emit_change(change)

        return change

    def list_files(self, path: str = ".", pattern: str = "*", recursive: bool = False) -> List[str]:
        """List files in directory"""
        resolved = self._validate_path(path)

        if not resolved.exists():
            return []

        if recursive:
            files = resolved.rglob(pattern)
        else:
            files = resolved.glob(pattern)

        return [
            str(f.relative_to(self.project_root))
            for f in files
            if f.is_file()
        ]

    def get_history(self, limit: int = 10) -> List[FileChange]:
        """Get recent file changes"""
        return self._history[-limit:]

    def undo_last(self) -> Optional[FileChange]:
        """Undo the last file change (if backup exists)"""
        if not self._history:
            return None

        last_change = self._history[-1]

        if last_change.action == FileAction.CREATE:
            # Delete the created file
            resolved = self._validate_path(last_change.path)
            if resolved.exists():
                resolved.unlink()

        elif last_change.action in (FileAction.MODIFY, FileAction.DELETE):
            # Restore from backup
            if last_change.backup_path and Path(last_change.backup_path).exists():
                resolved = self._validate_path(last_change.path)
                shutil.copy2(last_change.backup_path, resolved)

        elif last_change.action == FileAction.RENAME:
            # Rename back
            if last_change.old_path:
                new_resolved = self._validate_path(last_change.path)
                old_resolved = self._validate_path(last_change.old_path)
                if new_resolved.exists():
                    new_resolved.rename(old_resolved)

        self._history.pop()
        return last_change

    def get_file_hash(self, path: str) -> str:
        """Get SHA256 hash of file"""
        resolved = self._validate_path(path)
        content = resolved.read_bytes()
        return hashlib.sha256(content).hexdigest()

    def diff_files(self, path1: str, path2: str) -> str:
        """Get diff between two files"""
        content1 = self.read_file(path1)
        content2 = self.read_file(path2)

        diff = difflib.unified_diff(
            content1.splitlines(keepends=True),
            content2.splitlines(keepends=True),
            fromfile=path1,
            tofile=path2,
        )
        return "".join(diff)
