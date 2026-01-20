"""
Enhanced File Tree Widget
Shows project files with new/modified file highlighting
Supports keyboard navigation and vim integration
"""

from textual.widgets import Static
from textual.reactive import reactive
from textual import events
from textual.message import Message
from rich.text import Text
from rich.tree import Tree
from rich.console import RenderableType, Group
from pathlib import Path
from datetime import datetime
from typing import Set, Dict, Optional, List, Tuple
import asyncio


class FileTreePanel(Static):
    """
    Enhanced file tree with:
    - New file highlighting and change tracking
    - Keyboard navigation (j/k/up/down)
    - Directory expand/collapse (h/l/left/right/enter)
    - Open in vim (e or enter on file)
    """

    can_focus = True

    class FileSelected(Message):
        """Message sent when a file is selected"""
        def __init__(self, path: Path) -> None:
            self.path = path
            super().__init__()

    class DirectorySelected(Message):
        """Message sent when a directory is selected"""
        def __init__(self, path: Path) -> None:
            self.path = path
            super().__init__()

    def __init__(self, root_path: str = ".", **kwargs):
        super().__init__(**kwargs)
        self.root_path = Path(root_path).resolve()
        self._new_files: Set[str] = set()
        self._modified_files: Set[str] = set()
        self._deleted_files: Set[str] = set()
        self._file_times: Dict[str, datetime] = {}
        self._expanded_dirs: Set[str] = {str(self.root_path)}

        # Navigation state
        self._items: List[Tuple[Path, int]] = []  # (path, depth) for navigation
        self._selected_index: int = 0
        self._rebuild_items()

    def _rebuild_items(self) -> None:
        """Build flat list of navigable items"""
        self._items = []
        self._collect_items(self.root_path, 0)

    def _collect_items(self, path: Path, depth: int) -> None:
        """Recursively collect items for navigation"""
        if depth > 10:
            return

        try:
            entries = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except PermissionError:
            return

        for entry in entries:
            # Skip hidden files and common ignores
            if entry.name.startswith(".") or entry.name in {"__pycache__", "node_modules", ".git", "venv", ".venv"}:
                continue

            abs_path = str(entry.resolve())
            self._items.append((entry, depth))

            if entry.is_dir():
                is_expanded = abs_path in self._expanded_dirs
                if is_expanded:
                    self._collect_items(entry, depth + 1)

    def mark_new(self, filepath: str) -> None:
        """Mark file as newly created"""
        abs_path = str(Path(filepath).resolve())
        self._new_files.add(abs_path)
        self._file_times[abs_path] = datetime.now()
        self._rebuild_items()
        self.refresh()

    def mark_modified(self, filepath: str) -> None:
        """Mark file as modified"""
        abs_path = str(Path(filepath).resolve())
        if abs_path not in self._new_files:  # New files stay green
            self._modified_files.add(abs_path)
        self._file_times[abs_path] = datetime.now()
        self.refresh()

    def mark_deleted(self, filepath: str) -> None:
        """Mark file as deleted (shown with strikethrough)"""
        abs_path = str(Path(filepath).resolve())
        self._deleted_files.add(abs_path)
        self._new_files.discard(abs_path)
        self._modified_files.discard(abs_path)
        self._rebuild_items()
        self.refresh()

    def clear_marks(self) -> None:
        """Clear all file marks"""
        self._new_files.clear()
        self._modified_files.clear()
        self._deleted_files.clear()
        self._file_times.clear()
        self.refresh()

    def toggle_dir(self, dirpath: str) -> None:
        """Toggle directory expansion"""
        abs_path = str(Path(dirpath).resolve())
        if abs_path in self._expanded_dirs:
            self._expanded_dirs.discard(abs_path)
        else:
            self._expanded_dirs.add(abs_path)
        self._rebuild_items()
        self.refresh()

    def _get_file_style(self, filepath: str) -> tuple[str, str]:
        """Get style and badge for file"""
        abs_path = str(Path(filepath).resolve())

        if abs_path in self._deleted_files:
            return "strike dim red", " DEL"
        elif abs_path in self._new_files:
            return "bold green", " NEW"
        elif abs_path in self._modified_files:
            return "bold yellow", " MOD"
        return "", ""

    def on_key(self, event: events.Key) -> None:
        """Handle keyboard navigation"""
        if not self._items:
            return

        if event.key in ("up", "k"):
            self._selected_index = max(0, self._selected_index - 1)
            self.refresh()
            event.stop()

        elif event.key in ("down", "j"):
            self._selected_index = min(len(self._items) - 1, self._selected_index + 1)
            self.refresh()
            event.stop()

        elif event.key in ("right", "l"):
            # Expand directory
            if self._items:
                path, _ = self._items[self._selected_index]
                if path.is_dir():
                    abs_path = str(path.resolve())
                    if abs_path not in self._expanded_dirs:
                        self._expanded_dirs.add(abs_path)
                        self._rebuild_items()
                        self.refresh()
            event.stop()

        elif event.key in ("left", "h"):
            # Collapse directory or go to parent
            if self._items:
                path, depth = self._items[self._selected_index]
                abs_path = str(path.resolve())

                if path.is_dir() and abs_path in self._expanded_dirs:
                    # Collapse this directory
                    self._expanded_dirs.discard(abs_path)
                    self._rebuild_items()
                    self.refresh()
                elif depth > 0:
                    # Go to parent directory
                    parent = path.parent
                    for i, (p, d) in enumerate(self._items):
                        if p == parent:
                            self._selected_index = i
                            break
                    self.refresh()
            event.stop()

        elif event.key == "enter":
            self._activate_selected()
            event.stop()

        elif event.key == "e":
            self._open_in_vim()
            event.stop()

    def _activate_selected(self) -> None:
        """Activate the selected item (toggle dir or open file)"""
        if not self._items:
            return

        path, _ = self._items[self._selected_index]

        if path.is_dir():
            self.toggle_dir(str(path))
            self.post_message(self.DirectorySelected(path))
        else:
            self._open_in_vim()

    def _open_in_vim(self) -> None:
        """Open selected file in vim"""
        if not self._items:
            return

        path, _ = self._items[self._selected_index]
        if path.is_file():
            self.post_message(self.FileSelected(path))
            # The actual vim opening is handled by the app
            self.app.call_later(self._launch_vim, path)

    async def _launch_vim(self, path: Path) -> None:
        """Launch vim to edit the file"""
        try:
            # Suspend the TUI
            with self.app.suspend():
                proc = await asyncio.create_subprocess_exec(
                    "nvim", str(path),
                    stdin=None,
                    stdout=None,
                    stderr=None,
                )
                await proc.wait()

            # Refresh after vim closes
            self._rebuild_items()
            self.refresh()

        except Exception as e:
            # Log error to terminal if available
            try:
                terminal = self.app.query_one("TerminalLog")
                terminal.error(f"Failed to open nvim: {e}")
            except Exception:
                pass

    def get_selected_path(self) -> Optional[Path]:
        """Get the currently selected path"""
        if self._items and 0 <= self._selected_index < len(self._items):
            return self._items[self._selected_index][0]
        return None

    def render(self) -> RenderableType:
        """Render the file tree with selection highlight"""
        # Header
        header = Text()
        header.append(" FILES ", style="bold cyan on dark_blue")
        header.append(f"  {self.root_path.name}/", style="dim")

        # Focus indicator
        if self.has_focus:
            header.append(" [focused]", style="bold green")

        # Stats
        stats_text = Text()
        stats_parts = []
        if self._new_files:
            stats_parts.append(f"+{len(self._new_files)}")
        if self._modified_files:
            stats_parts.append(f"~{len(self._modified_files)}")
        if self._deleted_files:
            stats_parts.append(f"-{len(self._deleted_files)}")

        if stats_parts:
            stats_text.append(" " + " ".join(stats_parts), style="dim")

        # Navigation hint
        nav_hint = Text()
        nav_hint.append(" j/k:nav  enter:open  e:vim  h/l:collapse/expand", style="dim italic")

        # Build tree with selection highlighting
        lines = []
        for i, (path, depth) in enumerate(self._items):
            is_selected = (i == self._selected_index) and self.has_focus
            abs_path = str(path.resolve())
            style, badge = self._get_file_style(abs_path)

            # Indentation
            indent = "  " * depth

            if path.is_dir():
                is_expanded = abs_path in self._expanded_dirs
                icon = "" if is_expanded else ""
                line = Text()

                if is_selected:
                    line.append("▶ ", style="bold cyan")
                else:
                    line.append("  ")

                line.append(indent)
                line.append(f"{icon} ", style="bold blue")
                line.append(path.name, style=(style or "bold blue") + (" reverse" if is_selected else ""))
                if badge:
                    line.append(badge, style="bold cyan")
            else:
                # File icons
                ext = path.suffix.lower()
                icon_map = {
                    ".py": "",
                    ".js": "",
                    ".ts": "",
                    ".json": "",
                    ".md": "",
                    ".yaml": "",
                    ".yml": "",
                    ".toml": "",
                    ".rs": "",
                    ".go": "",
                    ".rb": "",
                    ".sh": "",
                }
                icon = icon_map.get(ext, "")

                line = Text()

                if is_selected:
                    line.append("▶ ", style="bold cyan")
                else:
                    line.append("  ")

                line.append(indent)
                line.append(f"{icon} ", style="dim")
                line.append(path.name, style=(style or "") + (" reverse" if is_selected else ""))
                if badge:
                    line.append(badge, style="bold cyan" if badge == " NEW" else "bold yellow")

            lines.append(line)

        # Combine all lines
        tree_text = Text("\n").join(lines) if lines else Text("(empty)", style="dim")

        return Group(
            header,
            stats_text,
            nav_hint,
            Text("─" * 30, style="dim"),
            tree_text,
        )


class QuickFileTree:
    """Lightweight file tree using Textual's DirectoryTree - deprecated, use FileTreePanel"""
    pass
