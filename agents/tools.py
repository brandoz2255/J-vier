"""
Tool System for LLM Agent
Enables the LLM to invoke file operations, RAG retrieval, and shell commands

Tool Format (XML):
    <tool name="write_file">
      <path>src/main.py</path>
      <content>def hello(): ...</content>
    </tool>
"""

import re
import asyncio
import subprocess
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Callable, Awaitable
from enum import Enum
from pathlib import Path
import xml.etree.ElementTree as ET


class ToolStatus(Enum):
    """Tool execution status"""
    SUCCESS = "success"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass
class ToolDefinition:
    """Definition of an available tool"""
    name: str
    description: str
    parameters: Dict[str, str]  # param_name -> type description
    required: List[str] = field(default_factory=list)

    def to_prompt_section(self) -> str:
        """Format tool for inclusion in system prompt"""
        lines = [f"### {self.name}"]
        lines.append(self.description)
        if self.parameters:
            lines.append("Parameters:")
            for param, desc in self.parameters.items():
                required_marker = " (required)" if param in self.required else ""
                lines.append(f"  - {param}: {desc}{required_marker}")
        return "\n".join(lines)


@dataclass
class ToolCall:
    """Parsed tool call from LLM response"""
    name: str
    parameters: Dict[str, str]
    raw_xml: str = ""


@dataclass
class ToolResult:
    """Result from tool execution"""
    tool_name: str
    status: ToolStatus
    result: Any = None
    error: Optional[str] = None
    file_path: Optional[str] = None  # For file operations


# ============================================================================
# Tool Registry
# ============================================================================

class ToolRegistry:
    """
    Registry of available tools

    Manages tool definitions and generates system prompts.
    """

    DEFAULT_TOOLS = [
        ToolDefinition(
            name="write_file",
            description="Write content to a file. Creates the file and parent directories if they don't exist. Supports any file type/language.",
            parameters={
                "path": "File path relative to project root (include extension: .py, .js, .ts, .rs, .go, .cpp, .java, etc.)",
                "content": "The content to write to the file",
            },
            required=["path", "content"],
        ),
        ToolDefinition(
            name="read_file",
            description="Read the contents of a file.",
            parameters={
                "path": "File path to read",
            },
            required=["path"],
        ),
        ToolDefinition(
            name="edit_file",
            description="Replace specific content in an existing file. Use this for targeted edits.",
            parameters={
                "path": "File path to edit",
                "old_content": "Exact text to find and replace",
                "new_content": "Text to replace it with",
            },
            required=["path", "old_content", "new_content"],
        ),
        ToolDefinition(
            name="delete_file",
            description="Delete a file.",
            parameters={
                "path": "File path to delete",
            },
            required=["path"],
        ),
        ToolDefinition(
            name="list_files",
            description="List files in a directory.",
            parameters={
                "path": "Directory path (default: current directory)",
                "pattern": "Glob pattern to filter files (e.g., '*.py')",
            },
            required=[],
        ),
        ToolDefinition(
            name="retrieve_context",
            description="Search the documentation and codebase for relevant information using RAG.",
            parameters={
                "query": "What to search for",
            },
            required=["query"],
        ),
        ToolDefinition(
            name="run_command",
            description="Execute a shell command. Use for running tests, builds, etc.",
            parameters={
                "command": "The shell command to run",
            },
            required=["command"],
        ),
        ToolDefinition(
            name="create_directory",
            description="Create a new directory (including parent directories if needed).",
            parameters={
                "path": "Directory path to create",
            },
            required=["path"],
        ),
    ]

    def __init__(self, tools: Optional[List[ToolDefinition]] = None):
        self.tools: Dict[str, ToolDefinition] = {}
        for tool in (tools or self.DEFAULT_TOOLS):
            self.register(tool)

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool"""
        self.tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool by name"""
        return self.tools.get(name)

    def list_tools(self) -> List[str]:
        """List all registered tool names"""
        return list(self.tools.keys())

    def format_for_prompt(self) -> str:
        """Generate the tools section for the system prompt"""
        lines = [
            "## Available Tools",
            "",
            "You can use tools to interact with the filesystem and retrieve information.",
            "",
            "CRITICAL: When invoking tools, output ONLY raw XML tags. Do not use markdown code blocks or fences.",
            "Do not add explanations, commentary, or summaries. Output ONLY the tool XML.",
            "",
            "Tool invocation format:",
            "",
            "<tool name=\"tool_name\">",
            "  <param1>value1</param1>",
            "  <param2>value2</param2>",
            "</tool>",
            "",
            "You can use multiple tools in a single response by outputting multiple <tool>...</tool> blocks.",
            "When writing code in ANY language, ALWAYS use the write_file tool to save your work.",
            "Include the appropriate file extension (.py, .js, .ts, .rs, .go, .cpp, .java, etc.).",
            "",
        ]

        for tool in self.tools.values():
            lines.append(tool.to_prompt_section())
            lines.append("")

        return "\n".join(lines)


# ============================================================================
# Tool Parser
# ============================================================================

class ToolParser:
    """
    Parses tool calls from LLM responses

    Extracts XML tool tags from the response text.
    Handles malformed XML gracefully.
    """

    # Pattern to match tool tags - more flexible with quotes and whitespace
    TOOL_PATTERN = re.compile(
        r'<tool\s+name\s*=\s*["\']?([^"\'>\s]+)["\']?\s*>(.*?)</tool>',
        re.DOTALL | re.IGNORECASE
    )

    @classmethod
    def _extract_param(cls, tool_body: str, param_name: str) -> Optional[str]:
        """Extract a single parameter value from tool body"""
        # Try multiple patterns for flexibility
        patterns = [
            # Standard: <param>value</param>
            rf'<{param_name}>(.*?)</{param_name}>',
            # With attributes: <param type="str">value</param>
            rf'<{param_name}[^>]*>(.*?)</{param_name}>',
            # CDATA: <param><![CDATA[value]]></param>
            rf'<{param_name}>\s*<!\[CDATA\[(.*?)\]\]>\s*</{param_name}>',
        ]

        for pattern in patterns:
            match = re.search(pattern, tool_body, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    @classmethod
    def _extract_all_params(cls, tool_body: str) -> Dict[str, str]:
        """Extract all parameters from tool body"""
        params = {}

        # Simple pattern that works: <tag>content</tag>
        # Use .*? (non-greedy) to handle multiline content
        tag_pattern = re.compile(r'<(\w+)>(.*?)</\1>', re.DOTALL)

        for match in tag_pattern.finditer(tool_body):
            param_name = match.group(1).lower()
            param_value = match.group(2)

            # Handle CDATA
            cdata_match = re.search(r'<!\[CDATA\[(.*?)\]\]>', param_value, re.DOTALL)
            if cdata_match:
                param_value = cdata_match.group(1)

            # Don't strip content for 'content' param (preserve formatting)
            if param_name == 'content':
                # Only strip leading/trailing newlines
                params[param_name] = param_value.strip('\n')
            else:
                params[param_name] = param_value.strip()

        return params

    @classmethod
    def _strip_markdown_fences(cls, text: str) -> str:
        """
        Strip markdown code fences from text to extract raw XML.

        Handles cases where LLM wraps tool calls in ```xml ... ```
        Also handles mixed content where explanatory text comes before/after tool calls.
        """
        # Strip leading/trailing whitespace first
        text = text.strip()
        
        # Pattern: ```optional_language\n content \n```
        # Non-greedy to handle multiple code blocks
        fence_pattern = re.compile(
            r'```(?:\w+)?\s*\n(.*?)\n```',
            re.DOTALL
        )

        # Check if there are any fenced blocks
        if fence_pattern.search(text):
            # Replace fence markers with the content inside, preserving order
            # The regex sub will replace ```lang\nCONTENT\n``` with just CONTENT
            result = fence_pattern.sub(r'\1', text)
            return result.strip()

        # No fences found - return original text but stripped
        return text
    
    @classmethod
    def _preprocess_text(cls, text: str) -> str:
        """
        Preprocess text before parsing to handle common LLM formatting issues.
        
        This separates explanatory text from tool calls.
        """
        text = text.strip()
        
        # If text starts with common preambles, try to extract just the tool section
        preamble_patterns = [
            r'^(Here(?:\'s| is) the tool call[s]?:?\s*)',
            r'^(I (?:will|\'ll) (?:use|call) the .+ tool:?\s*)',
            r'^(This (?:will|should) .+:?\s*)',
            r'^(Let me .+:?\s*)',
        ]
        
        for pattern in preamble_patterns:
            # Remove the preamble if found at start
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
        
        # If text ends with explanatory note after tool, try to remove it
        # This looks for tool closing tags followed by non-XML text
        # But only if there's a clear sentence/paragraph after </tool>
        lines = text.split('\n')
        last_tool_line = -1
        
        for i, line in enumerate(lines):
            if '</tool>' in line.lower():
                last_tool_line = i
        
        # If we found tools and there's significant text after, truncate
        if last_tool_line >= 0 and last_tool_line < len(lines) - 1:
            # Check if remaining text looks like explanation (no more <tool tags)
            remaining = '\n'.join(lines[last_tool_line + 1:])
            if '<tool' not in remaining.lower():
                # This is likely explanatory text - remove it
                text = '\n'.join(lines[:last_tool_line + 1])
        
        return text.strip()

    @classmethod
    def parse(cls, text: str) -> List[ToolCall]:
        """
        Extract all tool calls from text

        Returns list of ToolCall objects, even if some are malformed.
        """
        if not text:
            return []

        # First preprocess to handle common formatting issues
        text = cls._preprocess_text(text)
        
        # Then strip markdown code fences
        text = cls._strip_markdown_fences(text)

        calls = []

        for match in cls.TOOL_PATTERN.finditer(text):
            tool_name = match.group(1).strip()
            tool_body = match.group(2)
            raw_xml = match.group(0)

            # Extract parameters using robust method
            params = cls._extract_all_params(tool_body)

            calls.append(ToolCall(
                name=tool_name,
                parameters=params,
                raw_xml=raw_xml,
            ))

        return calls

    @classmethod
    def has_tool_calls(cls, text: str) -> bool:
        """Check if text contains any tool calls"""
        return bool(cls.TOOL_PATTERN.search(text))

    @classmethod
    def strip_tool_calls(cls, text: str) -> str:
        """Remove tool calls from text, leaving other content"""
        return cls.TOOL_PATTERN.sub('', text).strip()
    
    @classmethod
    def parse_with_diagnostics(cls, text: str) -> Dict[str, Any]:
        """
        Parse with diagnostic information for debugging.
        
        Returns a dict with:
        - original_text: the input text
        - preprocessed: after removing preambles/postscripts
        - after_fence_strip: after removing markdown fences
        - tool_calls: the parsed tool calls
        - issues: list of detected issues
        """
        issues = []
        original = text
        
        # Check for markdown fences
        if '```' in text:
            issues.append("Contains markdown code fences - will be stripped")
        
        # Check for common preambles
        if re.search(r'^(Here|I |This |Let me )', text.strip(), re.IGNORECASE):
            issues.append("Contains explanatory preamble - will be removed")
        
        # Preprocess
        preprocessed = cls._preprocess_text(text)
        
        # Strip fences
        after_fence_strip = cls._strip_markdown_fences(preprocessed)
        
        # Check if preprocessing changed anything significant
        if len(preprocessed) < len(original) * 0.5:
            issues.append("WARNING: Preprocessing removed >50% of text")
        
        # Parse
        tool_calls = cls.parse(text)
        
        # Check if we found tools
        if not tool_calls and '<tool' in text.lower():
            issues.append("ERROR: Tool tags detected but parsing failed")
        
        return {
            "original_text": original[:500],  # Truncate for readability
            "preprocessed": preprocessed[:500],
            "after_fence_strip": after_fence_strip[:500],
            "tool_calls": tool_calls,
            "tool_count": len(tool_calls),
            "issues": issues,
        }


# ============================================================================
# Tool Executor
# ============================================================================

class ToolExecutor:
    """
    Executes tool calls

    Bridges tool calls to actual implementations (FileOperations, RAG, shell).
    """

    def __init__(
        self,
        project_root: Optional[str] = None,
        file_ops = None,  # FileOperations instance
        rag_retriever: Optional[Callable[[str], Awaitable[str]]] = None,
        sandbox: bool = True,
        allowed_commands: Optional[List[str]] = None,
    ):
        self.project_root = Path(project_root or ".").resolve()
        self.file_ops = file_ops
        self.rag_retriever = rag_retriever
        self.sandbox = sandbox
        self.allowed_commands = allowed_commands or [
            "python", "pip", "pytest", "npm", "node", "cargo", "go",
            "make", "git", "ls", "cat", "head", "tail", "wc",
        ]

        # If no FileOperations provided, create one
        if self.file_ops is None:
            from workspace.file_ops import FileOperations
            self.file_ops = FileOperations(
                project_root=str(self.project_root),
                sandbox=sandbox,
            )

    async def execute(self, call: ToolCall) -> ToolResult:
        """Execute a single tool call"""
        handler = getattr(self, f"_execute_{call.name}", None)

        if handler is None:
            return ToolResult(
                tool_name=call.name,
                status=ToolStatus.ERROR,
                error=f"Unknown tool: {call.name}",
            )

        try:
            return await handler(call.parameters)
        except Exception as e:
            return ToolResult(
                tool_name=call.name,
                status=ToolStatus.ERROR,
                error=str(e),
            )

    async def execute_all(self, calls: List[ToolCall]) -> List[ToolResult]:
        """Execute multiple tool calls sequentially"""
        results = []
        for call in calls:
            result = await self.execute(call)
            results.append(result)
        return results

    # -------------------------------------------------------------------------
    # Tool Implementations
    # -------------------------------------------------------------------------

    async def _execute_write_file(self, params: Dict[str, str]) -> ToolResult:
        """Write content to a file"""
        path = params.get("path", "")
        content = params.get("content", "")

        if not path:
            # Include what params we did receive for debugging
            received = list(params.keys()) if params else []
            return ToolResult(
                tool_name="write_file",
                status=ToolStatus.ERROR,
                error=f"Missing required parameter: path. Received params: {received}",
            )

        try:
            change = self.file_ops.write_file(path, content, create=True)
            return ToolResult(
                tool_name="write_file",
                status=ToolStatus.SUCCESS,
                result=f"Wrote {len(content)} bytes to {path}",
                file_path=change.path,
            )
        except Exception as e:
            return ToolResult(
                tool_name="write_file",
                status=ToolStatus.ERROR,
                error=str(e),
                file_path=path,
            )

    async def _execute_read_file(self, params: Dict[str, str]) -> ToolResult:
        """Read a file's contents"""
        path = params.get("path", "")

        if not path:
            return ToolResult(
                tool_name="read_file",
                status=ToolStatus.ERROR,
                error="Missing required parameter: path",
            )

        try:
            content = self.file_ops.read_file(path)
            return ToolResult(
                tool_name="read_file",
                status=ToolStatus.SUCCESS,
                result=content,
                file_path=path,
            )
        except FileNotFoundError:
            return ToolResult(
                tool_name="read_file",
                status=ToolStatus.ERROR,
                error=f"File not found: {path}",
                file_path=path,
            )
        except Exception as e:
            return ToolResult(
                tool_name="read_file",
                status=ToolStatus.ERROR,
                error=str(e),
                file_path=path,
            )

    async def _execute_edit_file(self, params: Dict[str, str]) -> ToolResult:
        """Edit a file by replacing content"""
        path = params.get("path", "")
        old_content = params.get("old_content", "")
        new_content = params.get("new_content", "")

        if not path or not old_content:
            return ToolResult(
                tool_name="edit_file",
                status=ToolStatus.ERROR,
                error="Missing required parameters: path, old_content",
            )

        try:
            change = self.file_ops.edit_file(path, old_content, new_content)
            return ToolResult(
                tool_name="edit_file",
                status=ToolStatus.SUCCESS,
                result=f"Edited {path}",
                file_path=change.path,
            )
        except Exception as e:
            return ToolResult(
                tool_name="edit_file",
                status=ToolStatus.ERROR,
                error=str(e),
                file_path=path,
            )

    async def _execute_delete_file(self, params: Dict[str, str]) -> ToolResult:
        """Delete a file"""
        path = params.get("path", "")

        if not path:
            return ToolResult(
                tool_name="delete_file",
                status=ToolStatus.ERROR,
                error="Missing required parameter: path",
            )

        try:
            change = self.file_ops.delete_file(path)
            return ToolResult(
                tool_name="delete_file",
                status=ToolStatus.SUCCESS,
                result=f"Deleted {path}",
                file_path=change.path,
            )
        except Exception as e:
            return ToolResult(
                tool_name="delete_file",
                status=ToolStatus.ERROR,
                error=str(e),
                file_path=path,
            )

    async def _execute_list_files(self, params: Dict[str, str]) -> ToolResult:
        """List files in a directory"""
        path = params.get("path", ".")
        pattern = params.get("pattern", "*")

        try:
            files = self.file_ops.list_files(path, pattern, recursive=False)
            return ToolResult(
                tool_name="list_files",
                status=ToolStatus.SUCCESS,
                result=files,
            )
        except Exception as e:
            return ToolResult(
                tool_name="list_files",
                status=ToolStatus.ERROR,
                error=str(e),
            )

    async def _execute_retrieve_context(self, params: Dict[str, str]) -> ToolResult:
        """Retrieve context from RAG"""
        query = params.get("query", "")

        if not query:
            return ToolResult(
                tool_name="retrieve_context",
                status=ToolStatus.ERROR,
                error="Missing required parameter: query",
            )

        if not self.rag_retriever:
            return ToolResult(
                tool_name="retrieve_context",
                status=ToolStatus.ERROR,
                error="RAG retriever not configured",
            )

        try:
            context = await self.rag_retriever(query)
            return ToolResult(
                tool_name="retrieve_context",
                status=ToolStatus.SUCCESS,
                result=context,
            )
        except Exception as e:
            return ToolResult(
                tool_name="retrieve_context",
                status=ToolStatus.ERROR,
                error=str(e),
            )

    async def _execute_run_command(self, params: Dict[str, str]) -> ToolResult:
        """Run a shell command"""
        command = params.get("command", "")

        if not command:
            return ToolResult(
                tool_name="run_command",
                status=ToolStatus.ERROR,
                error="Missing required parameter: command",
            )

        # Security check: verify command starts with allowed executable
        cmd_parts = command.split()
        if cmd_parts and cmd_parts[0] not in self.allowed_commands:
            return ToolResult(
                tool_name="run_command",
                status=ToolStatus.ERROR,
                error=f"Command not allowed: {cmd_parts[0]}. Allowed: {', '.join(self.allowed_commands)}",
            )

        try:
            # Run with timeout
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.project_root),
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=60.0,  # 60 second timeout
            )

            output = stdout.decode() if stdout else ""
            errors = stderr.decode() if stderr else ""

            if proc.returncode == 0:
                return ToolResult(
                    tool_name="run_command",
                    status=ToolStatus.SUCCESS,
                    result=output or "(no output)",
                )
            else:
                return ToolResult(
                    tool_name="run_command",
                    status=ToolStatus.ERROR,
                    result=output,
                    error=errors or f"Command exited with code {proc.returncode}",
                )

        except asyncio.TimeoutError:
            return ToolResult(
                tool_name="run_command",
                status=ToolStatus.ERROR,
                error="Command timed out after 60 seconds",
            )
        except Exception as e:
            return ToolResult(
                tool_name="run_command",
                status=ToolStatus.ERROR,
                error=str(e),
            )

    async def _execute_create_directory(self, params: Dict[str, str]) -> ToolResult:
        """Create a directory"""
        path = params.get("path", "")

        if not path:
            return ToolResult(
                tool_name="create_directory",
                status=ToolStatus.ERROR,
                error="Missing required parameter: path",
            )

        try:
            change = self.file_ops.create_directory(path)
            return ToolResult(
                tool_name="create_directory",
                status=ToolStatus.SUCCESS,
                result=f"Created directory: {path}",
                file_path=change.path,
            )
        except Exception as e:
            return ToolResult(
                tool_name="create_directory",
                status=ToolStatus.ERROR,
                error=str(e),
            )


# ============================================================================
# Convenience Functions
# ============================================================================

def format_tools_for_prompt(registry: Optional[ToolRegistry] = None) -> str:
    """Get the tools section for a system prompt"""
    reg = registry or ToolRegistry()
    return reg.format_for_prompt()


def parse_tool_calls(text: str) -> List[ToolCall]:
    """Parse tool calls from LLM response text"""
    return ToolParser.parse(text)


def has_tool_calls(text: str) -> bool:
    """Check if text contains tool calls"""
    return ToolParser.has_tool_calls(text)
