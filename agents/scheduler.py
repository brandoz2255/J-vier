"""
AI Agent Scheduler
Orchestrates multiple AI agents with resource management for local models

Key Features:
- Queue-based task scheduling
- Local model memory management (only one local model at a time)
- RAG context injection
- Task dependencies
- Cost optimization
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List, AsyncGenerator, Callable
from enum import Enum
from collections import deque
import uuid
import psutil
import re
import os
from pathlib import Path

from .ai_caller import AICaller, StreamChunk, AIResponse, ProviderType
from .tools import ToolRegistry, ToolParser, ToolExecutor, ToolResult, ToolStatus, format_tools_for_prompt
from workspace.file_ops import FileOperations


class TaskStatus(Enum):
    """Task execution status"""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_RAG = "waiting_rag"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3


# Model max output token limits
# These are CONSERVATIVE limits to ensure stability
MODEL_MAX_TOKENS = {
    # Ollama models (local)
    "qwen2.5:32b": 32768,
    "qwen2.5:30b": 32768,
    "qwen2.5:14b": 32768,
    "qwen2.5:7b": 32768,
    "deepseek-coder:33b": 16384,
    "codestral:22b": 32768,
    "llama3.1:70b": 32768,
    "llama3.1:8b": 8192,
    "mistral:7b": 8192,
    
    # OpenRouter models (cloud)
    "deepseek/deepseek-chat": 64000,
    "deepseek/deepseek-coder": 64000,
    "anthropic/claude-3.5-sonnet": 8192,
    "anthropic/claude-sonnet-4": 8192,
    "anthropic/claude-3-opus": 4096,
    
    # Gemini models (cloud)
    "gemini-1.5-pro": 8192,
    "gemini-1.5-flash": 8192,
    "gemini-2.0-flash-exp": 8192,
    
    # Default for unknown models
    "default": 32768,
}


def get_model_max_tokens(provider: str, model: str) -> int:
    """Get max output tokens for a model"""
    # Try exact match first
    if model in MODEL_MAX_TOKENS:
        return MODEL_MAX_TOKENS[model]
    
    # Try partial match (e.g., "qwen2.5:32b-instruct-q4_K_M" -> "qwen2.5:32b")
    for key in MODEL_MAX_TOKENS:
        if model.startswith(key):
            return MODEL_MAX_TOKENS[key]
    
    # Default fallback
    return MODEL_MAX_TOKENS["default"]


@dataclass
class Task:
    """A scheduled task"""
    id: str
    prompt: str
    task_type: str = "code_generation"
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING

    # Execution settings
    provider: Optional[ProviderType] = None
    model: Optional[str] = None
    system_prompt: Optional[str] = None
    max_tokens: Optional[int] = None  # None = auto-detect from model
    temperature: float = 0.7

    # RAG settings
    needs_rag: bool = True
    rag_query: Optional[str] = None
    rag_context: Optional[str] = None

    # Dependencies
    depends_on: List[str] = field(default_factory=list)
    blocks: List[str] = field(default_factory=list)

    # Results
    result: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[Dict] = None
    cost: float = 0.0

    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def is_local(self) -> bool:
        """Check if task uses local model"""
        return self.provider == "ollama"


@dataclass
class SchedulerEvent:
    """Event emitted by scheduler"""
    type: str
    task_id: str
    agent: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


class LocalModelManager:
    """
    Manages local model memory

    Only allows one local model to run at a time.
    Clears VRAM/RAM cache between model switches.
    """

    def __init__(self, ollama_url: Optional[str] = None):
        self.ollama_url = ollama_url or "http://localhost:11434"
        self._current_model: Optional[str] = None
        self._lock = asyncio.Lock()
        self._memory_threshold_mb = 1024  # 1GB threshold

    def get_available_memory_mb(self) -> int:
        """Get available system memory in MB"""
        mem = psutil.virtual_memory()
        return int(mem.available / 1024 / 1024)

    def get_gpu_memory_mb(self) -> Optional[int]:
        """Get available GPU memory (if nvidia-smi available)"""
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return int(result.stdout.strip().split("\n")[0])
        except Exception:
            pass
        return None

    async def acquire(self, model: str) -> bool:
        """
        Acquire lock for a local model

        If a different model is currently loaded, unload it first.
        Returns True if model can be loaded.
        """
        async with self._lock:
            if self._current_model == model:
                return True

            # Check memory
            available = self.get_available_memory_mb()
            gpu_mem = self.get_gpu_memory_mb()

            if available < self._memory_threshold_mb and gpu_mem is None:
                return False

            # Unload current model if different
            if self._current_model:
                await self._unload_model(self._current_model)

            self._current_model = model
            return True

    async def release(self, model: str, unload: bool = False):
        """Release model lock, optionally unloading it"""
        async with self._lock:
            if unload and self._current_model == model:
                await self._unload_model(model)
                self._current_model = None

    async def _unload_model(self, model: str):
        """Unload model from Ollama to free memory"""
        import aiohttp

        try:
            async with aiohttp.ClientSession() as session:
                # Ollama doesn't have explicit unload, but we can use generate with keep_alive=0
                payload = {
                    "model": model,
                    "keep_alive": 0,
                }
                async with session.post(f"{self.ollama_url}/api/generate", json=payload):
                    pass
        except Exception:
            pass

    async def clear_cache(self):
        """Force clear all model cache"""
        if self._current_model:
            await self._unload_model(self._current_model)
            self._current_model = None


class AgentScheduler:
    """
    Main scheduler for AI agent orchestration

    Features:
    - Priority-based task queue
    - Local model memory management (one at a time)
    - RAG context injection
    - Cost tracking
    - Event streaming for TUI

    Usage:
        scheduler = AgentScheduler()

        # Add RAG retriever
        scheduler.set_rag_retriever(my_rag_function)

        # Execute task
        async for event in scheduler.execute("Write a REST API"):
            print(event)
    """

    def __init__(
        self,
        ai_caller: Optional[AICaller] = None,
        local_model_manager: Optional[LocalModelManager] = None,
        max_concurrent_cloud: int = 3,
        project_root: Optional[str] = None,
        debug_tool_parsing: bool = False,
    ):
        self.caller = ai_caller or AICaller()
        self.local_manager = local_model_manager or LocalModelManager()
        self.max_concurrent_cloud = max_concurrent_cloud
        self.project_root = Path(project_root or ".").resolve()
        self.debug_tool_parsing = debug_tool_parsing

        # Task management
        self._tasks: Dict[str, Task] = {}
        self._queue: deque[str] = deque()
        self._running: Dict[str, asyncio.Task] = {}

        # Concurrency control
        self._cloud_semaphore = asyncio.Semaphore(max_concurrent_cloud)
        self._local_lock = asyncio.Lock()

        # RAG integration
        self._rag_retriever: Optional[Callable] = None

        # Tool system
        self.tool_registry = ToolRegistry()
        self.file_ops = FileOperations(project_root=str(self.project_root), sandbox=True)
        self.tool_executor: Optional[ToolExecutor] = None  # Initialized lazily with RAG

        # Stats
        self.total_tasks = 0
        self.completed_tasks = 0
        self.total_cost = 0.0

    def set_rag_retriever(self, retriever: Callable[[str], AsyncGenerator[Dict, None]]):
        """
        Set RAG retriever function

        The retriever should be an async generator that yields:
        {"type": "chunk", "content": "...", "source": "..."}
        {"type": "done", "total_chunks": N}
        """
        self._rag_retriever = retriever

        # Create async RAG retriever for tool executor
        async def rag_for_tools(query: str) -> str:
            """Wrapper to collect RAG chunks into a string"""
            chunks = []
            async for result in retriever(query):
                if result["type"] == "chunk":
                    chunks.append(f"[{result.get('source', 'unknown')}]\n{result['content']}")
            return "\n\n---\n\n".join(chunks) if chunks else "(No relevant context found)"

        # Initialize tool executor with RAG
        self.tool_executor = ToolExecutor(
            project_root=str(self.project_root),
            file_ops=self.file_ops,
            rag_retriever=rag_for_tools,
            sandbox=True,
        )

    def _ensure_tool_executor(self):
        """Ensure tool executor is initialized (without RAG if not set)"""
        if self.tool_executor is None:
            self.tool_executor = ToolExecutor(
                project_root=str(self.project_root),
                file_ops=self.file_ops,
                rag_retriever=None,
                sandbox=True,
            )

    async def _retrieve_rag_context(self, task: Task) -> AsyncGenerator[SchedulerEvent, None]:
        """Retrieve RAG context for a task"""
        if not self._rag_retriever or not task.needs_rag:
            return

        query = task.rag_query or task.prompt

        yield SchedulerEvent(
            type="rag_start",
            task_id=task.id,
            agent="RAG",
            data={"query": query[:50]},
        )

        chunks = []
        try:
            async for result in self._rag_retriever(query):
                if result["type"] == "chunk":
                    chunks.append(result["content"])
                    yield SchedulerEvent(
                        type="rag_chunk",
                        task_id=task.id,
                        agent="RAG",
                        data={"source": result.get("source", ""), "preview": result["content"][:100]},
                    )
                elif result["type"] == "done":
                    yield SchedulerEvent(
                        type="rag_complete",
                        task_id=task.id,
                        agent="RAG",
                        data={"total_chunks": result.get("total_chunks", len(chunks))},
                    )

            # Combine chunks into context
            if chunks:
                task.rag_context = "\n\n---\n\n".join(chunks)

        except Exception as e:
            yield SchedulerEvent(
                type="rag_error",
                task_id=task.id,
                agent="RAG",
                data={"error": str(e)},
            )

    def create_task(
        self,
        prompt: str,
        task_type: str = "code_generation",
        priority: TaskPriority = TaskPriority.NORMAL,
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        needs_rag: bool = True,
        depends_on: Optional[List[str]] = None,
    ) -> Task:
        """Create a new task"""
        task = Task(
            id=str(uuid.uuid4())[:8],
            prompt=prompt,
            task_type=task_type,
            priority=priority,
            provider=provider,
            model=model,
            system_prompt=system_prompt,
            needs_rag=needs_rag,
            depends_on=depends_on or [],
        )

        self._tasks[task.id] = task
        self.total_tasks += 1

        return task

    async def execute(
        self,
        prompt: str,
        task_type: str = "code_generation",
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        needs_rag: bool = True,
        stream: bool = True,
    ) -> AsyncGenerator[SchedulerEvent, None]:
        """
        Execute a single task with full event streaming

        This is the main entry point for the TUI.

        Yields SchedulerEvents:
        - task_created
        - rag_start, rag_chunk, rag_complete
        - agent_start
        - code_token (streaming)
        - agent_progress
        - agent_complete / agent_error
        - task_complete
        """
        # Create task
        task = self.create_task(
            prompt=prompt,
            task_type=task_type,
            provider=provider,
            model=model,
            system_prompt=system_prompt,
            needs_rag=needs_rag,
        )

        yield SchedulerEvent(
            type="task_created",
            task_id=task.id,
            data={"prompt": prompt[:50], "task_type": task_type},
        )

        # Auto-select provider and model if not specified
        if not task.provider:
            task.provider, task.model = self._select_provider_model(task_type)

        # Auto-detect max_tokens if not set
        if task.max_tokens is None:
            task.max_tokens = get_model_max_tokens(task.provider, task.model)
            
        yield SchedulerEvent(
            type="routing_complete",
            task_id=task.id,
            agent=task.provider,
            data={
                "model": task.model,
                "provider": task.provider,
                "max_tokens": task.max_tokens,
            },
        )

        # RAG retrieval
        if task.needs_rag and self._rag_retriever:
            task.status = TaskStatus.WAITING_RAG
            async for event in self._retrieve_rag_context(task):
                yield event

        # Execute with appropriate concurrency control
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now()

        agent_name = f"{task.provider}:{task.model}" if task.model else task.provider

        yield SchedulerEvent(
            type="agent_start",
            task_id=task.id,
            agent=agent_name,
            data={"task": task.prompt[:50]},
        )

        try:
            if task.is_local:
                # Local model - acquire lock and manage memory
                async with self._local_lock:
                    if not await self.local_manager.acquire(task.model):
                        raise RuntimeError("Insufficient memory for local model")

                    async for event in self._execute_task(task, stream):
                        yield event

                    # Release but keep model loaded for potential reuse
                    await self.local_manager.release(task.model, unload=False)
            else:
                # Cloud model - use semaphore for concurrency
                async with self._cloud_semaphore:
                    async for event in self._execute_task(task, stream):
                        yield event

            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            self.completed_tasks += 1
            self.total_cost += task.cost

            yield SchedulerEvent(
                type="agent_complete",
                task_id=task.id,
                agent=agent_name,
                data={
                    "tokens_in": task.usage.get("input_tokens", 0) if task.usage else 0,
                    "tokens_out": task.usage.get("output_tokens", 0) if task.usage else 0,
                    "cost": task.cost,
                },
            )

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = datetime.now()

            yield SchedulerEvent(
                type="agent_error",
                task_id=task.id,
                agent=agent_name,
                data={"error": str(e)},
            )

        yield SchedulerEvent(
            type="task_complete",
            task_id=task.id,
            data={
                "status": task.status.value,
                "duration": (task.completed_at - task.started_at).total_seconds() if task.started_at else 0,
            },
        )

    async def _execute_task(self, task: Task, stream: bool) -> AsyncGenerator[SchedulerEvent, None]:
        """Execute a single task"""
        # Ensure tool executor is ready
        self._ensure_tool_executor()

        # Build system prompt starting with RAG context (if available)
        system_prompt = task.system_prompt or ""

        # INJECT RAG CONTEXT INTO SYSTEM PROMPT (higher authority than user prompt!)
        if task.rag_context:
            rag_instructions = f"""
IMPORTANT CONTEXT AND INSTRUCTIONS FROM PROJECT DOCUMENTATION:
═══════════════════════════════════════════════════════════════

The following information has been retrieved from the project documentation
and represents the REQUIRED way to accomplish tasks in this project.
You MUST follow these guidelines exactly.

{task.rag_context}

═══════════════════════════════════════════════════════════════
END OF PROJECT DOCUMENTATION
"""
            system_prompt = f"{rag_instructions}\n\n{system_prompt}" if system_prompt else rag_instructions

        # Build tool definitions
        tools_prompt = format_tools_for_prompt(self.tool_registry)

        # Add language capability reminder
        language_reminder = """
You can write code in ANY programming language. When saving files, use appropriate extensions:
- Python: .py
- JavaScript/TypeScript: .js, .jsx, .ts, .tsx
- Rust: .rs
- Go: .go
- C/C++: .c, .cpp, .h, .hpp
- Java: .java
Choose the best language for the task, or use the language specified by the user.
"""

        # Add tool invocation format reminder
        tool_format_reminder = """
═══════════════════════════════════════════════════════════════
CRITICAL TOOL CALLING RULES - READ CAREFULLY:
═══════════════════════════════════════════════════════════════

When you need to call a tool, output ONLY raw XML. No other text.

✓ CORRECT FORMAT:
<tool name="write_file">
  <path>example.py</path>
  <content>print("hello")</content>
</tool>

✗ WRONG - DO NOT DO THIS:
```xml
<tool name="write_file">...
```

✗ WRONG - DO NOT DO THIS:
Here's the tool call:
<tool name="write_file">...

✗ WRONG - DO NOT DO THIS:
<tool name="write_file">...</tool>
This will create the file.

RULES:
1. Output raw XML tool tags with NO markdown fences (no ```)
2. Output ONLY tool calls, NO explanatory text before/after
3. Multiple tools can be called sequentially
4. You may explain your reasoning BEFORE tool calls, then output ONLY XML

ABSOLUTELY CRITICAL:
- When the user asks you to CREATE, WRITE, or BUILD something, you MUST use tools
- DO NOT just show code in markdown - that does nothing!
- Use <tool name="write_file"> to actually create files
- Example: User says "create hello.py" → You MUST use write_file tool, NOT markdown
═══════════════════════════════════════════════════════════════
"""

        # Assemble system prompt in order of priority
        system_parts = []
        
        # 1. FIRST: Tool calling rules (highest priority - seen first!)
        system_parts.append(tool_format_reminder)
        
        # 2. RAG context (if available)
        if task.rag_context:
            rag_instructions = f"""
IMPORTANT CONTEXT AND INSTRUCTIONS FROM PROJECT DOCUMENTATION:
═══════════════════════════════════════════════════════════════

The following information has been retrieved from the project documentation
and represents the REQUIRED way to accomplish tasks in this project.
You MUST follow these guidelines exactly.

{task.rag_context}

═══════════════════════════════════════════════════════════════
END OF PROJECT DOCUMENTATION
"""
            system_parts.append(rag_instructions)
        
        # 3. Language reminder
        language_reminder = """
You can write code in ANY programming language. When saving files, use appropriate extensions:
- Python: .py
- JavaScript/TypeScript: .js, .jsx, .ts, .tsx
- Rust: .rs
- Go: .go
- C/C++: .c, .cpp, .h, .hpp
- Java: .java
Choose the best language for the task, or use the language specified by the user.
"""
        system_parts.append(language_reminder)
        
        # 4. Tool definitions
        if tools_prompt:
            system_parts.append(tools_prompt)
        
        # 5. REPEAT tool calling rules at the end for emphasis!
        system_parts.append("""
REMINDER: To create files, use XML tools like:
<tool name="write_file"><path>file.ext</path><content>...</content></tool>
NO markdown code blocks! Output raw XML only when calling tools!
""")
        
        # 6. Finally, any custom system prompt
        if system_prompt:
            system_parts.append(system_prompt)
        
        # Combine all parts
        system_prompt = "\n\n".join(system_parts)

        # User prompt stays clean - just the task
        full_prompt = task.prompt

        if stream:
            total_content = ""
            token_count = 0

            async for chunk in self.caller.stream(
                prompt=full_prompt,
                provider=task.provider,
                model=task.model,
                system_prompt=system_prompt,
                max_tokens=task.max_tokens,
                temperature=task.temperature,
            ):
                if chunk.content:
                    total_content += chunk.content
                    token_count += 1

                    yield SchedulerEvent(
                        type="code_token",
                        task_id=task.id,
                        data={"token": chunk.content},
                    )

                    # Progress updates every 20 tokens
                    if token_count % 20 == 0:
                        yield SchedulerEvent(
                            type="agent_progress",
                            task_id=task.id,
                            data={"tokens": token_count},
                        )

                if chunk.is_final and chunk.usage:
                    task.usage = {
                        "input_tokens": chunk.usage.input_tokens,
                        "output_tokens": chunk.usage.output_tokens,
                    }
                    task.cost = self.caller.total_cost - (self.total_cost + task.cost)

            task.result = total_content

            # Parse and execute tool calls
            async for event in self._execute_tool_calls(task):
                yield event

        else:
            response = await self.caller.generate(
                prompt=full_prompt,
                provider=task.provider,
                model=task.model,
                system_prompt=system_prompt,
                max_tokens=task.max_tokens,
                temperature=task.temperature,
            )

            task.result = response.content
            task.usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
            task.cost = response.cost

            # Parse and execute tool calls
            async for event in self._execute_tool_calls(task):
                yield event

            yield SchedulerEvent(
                type="code_complete",
                task_id=task.id,
                data={"content": response.content},
            )

    async def _execute_tool_calls(self, task: Task) -> AsyncGenerator[SchedulerEvent, None]:
        """Parse and execute any tool calls in the task result"""
        if not task.result:
            return

        # Parse tool calls from response
        tool_calls = ToolParser.parse(task.result)

        if not tool_calls:
            # Fall back to legacy markdown code block extraction
            async for event in self._save_generated_files(task):
                yield event
            return

        # Execute each tool call
        for call in tool_calls:
            # Include parsed params in the event for debugging
            yield SchedulerEvent(
                type="tool_call_start",
                task_id=task.id,
                agent="ToolExecutor",
                data={
                    "tool": call.name,
                    "parameters": {k: (v[:50] + '...' if len(v) > 50 else v) for k, v in call.parameters.items()},
                    "param_keys": list(call.parameters.keys()),
                },
            )

            result = await self.tool_executor.execute(call)

            if result.status == ToolStatus.SUCCESS:
                yield SchedulerEvent(
                    type="tool_call_result",
                    task_id=task.id,
                    agent="ToolExecutor",
                    data={
                        "tool": call.name,
                        "status": "success",
                        "result": str(result.result)[:500] if result.result else None,
                        "file_path": result.file_path,
                    },
                )

                # Emit file events for file operations
                if result.file_path and call.name in ("write_file", "create_file"):
                    yield SchedulerEvent(
                        type="file_created",
                        task_id=task.id,
                        data={"path": result.file_path},
                    )
                elif result.file_path and call.name == "edit_file":
                    yield SchedulerEvent(
                        type="file_modified",
                        task_id=task.id,
                        data={"path": result.file_path},
                    )
                elif result.file_path and call.name == "delete_file":
                    yield SchedulerEvent(
                        type="file_deleted",
                        task_id=task.id,
                        data={"path": result.file_path},
                    )
            else:
                yield SchedulerEvent(
                    type="tool_call_error",
                    task_id=task.id,
                    agent="ToolExecutor",
                    data={
                        "tool": call.name,
                        "status": "error",
                        "error": result.error,
                    },
                )

    def _select_provider_model(self, task_type: str) -> tuple[ProviderType, str]:
        """Select provider and model based on task type"""
        routing = {
            "code_generation": ("openrouter", "deepseek/deepseek-chat"),
            "code_review": ("openrouter", "anthropic/claude-sonnet-4"),
            "research": ("gemini", "gemini-1.5-flash"),
            "chat": ("gemini", "gemini-1.5-flash"),
            "simple": ("gemini", "gemini-1.5-flash"),
            "complex": ("openrouter", "anthropic/claude-sonnet-4"),
        }
        return routing.get(task_type, ("gemini", "gemini-1.5-flash"))

    async def execute_batch(
        self,
        tasks: List[Dict[str, Any]],
        parallel_cloud: bool = True,
    ) -> AsyncGenerator[SchedulerEvent, None]:
        """
        Execute multiple tasks

        Local tasks run sequentially (memory constraints).
        Cloud tasks can run in parallel (up to max_concurrent_cloud).
        """
        created_tasks = []

        for task_def in tasks:
            task = self.create_task(**task_def)
            created_tasks.append(task)

            yield SchedulerEvent(
                type="task_created",
                task_id=task.id,
                data={"prompt": task.prompt[:50]},
            )

        # Separate local and cloud tasks
        local_tasks = [t for t in created_tasks if t.is_local]
        cloud_tasks = [t for t in created_tasks if not t.is_local]

        # Execute cloud tasks in parallel
        if cloud_tasks and parallel_cloud:
            async def run_cloud_task(task):
                events = []
                async for event in self.execute(
                    task.prompt,
                    task_type=task.task_type,
                    provider=task.provider,
                    model=task.model,
                ):
                    events.append(event)
                return events

            cloud_results = await asyncio.gather(
                *[run_cloud_task(t) for t in cloud_tasks],
                return_exceptions=True,
            )

            for events in cloud_results:
                if isinstance(events, list):
                    for event in events:
                        yield event

        # Execute local tasks sequentially
        for task in local_tasks:
            async for event in self.execute(
                task.prompt,
                task_type=task.task_type,
                provider=task.provider,
                model=task.model,
            ):
                yield event

            # Clear cache between local models if switching
            await self.local_manager.clear_cache()

    def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics"""
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "total_cost": self.total_cost,
            "caller_stats": self.caller.get_stats(),
            "running_tasks": len(self._running),
            "queued_tasks": len(self._queue),
        }

    async def cleanup(self):
        """Cleanup resources"""
        await self.local_manager.clear_cache()
        await self.caller.close()

    async def _save_generated_files(self, task: Task) -> None:
        """Extract and save files from generated content"""
        if not task.result:
            return

        # Pattern to match code blocks with filenames: ```language:filename or ```filename
        # e.g., ```python:script.py ... ``` or ```rust:src/main.rs ... ```
        pattern = r"```(?:\w+)?[:/]([\w/.-]+)\n(.*?)```"
        
        matches = re.finditer(pattern, task.result, re.DOTALL)
        
        for match in matches:
            filename = match.group(1).strip()
            content = match.group(2)
            
            try:
                # Ensure directory exists
                path = Path(filename)
                if path.parent:
                    path.parent.mkdir(parents=True, exist_ok=True)
                
                # Write file
                with open(filename, "w") as f:
                    f.write(content)
                    
                yield SchedulerEvent(
                    type="file_created",
                    task_id=task.id,
                    data={"path": str(path.absolute())},
                )
                
            except Exception as e:
                yield SchedulerEvent(
                    type="agent_error",
                    task_id=task.id,
                    agent="Scheduler",
                    data={"error": f"Failed to save {filename}: {e}"},
                )


# ============================================================================
# RAG Integration Helper
# ============================================================================

def create_rag_retriever(dsn: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Create a RAG retriever function compatible with the scheduler

    Uses your existing pgvector setup from build_context.py
    """
    import psycopg
    from psycopg.rows import dict_row
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(model_name)

    def pgvector_literal(vec):
        return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"

    async def retrieve(query: str, k: int = 5) -> AsyncGenerator[Dict, None]:
        """Retrieve relevant chunks from RAG database"""
        # Generate embedding
        query_vec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
        qlit = pgvector_literal(query_vec)

        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            rows = conn.execute(
                """
                SELECT doc_path, title, content, (embedding <=> %s::vector) AS distance
                FROM rag_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (qlit, qlit, k),
            ).fetchall()

            for row in rows:
                yield {
                    "type": "chunk",
                    "content": row["content"],
                    "source": f"{row['doc_path']} - {row['title']}",
                    "distance": row["distance"],
                }

            yield {"type": "done", "total_chunks": len(rows)}

    return retrieve
