"""
Base Agent Definition
Common interface for all AI providers
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncGenerator, Dict, Any, Optional, List
from enum import Enum
from datetime import datetime
import asyncio


class AgentState(Enum):
    """Agent execution states"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    STREAMING = "streaming"
    WAITING = "waiting"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class TokenUsage:
    """Token usage tracking"""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    def __post_init__(self):
        if self.total_tokens == 0:
            self.total_tokens = self.input_tokens + self.output_tokens


@dataclass
class AgentResponse:
    """Response from an agent"""
    content: str
    usage: TokenUsage
    model: str
    finish_reason: str = "stop"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamChunk:
    """A chunk from streaming response"""
    content: str
    is_final: bool = False
    usage: Optional[TokenUsage] = None


class BaseAgent(ABC):
    """
    Abstract base class for AI agents

    All providers (DeepSeek, Gemini, Claude, Local) implement this interface.
    """

    def __init__(
        self,
        name: str,
        model: str,
        cost_per_million_input: float = 0.0,
        cost_per_million_output: float = 0.0,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        self.name = name
        self.model = model
        self.cost_per_million_input = cost_per_million_input
        self.cost_per_million_output = cost_per_million_output
        self.max_tokens = max_tokens
        self.temperature = temperature

        self.state = AgentState.IDLE
        self.current_task: Optional[str] = None
        self.total_usage = TokenUsage()
        self.total_cost = 0.0
        self.last_active: Optional[datetime] = None
        self._is_initialized = False

    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize the agent (check API keys, load models, etc.)"""
        pass

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[str] = None,
    ) -> AgentResponse:
        """Generate a complete response"""
        pass

    @abstractmethod
    async def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[str] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream a response token by token"""
        pass

    async def ensure_initialized(self) -> bool:
        """Ensure agent is initialized"""
        if not self._is_initialized:
            self.state = AgentState.INITIALIZING
            self._is_initialized = await self.initialize()
            self.state = AgentState.IDLE if self._is_initialized else AgentState.ERROR
        return self._is_initialized

    def calculate_cost(self, usage: TokenUsage) -> float:
        """Calculate cost for token usage"""
        input_cost = (usage.input_tokens / 1_000_000) * self.cost_per_million_input
        output_cost = (usage.output_tokens / 1_000_000) * self.cost_per_million_output
        return input_cost + output_cost

    def update_usage(self, usage: TokenUsage) -> None:
        """Update cumulative usage stats"""
        self.total_usage.input_tokens += usage.input_tokens
        self.total_usage.output_tokens += usage.output_tokens
        self.total_usage.total_tokens += usage.total_tokens
        self.total_cost += self.calculate_cost(usage)
        self.last_active = datetime.now()

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics"""
        return {
            "name": self.name,
            "model": self.model,
            "state": self.state.value,
            "total_tokens": self.total_usage.total_tokens,
            "total_cost": self.total_cost,
            "last_active": self.last_active.isoformat() if self.last_active else None,
        }

    async def execute(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[str] = None,
        stream: bool = True,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Execute a task and yield events

        Events:
        - {"type": "start", "agent": name, "task": prompt}
        - {"type": "token", "content": str}
        - {"type": "progress", "percent": int}
        - {"type": "complete", "content": str, "usage": dict, "cost": float}
        - {"type": "error", "message": str}
        """
        if not await self.ensure_initialized():
            yield {"type": "error", "message": f"Failed to initialize {self.name}"}
            return

        self.state = AgentState.ACTIVE
        self.current_task = prompt[:50]
        yield {"type": "start", "agent": self.name, "task": self.current_task}

        try:
            if stream:
                self.state = AgentState.STREAMING
                full_content = ""
                chunk_count = 0

                async for chunk in self.stream(prompt, system_prompt, context):
                    full_content += chunk.content
                    chunk_count += 1
                    yield {"type": "token", "content": chunk.content}

                    # Approximate progress (streaming doesn't know total)
                    if chunk_count % 10 == 0:
                        yield {"type": "progress", "percent": min(90, chunk_count)}

                    if chunk.is_final and chunk.usage:
                        self.update_usage(chunk.usage)
                        yield {
                            "type": "complete",
                            "content": full_content,
                            "usage": {
                                "input_tokens": chunk.usage.input_tokens,
                                "output_tokens": chunk.usage.output_tokens,
                                "total_tokens": chunk.usage.total_tokens,
                            },
                            "cost": self.calculate_cost(chunk.usage),
                        }
            else:
                response = await self.generate(prompt, system_prompt, context)
                self.update_usage(response.usage)
                yield {
                    "type": "complete",
                    "content": response.content,
                    "usage": {
                        "input_tokens": response.usage.input_tokens,
                        "output_tokens": response.usage.output_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    "cost": self.calculate_cost(response.usage),
                }

        except Exception as e:
            self.state = AgentState.ERROR
            yield {"type": "error", "message": str(e)}
            return

        self.state = AgentState.COMPLETED
        yield {"type": "progress", "percent": 100}

    async def cleanup(self) -> None:
        """Cleanup resources (override for local models)"""
        self.state = AgentState.IDLE
        self.current_task = None


class CodeAgent(BaseAgent):
    """
    Specialized agent for code generation

    Adds code-specific features like:
    - Language detection
    - Code extraction from markdown
    - Syntax validation hints
    """

    SYSTEM_PROMPT = """You are an expert software engineer capable of working with any programming language.
Generate clean, well-documented code following best practices for the target language.

Follow these rules:
- Use clear, descriptive variable and function names
- Add appropriate documentation (comments, docstrings/JSDoc/rustdoc/etc.)
- Handle errors appropriately using language-specific error handling patterns
- Follow language-specific conventions and style guides
- Keep code modular and testable

Supported languages include but are not limited to:
Python, JavaScript, TypeScript, Rust, Go, C, C++, Java, Kotlin, Swift, Ruby, PHP, C#, and many others.

When generating code:
1. Infer the target language from the user's request or context
2. Use appropriate file extensions (.py, .js, .ts, .rs, .go, .cpp, .java, etc.)
3. Follow language-specific idioms and best practices
4. Use the write_file tool to save your code with the correct extension"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def extract_code(self, response: str) -> List[tuple[str, str]]:
        """Extract code blocks from markdown response"""
        import re
        pattern = r"```(\w+)?\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        return [(lang or "plaintext", code.strip()) for lang, code in matches]

    async def generate_code(
        self,
        task: str,
        language: Optional[str] = None,
        context: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate code for a specific task"""
        if language:
            prompt = f"Write {language} code to: {task}"
        else:
            # Let the LLM infer language from task description
            prompt = f"Generate code to: {task}"

        if context:
            prompt = f"Using this context:\n{context}\n\n{prompt}"

        async for event in self.execute(prompt, self.SYSTEM_PROMPT, stream=True):
            yield event
