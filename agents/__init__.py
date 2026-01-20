"""
Agent System Package
Unified AI calling with scheduling and resource management

Modules:
- ai_caller: Single interface for Ollama/OpenRouter/Gemini
- scheduler: Task orchestration with RAG integration
- router: Task classification and model selection
- base: Base agent classes and data types
- tools: Tool system for LLM-invoked file operations
- rag_tool: On-demand RAG retrieval
"""

from .ai_caller import (
    AICaller,
    AIResponse,
    StreamChunk,
    TokenUsage,
    ModelRegistry,
    OllamaProvider,
    OpenRouterProvider,
    GeminiProvider,
)

from .scheduler import (
    AgentScheduler,
    Task,
    TaskStatus,
    TaskPriority,
    SchedulerEvent,
    LocalModelManager,
    create_rag_retriever,
)

from .router import (
    AgentRouter,
    TaskType,
    ModelType,
    TaskClassifier,
    RoutingRule,
)

from .base import (
    BaseAgent,
    AgentState,
    AgentResponse,
    CodeAgent,
)

from .tools import (
    ToolRegistry,
    ToolParser,
    ToolExecutor,
    ToolCall,
    ToolResult,
    ToolStatus,
    ToolDefinition,
    format_tools_for_prompt,
    parse_tool_calls,
    has_tool_calls,
)

from .rag_tool import (
    RAGTool,
    RAGChunk,
    create_rag_tool,
)

__all__ = [
    # AI Caller
    "AICaller",
    "AIResponse",
    "StreamChunk",
    "TokenUsage",
    "ModelRegistry",
    "OllamaProvider",
    "OpenRouterProvider",
    "GeminiProvider",
    # Scheduler
    "AgentScheduler",
    "Task",
    "TaskStatus",
    "TaskPriority",
    "SchedulerEvent",
    "LocalModelManager",
    "create_rag_retriever",
    # Router
    "AgentRouter",
    "TaskType",
    "ModelType",
    "TaskClassifier",
    "RoutingRule",
    # Base
    "BaseAgent",
    "AgentState",
    "AgentResponse",
    "CodeAgent",
    # Tools
    "ToolRegistry",
    "ToolParser",
    "ToolExecutor",
    "ToolCall",
    "ToolResult",
    "ToolStatus",
    "ToolDefinition",
    "format_tools_for_prompt",
    "parse_tool_calls",
    "has_tool_calls",
    # RAG Tool
    "RAGTool",
    "RAGChunk",
    "create_rag_tool",
]
