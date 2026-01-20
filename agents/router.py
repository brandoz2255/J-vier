"""
Agent Router
Routes tasks to optimal AI models based on task type and cost
"""

from enum import Enum
from typing import Optional, Dict, Any, List, AsyncGenerator
from dataclasses import dataclass
import re

from .base import BaseAgent, AgentResponse, StreamChunk


class TaskType(Enum):
    """Task classification types"""
    CODE_GENERATION = "code_gen"
    CODE_REVIEW = "code_review"
    CODE_REFACTOR = "code_refactor"
    DEBUGGING = "debugging"
    RESEARCH = "research"
    DOCUMENTATION = "documentation"
    CHAT = "chat"
    SIMPLE_QUERY = "simple"
    COMPLEX_REASONING = "complex"
    RAG_RETRIEVAL = "rag"


class ModelType(Enum):
    """Available model types"""
    CLAUDE_OPUS = "claude-opus-4-5-20251101"
    CLAUDE_SONNET = "claude-sonnet-4-5-20250929"
    CLAUDE_HAIKU = "claude-3-5-haiku-20241022"
    DEEPSEEK_V3 = "deepseek-chat"
    DEEPSEEK_CODER = "deepseek-coder"
    GEMINI_FLASH = "gemini-1.5-flash"
    GEMINI_PRO = "gemini-1.5-pro"
    QWEN_LOCAL = "qwen2.5-coder:7b"
    QWEN_SMALL = "qwen2.5-coder:1.5b"
    LLAMA_LOCAL = "llama3.2:3b"


@dataclass
class RoutingRule:
    """Rule for routing tasks to models"""
    task_type: TaskType
    primary_model: ModelType
    fallback_model: ModelType
    requires_rag: bool = False
    max_context_tokens: int = 8192
    priority: int = 0  # Higher = more important


class TaskClassifier:
    """Classifies prompts into task types"""

    # Keywords for classification
    CODE_GEN_KEYWORDS = ["generate", "create", "write code", "implement", "build", "make a", "code for"]
    CODE_REVIEW_KEYWORDS = ["review", "check", "analyze code", "look at this", "what's wrong"]
    REFACTOR_KEYWORDS = ["refactor", "improve", "optimize", "clean up", "restructure"]
    DEBUG_KEYWORDS = ["debug", "fix", "error", "bug", "not working", "fails", "broken"]
    RESEARCH_KEYWORDS = ["search", "find", "research", "lookup", "what is", "explain", "how does"]
    DOC_KEYWORDS = ["document", "docstring", "readme", "comments", "explain code"]

    def classify(self, prompt: str, context: Optional[Dict] = None) -> TaskType:
        """Classify a prompt into a task type"""
        prompt_lower = prompt.lower()

        # Check for code generation
        if any(kw in prompt_lower for kw in self.CODE_GEN_KEYWORDS):
            return TaskType.CODE_GENERATION

        # Check for code review
        if any(kw in prompt_lower for kw in self.CODE_REVIEW_KEYWORDS):
            return TaskType.CODE_REVIEW

        # Check for refactoring
        if any(kw in prompt_lower for kw in self.REFACTOR_KEYWORDS):
            return TaskType.CODE_REFACTOR

        # Check for debugging
        if any(kw in prompt_lower for kw in self.DEBUG_KEYWORDS):
            return TaskType.DEBUGGING

        # Check for research
        if any(kw in prompt_lower for kw in self.RESEARCH_KEYWORDS):
            return TaskType.RESEARCH

        # Check for documentation
        if any(kw in prompt_lower for kw in self.DOC_KEYWORDS):
            return TaskType.DOCUMENTATION

        # Check prompt complexity
        word_count = len(prompt.split())
        if word_count < 10:
            return TaskType.SIMPLE_QUERY

        # Check for complex reasoning indicators
        if any(word in prompt_lower for word in ["analyze", "compare", "design", "architect", "trade-off"]):
            return TaskType.COMPLEX_REASONING

        # Default to chat
        return TaskType.CHAT

    def get_context_requirements(self, task_type: TaskType) -> Dict[str, Any]:
        """Get context requirements for a task type"""
        requirements = {
            TaskType.CODE_GENERATION: {"needs_rag": True, "rag_type": "spec"},
            TaskType.CODE_REVIEW: {"needs_rag": True, "rag_type": "spec"},
            TaskType.CODE_REFACTOR: {"needs_rag": True, "rag_type": "spec"},
            TaskType.DEBUGGING: {"needs_rag": True, "rag_type": "research"},
            TaskType.RESEARCH: {"needs_rag": True, "rag_type": "research"},
            TaskType.DOCUMENTATION: {"needs_rag": False},
            TaskType.CHAT: {"needs_rag": False},
            TaskType.SIMPLE_QUERY: {"needs_rag": False},
            TaskType.COMPLEX_REASONING: {"needs_rag": True, "rag_type": "both"},
        }
        return requirements.get(task_type, {"needs_rag": False})


class AgentRouter:
    """
    Routes tasks to optimal AI models

    Routing strategy:
    - DeepSeek V3: Code generation (cheap, good at code)
    - Gemini Flash: Research, simple queries (free tier)
    - Claude Sonnet: Complex reasoning, code review (quality)
    - Local Qwen: Fallback, offline, privacy-sensitive
    """

    # Cost per million tokens (input/output)
    MODEL_COSTS = {
        ModelType.CLAUDE_OPUS: (15.0, 75.0),
        ModelType.CLAUDE_SONNET: (3.0, 15.0),
        ModelType.CLAUDE_HAIKU: (0.25, 1.25),
        ModelType.DEEPSEEK_V3: (0.14, 0.28),
        ModelType.DEEPSEEK_CODER: (0.14, 0.28),
        ModelType.GEMINI_FLASH: (0.0, 0.0),  # Free tier
        ModelType.GEMINI_PRO: (0.0, 0.0),  # Free tier
        ModelType.QWEN_LOCAL: (0.0, 0.0),
        ModelType.QWEN_SMALL: (0.0, 0.0),
        ModelType.LLAMA_LOCAL: (0.0, 0.0),
    }

    # Default routing rules
    DEFAULT_RULES = [
        RoutingRule(TaskType.CODE_GENERATION, ModelType.DEEPSEEK_V3, ModelType.QWEN_LOCAL, requires_rag=True),
        RoutingRule(TaskType.CODE_REVIEW, ModelType.CLAUDE_SONNET, ModelType.DEEPSEEK_V3, requires_rag=True),
        RoutingRule(TaskType.CODE_REFACTOR, ModelType.DEEPSEEK_V3, ModelType.QWEN_LOCAL, requires_rag=True),
        RoutingRule(TaskType.DEBUGGING, ModelType.CLAUDE_SONNET, ModelType.DEEPSEEK_V3, requires_rag=True),
        RoutingRule(TaskType.RESEARCH, ModelType.GEMINI_FLASH, ModelType.QWEN_LOCAL, requires_rag=True),
        RoutingRule(TaskType.DOCUMENTATION, ModelType.GEMINI_FLASH, ModelType.QWEN_LOCAL),
        RoutingRule(TaskType.CHAT, ModelType.CLAUDE_SONNET, ModelType.GEMINI_FLASH),
        RoutingRule(TaskType.SIMPLE_QUERY, ModelType.GEMINI_FLASH, ModelType.QWEN_SMALL),
        RoutingRule(TaskType.COMPLEX_REASONING, ModelType.CLAUDE_SONNET, ModelType.DEEPSEEK_V3, requires_rag=True),
    ]

    def __init__(self):
        self.classifier = TaskClassifier()
        self.agents: Dict[ModelType, BaseAgent] = {}
        self.rules = {rule.task_type: rule for rule in self.DEFAULT_RULES}
        self._usage_stats = {
            "total_tokens": 0,
            "total_cost": 0.0,
            "calls_by_model": {},
            "calls_by_task": {},
        }

    def register_agent(self, model_type: ModelType, agent: BaseAgent) -> None:
        """Register an agent for a model type"""
        self.agents[model_type] = agent

    def get_rule(self, task_type: TaskType) -> RoutingRule:
        """Get routing rule for task type"""
        return self.rules.get(task_type, self.DEFAULT_RULES[-1])

    def select_model(
        self,
        task_type: TaskType,
        prefer_local: bool = False,
        prefer_cheap: bool = False,
    ) -> ModelType:
        """Select optimal model for task type"""
        rule = self.get_rule(task_type)

        if prefer_local:
            # Check if local model is available
            if ModelType.QWEN_LOCAL in self.agents:
                return ModelType.QWEN_LOCAL
            if ModelType.LLAMA_LOCAL in self.agents:
                return ModelType.LLAMA_LOCAL

        if prefer_cheap:
            # Sort available models by cost
            available = [m for m in self.agents.keys()]
            if available:
                available.sort(key=lambda m: sum(self.MODEL_COSTS.get(m, (0, 0))))
                return available[0]

        # Use primary model if available
        if rule.primary_model in self.agents:
            return rule.primary_model

        # Fall back
        if rule.fallback_model in self.agents:
            return rule.fallback_model

        # Use any available agent
        if self.agents:
            return next(iter(self.agents.keys()))

        raise RuntimeError("No agents registered")

    async def route(
        self,
        prompt: str,
        context: Optional[str] = None,
        system_prompt: Optional[str] = None,
        prefer_local: bool = False,
        prefer_cheap: bool = False,
        stream: bool = True,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Route a task to the appropriate model and execute it

        Yields events from the agent execution
        """
        # Classify task
        task_type = self.classifier.classify(prompt)
        context_req = self.classifier.get_context_requirements(task_type)

        yield {
            "type": "routing",
            "task_type": task_type.value,
            "needs_rag": context_req.get("needs_rag", False),
        }

        # Select model
        model_type = self.select_model(task_type, prefer_local, prefer_cheap)
        agent = self.agents.get(model_type)

        if not agent:
            yield {"type": "error", "message": f"No agent available for {model_type.value}"}
            return

        yield {
            "type": "model_selected",
            "model": model_type.value,
            "agent": agent.name,
            "cost_input": self.MODEL_COSTS[model_type][0],
            "cost_output": self.MODEL_COSTS[model_type][1],
        }

        # Build full prompt with context
        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\n---\n\nTask: {prompt}"

        # Execute through agent
        async for event in agent.execute(full_prompt, system_prompt, stream=stream):
            yield event

            # Track usage
            if event["type"] == "complete":
                self._update_stats(model_type, task_type, event)

    def _update_stats(self, model: ModelType, task: TaskType, event: Dict) -> None:
        """Update usage statistics"""
        usage = event.get("usage", {})
        cost = event.get("cost", 0.0)
        tokens = usage.get("total_tokens", 0)

        self._usage_stats["total_tokens"] += tokens
        self._usage_stats["total_cost"] += cost

        # By model
        model_key = model.value
        if model_key not in self._usage_stats["calls_by_model"]:
            self._usage_stats["calls_by_model"][model_key] = {"calls": 0, "tokens": 0, "cost": 0.0}
        self._usage_stats["calls_by_model"][model_key]["calls"] += 1
        self._usage_stats["calls_by_model"][model_key]["tokens"] += tokens
        self._usage_stats["calls_by_model"][model_key]["cost"] += cost

        # By task
        task_key = task.value
        if task_key not in self._usage_stats["calls_by_task"]:
            self._usage_stats["calls_by_task"][task_key] = {"calls": 0, "tokens": 0, "cost": 0.0}
        self._usage_stats["calls_by_task"][task_key]["calls"] += 1
        self._usage_stats["calls_by_task"][task_key]["tokens"] += tokens
        self._usage_stats["calls_by_task"][task_key]["cost"] += cost

    def get_stats(self) -> Dict[str, Any]:
        """Get routing statistics"""
        return self._usage_stats.copy()

    def estimate_cost(self, task_type: TaskType, estimated_tokens: int = 1000) -> float:
        """Estimate cost for a task"""
        model = self.select_model(task_type)
        input_cost, output_cost = self.MODEL_COSTS.get(model, (0, 0))
        # Assume 1:2 input:output ratio
        return (estimated_tokens / 3 * input_cost + estimated_tokens * 2 / 3 * output_cost) / 1_000_000
