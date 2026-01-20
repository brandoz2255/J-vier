"""
Agent Graph Widget
Real-time visualization of agent status, progress, and resource usage
"""

from textual.widgets import Static
from textual.reactive import reactive
from rich.text import Text
from rich.table import Table
from rich.console import RenderableType
from rich.progress import Progress, BarColumn, TextColumn, TaskID
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, List
from enum import Enum


class AgentState(Enum):
    """Agent execution states"""
    IDLE = "idle"
    QUEUED = "queued"
    ACTIVE = "active"
    WAITING = "waiting"  # Waiting for dependency
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class AgentInfo:
    """Information about a single agent"""
    name: str
    model: str
    state: AgentState = AgentState.IDLE
    task: Optional[str] = None
    progress: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    last_active: Optional[datetime] = None
    error: Optional[str] = None
    # RAG specific
    chunks_retrieved: int = 0
    # Local model specific
    memory_mb: int = 0

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


@dataclass
class AgentTask:
    """A task assigned to an agent"""
    id: str
    description: str
    agent_name: str
    priority: int = 0
    dependencies: List[str] = field(default_factory=list)
    status: str = "pending"
    result: Optional[str] = None


class AgentGraph(Static):
    """Real-time agent status visualization"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._agents: Dict[str, AgentInfo] = {}
        self._tasks: Dict[str, AgentTask] = {}
        self._total_cost: float = 0.0
        self._total_tokens: int = 0

        # Initialize default agents
        self._init_default_agents()

    def _init_default_agents(self) -> None:
        """Set up default agent roster"""
        defaults = [
            ("CodeGen", "DeepSeek V3", 0.14),
            ("Research", "Gemini Flash", 0.0),
            ("RAG", "Local Embeddings", 0.0),
            ("Planner", "Claude Sonnet", 3.0),
            ("LocalLLM", "Qwen 4B", 0.0),
        ]

        for name, model, _ in defaults:
            self._agents[name] = AgentInfo(name=name, model=model)

    def register_agent(self, name: str, model: str) -> None:
        """Register a new agent"""
        self._agents[name] = AgentInfo(name=name, model=model)
        self.refresh()

    def update_agent(self, name: str, **kwargs) -> None:
        """Update agent status"""
        if name not in self._agents:
            return

        agent = self._agents[name]

        for key, value in kwargs.items():
            if hasattr(agent, key):
                setattr(agent, key, value)

        # Update last_active timestamp
        if kwargs.get("state") == AgentState.ACTIVE:
            agent.last_active = datetime.now()

        # Track totals
        if "cost" in kwargs:
            self._total_cost += kwargs["cost"]
        if "tokens_in" in kwargs or "tokens_out" in kwargs:
            self._total_tokens = sum(a.total_tokens for a in self._agents.values())

        self.refresh()

    def set_active(self, name: str, task: str) -> None:
        """Shortcut to set agent as active with a task"""
        self.update_agent(name, state=AgentState.ACTIVE, task=task, progress=0)

    def set_progress(self, name: str, progress: int) -> None:
        """Update agent progress (0-100)"""
        self.update_agent(name, progress=min(100, max(0, progress)))

    def set_completed(self, name: str, tokens_in: int = 0, tokens_out: int = 0, cost: float = 0.0) -> None:
        """Mark agent as completed"""
        self.update_agent(
            name,
            state=AgentState.COMPLETED,
            progress=100,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
        )

    def set_idle(self, name: str) -> None:
        """Reset agent to idle"""
        self.update_agent(name, state=AgentState.IDLE, task=None, progress=0)

    def set_error(self, name: str, error: str) -> None:
        """Mark agent as errored"""
        self.update_agent(name, state=AgentState.ERROR, error=error)

    def get_active_agents(self) -> List[str]:
        """Get list of currently active agents"""
        return [name for name, agent in self._agents.items() if agent.state == AgentState.ACTIVE]

    def get_stats(self) -> Dict:
        """Get aggregate statistics"""
        return {
            "total_cost": self._total_cost,
            "total_tokens": self._total_tokens,
            "active_count": len(self.get_active_agents()),
            "agents": {name: agent.state.value for name, agent in self._agents.items()},
        }

    def _render_agent(self, agent: AgentInfo) -> Text:
        """Render a single agent's status"""
        result = Text()

        # Status indicator
        indicators = {
            AgentState.IDLE: ("", "dim"),
            AgentState.QUEUED: ("", "cyan"),
            AgentState.ACTIVE: ("", "green"),
            AgentState.WAITING: ("", "yellow"),
            AgentState.COMPLETED: ("", "green"),
            AgentState.ERROR: ("", "red"),
        }
        icon, color = indicators.get(agent.state, ("?", "white"))
        result.append(f"{icon} ", style=color)

        # Agent name
        name_style = f"bold {color}" if agent.state == AgentState.ACTIVE else color
        result.append(f"{agent.name:<10}", style=name_style)

        # Model
        result.append(f" [{agent.model}]", style="dim")
        result.append("\n")

        # Task and progress
        if agent.task:
            result.append(f"   Task: {agent.task[:40]}", style="italic")
            if len(agent.task) > 40:
                result.append("...", style="italic dim")
            result.append("\n")

            # Progress bar
            if agent.progress > 0:
                bar_width = 25
                filled = int(bar_width * agent.progress / 100)
                bar = "" * filled + "" * (bar_width - filled)
                result.append(f"   [{color}]{bar}[/{color}] {agent.progress:>3}%\n")

        # Stats line
        stats = []
        if agent.total_tokens > 0:
            stats.append(f"tok:{agent.total_tokens:,}")
        if agent.chunks_retrieved > 0:
            stats.append(f"chunks:{agent.chunks_retrieved}")
        if agent.memory_mb > 0:
            stats.append(f"mem:{agent.memory_mb}MB")
        if agent.cost > 0:
            stats.append(f"${agent.cost:.4f}")

        if stats:
            result.append(f"   {' | '.join(stats)}", style="dim")
            result.append("\n")

        # Error
        if agent.error:
            result.append(f"    {agent.error[:50]}", style="bold red")
            result.append("\n")

        return result

    def render(self) -> RenderableType:
        """Render the full agent graph"""
        output = Text()

        # Header
        output.append(" AGENT ORCHESTRATOR ", style="bold white on dark_blue")
        output.append("\n")

        # Summary stats
        active = len(self.get_active_agents())
        output.append(f" Active: ", style="dim")
        output.append(f"{active}", style="bold green" if active else "dim")
        output.append(f"  Tokens: ", style="dim")
        output.append(f"{self._total_tokens:,}", style="cyan")
        output.append(f"  Cost: ", style="dim")
        output.append(f"${self._total_cost:.4f}", style="yellow")
        output.append("\n")
        output.append("" * 40 + "\n", style="dim")

        # Render each agent
        for agent in self._agents.values():
            output.append(self._render_agent(agent))
            output.append("\n")

        return output


class CompactAgentGraph(Static):
    """Compact horizontal agent status bar"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._agents: Dict[str, AgentInfo] = {}

    def update_agent(self, name: str, state: AgentState, progress: int = 0) -> None:
        if name not in self._agents:
            self._agents[name] = AgentInfo(name=name, model="")
        self._agents[name].state = state
        self._agents[name].progress = progress
        self.refresh()

    def render(self) -> RenderableType:
        result = Text()

        for name, agent in self._agents.items():
            indicators = {
                AgentState.IDLE: ("", "dim"),
                AgentState.ACTIVE: ("", "green"),
                AgentState.ERROR: ("", "red"),
            }
            icon, color = indicators.get(agent.state, ("", "dim"))
            result.append(f" {icon} {name} ", style=color)

            if agent.state == AgentState.ACTIVE and agent.progress > 0:
                result.append(f"{agent.progress}% ", style="cyan")

        return result
