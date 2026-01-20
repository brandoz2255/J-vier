"""
Unified AI Caller Module
Single interface for all AI providers: Ollama (local), OpenRouter (cloud), Gemini

Usage:
    caller = AICaller()

    # Local model via Ollama
    async for chunk in caller.stream("write a function", provider="ollama", model="qwen2.5-coder:7b"):
        print(chunk.content)

    # Cloud model via OpenRouter
    async for chunk in caller.stream("review this code", provider="openrouter", model="deepseek/deepseek-chat"):
        print(chunk.content)

    # Gemini direct
    async for chunk in caller.stream("research this topic", provider="gemini"):
        print(chunk.content)
"""

import os
import asyncio
from dataclasses import dataclass, field
from typing import Optional, AsyncGenerator, Dict, Any, List, Literal
from enum import Enum
import aiohttp
import json

from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class TokenUsage:
    """Token usage tracking"""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class StreamChunk:
    """A chunk from streaming response"""
    content: str
    is_final: bool = False
    usage: Optional[TokenUsage] = None
    model: str = ""


@dataclass
class AIResponse:
    """Complete response from AI"""
    content: str
    usage: TokenUsage
    model: str
    provider: str
    cost: float = 0.0
    finish_reason: str = "stop"
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Model Registry
# ============================================================================

class ModelRegistry:
    """
    Registry of available models with their costs and capabilities

    OpenRouter models: https://openrouter.ai/models
    Ollama models: Whatever you have pulled locally
    """

    # Cost per million tokens (input, output)
    OPENROUTER_COSTS = {
        # DeepSeek - great for code, super cheap
        "deepseek/deepseek-chat": (0.14, 0.28),
        "deepseek/deepseek-coder": (0.14, 0.28),

        # Claude - quality reasoning
        "anthropic/claude-sonnet-4": (3.0, 15.0),
        "anthropic/claude-haiku": (0.25, 1.25),

        # Llama - good balance
        "meta-llama/llama-3.1-70b-instruct": (0.35, 0.40),
        "meta-llama/llama-3.1-8b-instruct": (0.06, 0.06),

        # Qwen - code focused
        "qwen/qwen-2.5-coder-32b-instruct": (0.18, 0.18),

        # Mistral
        "mistralai/mistral-large": (2.0, 6.0),
        "mistralai/codestral-latest": (0.30, 0.90),
    }

    # Gemini is free tier
    GEMINI_COSTS = {
        "gemini-1.5-flash": (0.0, 0.0),
        "gemini-1.5-pro": (0.0, 0.0),
        "gemini-2.0-flash-exp": (0.0, 0.0),
    }

    # Local models - free
    OLLAMA_COSTS = {
        "qwen2.5-coder:7b": (0.0, 0.0),
        "qwen2.5-coder:1.5b": (0.0, 0.0),
        "qwen2.5:7b": (0.0, 0.0),
        "llama3.2:3b": (0.0, 0.0),
        "codellama:7b": (0.0, 0.0),
        "deepseek-coder-v2:16b": (0.0, 0.0),
    }

    # Task routing recommendations
    TASK_ROUTING = {
        "code_generation": ["deepseek/deepseek-chat", "qwen2.5-coder:7b"],
        "code_review": ["anthropic/claude-sonnet-4", "deepseek/deepseek-chat"],
        "research": ["gemini-1.5-flash", "qwen2.5:7b"],
        "chat": ["anthropic/claude-sonnet-4", "gemini-1.5-flash"],
        "simple": ["gemini-1.5-flash", "llama3.2:3b"],
    }

    @classmethod
    def get_cost(cls, model: str, provider: str) -> tuple[float, float]:
        """Get cost per million tokens (input, output)"""
        if provider == "openrouter":
            return cls.OPENROUTER_COSTS.get(model, (0.0, 0.0))
        elif provider == "gemini":
            return cls.GEMINI_COSTS.get(model, (0.0, 0.0))
        else:  # ollama
            return (0.0, 0.0)

    @classmethod
    def calculate_cost(cls, model: str, provider: str, usage: TokenUsage) -> float:
        """Calculate cost for usage"""
        input_cost, output_cost = cls.get_cost(model, provider)
        return (usage.input_tokens * input_cost + usage.output_tokens * output_cost) / 1_000_000


# ============================================================================
# Provider Implementations
# ============================================================================

class OllamaProvider:
    """
    Ollama local model provider

    Runs models locally via Ollama's OpenAI-compatible API
    Default: http://localhost:11434
    """

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def list_models(self) -> List[str]:
        """List available local models"""
        session = await self._get_session()
        try:
            async with session.get(f"{self.base_url}/api/tags") as resp:
                data = await resp.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    async def generate(
        self,
        prompt: str,
        model: str = "qwen2.5-coder:7b",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AIResponse:
        """Generate complete response"""
        session = await self._get_session()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            }
        }

        async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
            data = await resp.json()

            content = data.get("message", {}).get("content", "")

            # Ollama provides eval_count and prompt_eval_count
            usage = TokenUsage(
                input_tokens=data.get("prompt_eval_count", 0),
                output_tokens=data.get("eval_count", 0),
            )

            return AIResponse(
                content=content,
                usage=usage,
                model=model,
                provider="ollama",
                cost=0.0,
            )

    async def stream(
        self,
        prompt: str,
        model: str = "qwen2.5-coder:7b",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream response token by token"""
        session = await self._get_session()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            }
        }

        input_tokens = 0
        output_tokens = 0

        async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
            async for line in resp.content:
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Stream content
                if "message" in data and data["message"].get("content"):
                    yield StreamChunk(
                        content=data["message"]["content"],
                        model=model,
                    )

                # Final message with stats
                if data.get("done"):
                    input_tokens = data.get("prompt_eval_count", 0)
                    output_tokens = data.get("eval_count", 0)

                    yield StreamChunk(
                        content="",
                        is_final=True,
                        model=model,
                        usage=TokenUsage(
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                        )
                    )


class OpenRouterProvider:
    """
    OpenRouter cloud provider

    Access to DeepSeek, Claude, Llama, and more via single API
    https://openrouter.ai/
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/your-repo",  # Optional
            }
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def generate(
        self,
        prompt: str,
        model: str = "deepseek/deepseek-chat",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AIResponse:
        """Generate complete response"""
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not set")

        session = await self._get_session()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        async with session.post(f"{self.BASE_URL}/chat/completions", json=payload) as resp:
            data = await resp.json()

            if "error" in data:
                raise RuntimeError(f"OpenRouter error: {data['error']}")

            content = data["choices"][0]["message"]["content"]

            usage = TokenUsage(
                input_tokens=data.get("usage", {}).get("prompt_tokens", 0),
                output_tokens=data.get("usage", {}).get("completion_tokens", 0),
            )

            cost = ModelRegistry.calculate_cost(model, "openrouter", usage)

            return AIResponse(
                content=content,
                usage=usage,
                model=model,
                provider="openrouter",
                cost=cost,
            )

    async def stream(
        self,
        prompt: str,
        model: str = "deepseek/deepseek-chat",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream response"""
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not set")

        session = await self._get_session()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        total_content = ""

        async with session.post(f"{self.BASE_URL}/chat/completions", json=payload) as resp:
            async for line in resp.content:
                line = line.decode("utf-8").strip()

                if not line or not line.startswith("data: "):
                    continue

                data_str = line[6:]  # Remove "data: " prefix

                if data_str == "[DONE]":
                    # Estimate tokens from content
                    usage = TokenUsage(
                        input_tokens=len(prompt) // 4,
                        output_tokens=len(total_content) // 4,
                    )
                    yield StreamChunk(
                        content="",
                        is_final=True,
                        model=model,
                        usage=usage,
                    )
                    break

                try:
                    data = json.loads(data_str)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")

                    if content:
                        total_content += content
                        yield StreamChunk(content=content, model=model)

                except json.JSONDecodeError:
                    continue


class GeminiProvider:
    """
    Google Gemini direct provider

    Free tier access to Gemini Flash and Pro
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def generate(
        self,
        prompt: str,
        model: str = "gemini-1.5-flash",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AIResponse:
        """Generate complete response"""
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        session = await self._get_session()

        # Build content
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            }
        }

        url = f"{self.BASE_URL}/models/{model}:generateContent?key={self.api_key}"

        async with session.post(url, json=payload) as resp:
            data = await resp.json()

            if "error" in data:
                raise RuntimeError(f"Gemini error: {data['error']}")

            content = data["candidates"][0]["content"]["parts"][0]["text"]

            # Estimate tokens
            usage = TokenUsage(
                input_tokens=len(full_prompt) // 4,
                output_tokens=len(content) // 4,
            )

            return AIResponse(
                content=content,
                usage=usage,
                model=model,
                provider="gemini",
                cost=0.0,
            )

    async def stream(
        self,
        prompt: str,
        model: str = "gemini-1.5-flash",
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream response"""
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        session = await self._get_session()

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            }
        }

        url = f"{self.BASE_URL}/models/{model}:streamGenerateContent?key={self.api_key}&alt=sse"

        total_content = ""

        async with session.post(url, json=payload) as resp:
            async for line in resp.content:
                line = line.decode("utf-8").strip()

                if not line or not line.startswith("data: "):
                    continue

                try:
                    data = json.loads(line[6:])

                    if "candidates" in data:
                        parts = data["candidates"][0].get("content", {}).get("parts", [])
                        for part in parts:
                            if "text" in part:
                                content = part["text"]
                                total_content += content
                                yield StreamChunk(content=content, model=model)

                except json.JSONDecodeError:
                    continue

        # Final chunk
        usage = TokenUsage(
            input_tokens=len(full_prompt) // 4,
            output_tokens=len(total_content) // 4,
        )
        yield StreamChunk(
            content="",
            is_final=True,
            model=model,
            usage=usage,
        )


# ============================================================================
# Unified AI Caller
# ============================================================================

ProviderType = Literal["ollama", "openrouter", "gemini"]


class AICaller:
    """
    Unified AI Caller

    Single interface to call any AI model:
    - Ollama for local models
    - OpenRouter for cloud models (DeepSeek, Claude, Llama, etc.)
    - Gemini for free Google models

    Example:
        caller = AICaller()

        # Local
        response = await caller.generate("hello", provider="ollama", model="qwen2.5-coder:7b")

        # Cloud - DeepSeek (cheap code)
        response = await caller.generate("write code", provider="openrouter", model="deepseek/deepseek-chat")

        # Cloud - Claude (quality)
        response = await caller.generate("review", provider="openrouter", model="anthropic/claude-sonnet-4")

        # Free - Gemini
        response = await caller.generate("research", provider="gemini", model="gemini-1.5-flash")
    """

    # Default models per provider
    DEFAULT_MODELS = {
        "ollama": "qwen2.5-coder:7b",
        "openrouter": "deepseek/deepseek-chat",
        "gemini": "gemini-1.5-flash",
    }

    def __init__(
        self,
        ollama_url: Optional[str] = None,
        openrouter_key: Optional[str] = None,
        gemini_key: Optional[str] = None,
    ):
        self.ollama = OllamaProvider(ollama_url)
        self.openrouter = OpenRouterProvider(openrouter_key)
        self.gemini = GeminiProvider(gemini_key)

        self._providers = {
            "ollama": self.ollama,
            "openrouter": self.openrouter,
            "gemini": self.gemini,
        }

        # Usage tracking
        self.total_tokens = 0
        self.total_cost = 0.0
        self.call_count = 0

    async def close(self):
        """Close all provider sessions"""
        await self.ollama.close()
        await self.openrouter.close()
        await self.gemini.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    def _get_provider(self, provider: ProviderType):
        """Get provider instance"""
        return self._providers.get(provider)

    async def generate(
        self,
        prompt: str,
        provider: ProviderType = "ollama",
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AIResponse:
        """
        Generate a complete response

        Args:
            prompt: The user prompt
            provider: "ollama", "openrouter", or "gemini"
            model: Model name (uses default if not specified)
            system_prompt: Optional system prompt
            max_tokens: Max tokens to generate
            temperature: Sampling temperature

        Returns:
            AIResponse with content, usage, and cost
        """
        prov = self._get_provider(provider)
        if not prov:
            raise ValueError(f"Unknown provider: {provider}")

        model = model or self.DEFAULT_MODELS[provider]

        response = await prov.generate(
            prompt=prompt,
            model=model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # Track usage
        self.total_tokens += response.usage.total_tokens
        self.total_cost += response.cost
        self.call_count += 1

        return response

    async def stream(
        self,
        prompt: str,
        provider: ProviderType = "ollama",
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AsyncGenerator[StreamChunk, None]:
        """
        Stream a response token by token

        Args:
            prompt: The user prompt
            provider: "ollama", "openrouter", or "gemini"
            model: Model name
            system_prompt: Optional system prompt
            max_tokens: Max tokens
            temperature: Sampling temperature

        Yields:
            StreamChunk with content, and final chunk with usage
        """
        prov = self._get_provider(provider)
        if not prov:
            raise ValueError(f"Unknown provider: {provider}")

        model = model or self.DEFAULT_MODELS[provider]

        async for chunk in prov.stream(
            prompt=prompt,
            model=model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            if chunk.is_final and chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                cost = ModelRegistry.calculate_cost(model, provider, chunk.usage)
                self.total_cost += cost
                self.call_count += 1

            yield chunk

    async def smart_route(
        self,
        prompt: str,
        task_type: str = "code_generation",
        prefer_local: bool = False,
        system_prompt: Optional[str] = None,
        stream: bool = True,
    ) -> AsyncGenerator[StreamChunk, None]:
        """
        Smart routing based on task type

        Args:
            prompt: User prompt
            task_type: "code_generation", "code_review", "research", "chat", "simple"
            prefer_local: Prefer local Ollama models
            system_prompt: Optional system prompt
            stream: Whether to stream

        Yields:
            StreamChunk
        """
        # Get recommended models for task
        recommendations = ModelRegistry.TASK_ROUTING.get(task_type, ["gemini-1.5-flash"])

        # Select provider and model
        if prefer_local:
            # Try local first
            local_models = await self.ollama.list_models()
            for rec in recommendations:
                if rec in local_models or any(rec in m for m in local_models):
                    provider = "ollama"
                    model = rec
                    break
            else:
                # Fall back to first recommendation
                provider, model = self._parse_model(recommendations[0])
        else:
            provider, model = self._parse_model(recommendations[0])

        if stream:
            async for chunk in self.stream(prompt, provider, model, system_prompt):
                yield chunk
        else:
            response = await self.generate(prompt, provider, model, system_prompt)
            yield StreamChunk(content=response.content, is_final=True, usage=response.usage, model=model)

    def _parse_model(self, model: str) -> tuple[ProviderType, str]:
        """Parse model string to determine provider"""
        if "/" in model:
            # OpenRouter format: "deepseek/deepseek-chat"
            return "openrouter", model
        elif model.startswith("gemini"):
            return "gemini", model
        else:
            # Assume Ollama
            return "ollama", model

    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics"""
        return {
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "call_count": self.call_count,
        }


# ============================================================================
# CLI Testing
# ============================================================================

async def main():
    """Test the AI caller"""
    async with AICaller() as caller:
        print("Testing AI Caller...\n")

        # Test Ollama (if available)
        print("=== Ollama (Local) ===")
        models = await caller.ollama.list_models()
        print(f"Available models: {models}")

        if models:
            print("\nStreaming from local model...")
            async for chunk in caller.stream("Write a hello world in Python", provider="ollama"):
                print(chunk.content, end="", flush=True)
                if chunk.is_final:
                    print(f"\n\nTokens: {chunk.usage.total_tokens}")

        # Test Gemini (free)
        print("\n\n=== Gemini (Free) ===")
        try:
            async for chunk in caller.stream("What is Python?", provider="gemini"):
                print(chunk.content, end="", flush=True)
                if chunk.is_final:
                    print(f"\n\nTokens: {chunk.usage.total_tokens}")
        except Exception as e:
            print(f"Gemini error: {e}")

        print(f"\n\n=== Stats ===")
        print(caller.get_stats())


if __name__ == "__main__":
    asyncio.run(main())
