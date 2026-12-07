"""Async Multi-Provider LLM Adapters with unified function/tool calling.

Supports:
- Google Gemini (REST v1beta with native functionDeclarations)
- OpenAI / Groq / OpenRouter / any OpenAI-compatible API
- Local Ollama (http://localhost:11434/api/chat)
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.config import JarvisConfig

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    provider: str = "offline"
    model: str = "local-router"
    raw: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider:
    name: str = "base"
    model: str = ""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        openai_tools: list[dict[str, Any]],
        gemini_declarations: list[dict[str, Any]],
        temperature: float = 0.4,
    ) -> LLMResponse:
        raise NotImplementedError

    async def chat_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        system_prompt: str = "Analyze this image concisely for voice playback.",
    ) -> LLMResponse:
        raise NotImplementedError("This provider does not implement multimodal vision.")


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST provider with native tool calling."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.name = "gemini"
        self.api_key = api_key
        self.model = model

    def _candidate_models(self) -> list[str]:
        seen: list[str] = []
        for m in (self.model, "gemini-2.5-flash", "gemini-2.0-flash"):
            cm = (m or "").strip()
            if cm and cm not in seen:
                seen.append(cm)
        return seen

    @staticmethod
    def _build_gen_config(model: str, temperature: float, max_tokens: int, *, deep_reasoning: bool = False) -> dict[str, Any]:
        cfg: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
        # On Gemini 2.5 Flash/Pro, disable hidden chain-of-thought on fast voice turns (~4x lower latency)
        if "2.5" in (model or ""):
            cfg["thinkingConfig"] = {"thinkingBudget": 1024 if deep_reasoning else 0}
        return cfg

    @staticmethod
    def _extract_parts(data: dict[str, Any]) -> tuple[str, list[ToolCallRequest]]:
        candidates = data.get("candidates") or []
        if not candidates:
            return "", []
        parts = candidates[0].get("content", {}).get("parts", []) or []
        text_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for part in parts:
            # Never leak internal Gemini 2.5 thought traces into spoken TTS
            if part.get("thought") is True:
                continue
            if part.get("text"):
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCallRequest(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args") or {},
                    )
                )
        return " ".join(text_chunks).strip(), tool_calls

    async def _post_with_fallback(
        self,
        body_builder: Any,
        *,
        timeout: float = 35.0,
    ) -> tuple[dict[str, Any], str]:
        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=timeout) as client:
            for model in self._candidate_models():
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                body = body_builder(model)
                for attempt in range(2):
                    try:
                        resp = await client.post(url, params={"key": self.api_key}, json=body)
                        # If Google Search grounding tool is unsupported by a specific model, retry once without it
                        if resp.status_code == 400 and body.get("tools") == [{"google_search": {}}]:
                            body_no_search = dict(body)
                            body_no_search.pop("tools", None)
                            resp = await client.post(url, params={"key": self.api_key}, json=body_no_search)
                        if resp.status_code in (404, 429, 500, 503):
                            last_exc = httpx.HTTPStatusError(
                                f"Gemini HTTP {resp.status_code}", request=resp.request, response=resp
                            )
                            if resp.status_code == 404:
                                break  # try next fallback model immediately
                            continue
                        resp.raise_for_status()
                        return resp.json(), model
                    except Exception as exc:
                        last_exc = exc
        if last_exc is not None:
            raise last_exc
        return {}, self.model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        openai_tools: list[dict[str, Any]],
        gemini_declarations: list[dict[str, Any]],
        temperature: float = 0.4,
    ) -> LLMResponse:
        contents: list[dict[str, Any]] = []
        last_user_text = ""
        for msg in messages:
            role = msg["role"]
            if role == "user":
                last_user_text = str(msg.get("content", ""))
                contents.append({"role": "user", "parts": [{"text": last_user_text}]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments", {})}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.get("name", "tool"),
                                    "response": {"result": msg.get("content", "")},
                                }
                            }
                        ],
                    }
                )

        low_q = last_user_text.lower()
        wants_live_search = not gemini_declarations and any(
            k in low_q
            for k in (
                "latest", "today", "news", "current", "price", "score", "weather", "who won",
                "2025", "2026", "release", "update", "stock", "match", "president", "ceo",
            )
        )
        deep_q = any(k in low_q for k in ("debug", "architecture", "algorithm", "proof", "optimize", "compare", "step by step"))

        def _build(model: str) -> dict[str, Any]:
            body: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": self._build_gen_config(model, temperature, 750, deep_reasoning=deep_q),
            }
            if gemini_declarations:
                body["tools"] = [{"functionDeclarations": gemini_declarations}]
            elif wants_live_search:
                body["tools"] = [{"google_search": {}}]
            return body

        data, used_model = await self._post_with_fallback(_build, timeout=35.0)
        text, tool_calls = self._extract_parts(data)
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            provider=self.name,
            model=used_model,
            raw=data,
        )

    async def chat_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        system_prompt: str = (
            "You are J.A.R.V.I.S., a sharp, warm AI assistant seeing live through the user's camera or screen. "
            "Be concise, natural, and direct for spoken voice playback (1-2 crisp sentences)."
        ),
        history: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        contents: list[dict[str, Any]] = []
        for h in (history or [])[-4:]:
            role = "model" if h.get("role") == "assistant" else "user"
            txt = str(h.get("content") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})
        contents.append(
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime_type, "data": image_b64}},
                ],
            }
        )

        def _build(model: str) -> dict[str, Any]:
            return {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": self._build_gen_config(model, 0.35, 420, deep_reasoning=False),
            }

        data, used_model = await self._post_with_fallback(_build, timeout=35.0)
        text, _ = self._extract_parts(data)
        return LLMResponse(text=text, provider=self.name, model=used_model, raw=data)


class OpenAICompatibleProvider(BaseLLMProvider):
    """Works with OpenAI, Groq, OpenRouter, Together, vLLM, and LM Studio."""

    def __init__(
        self,
        name: str,
        api_key: str,
        model: str,
        base_url: str,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        openai_tools: list[dict[str, Any]],
        gemini_declarations: list[dict[str, Any]],
        temperature: float = 0.4,
    ) -> LLMResponse:
        formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("tool_calls"):
                formatted.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments", {})),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", "call_0"),
                        "name": msg.get("name", "tool"),
                        "content": msg.get("content", ""),
                    }
                )
            else:
                formatted.append({"role": role, "content": msg.get("content", "")})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "temperature": temperature,
            "max_tokens": 700,
        }
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0].get("message", {})
        tool_calls: list[ToolCallRequest] = []
        for raw_tc in choice.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}
            tool_calls.append(
                ToolCallRequest(
                    id=raw_tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    name=fn.get("name", ""),
                    arguments=parsed_args,
                )
            )

        return LLMResponse(
            text=(choice.get("content") or "").strip(),
            tool_calls=tool_calls,
            provider=self.name,
            model=self.model,
            raw=data,
        )

    async def chat_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        system_prompt: str = "Analyze this screen or camera frame concisely for voice playback.",
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                    ],
                },
            ],
            "temperature": 0.3,
            "max_tokens": 500,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = ((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        return LLMResponse(text=text, provider=self.name, model=self.model, raw=data)


class OllamaProvider(BaseLLMProvider):
    """100% local private LLM provider via Ollama `/api/chat`."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> None:
        self.name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        openai_tools: list[dict[str, Any]],
        gemini_declarations: list[dict[str, Any]],
        temperature: float = 0.4,
    ) -> LLMResponse:
        formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg["role"] == "tool":
                formatted.append({"role": "tool", "content": msg.get("content", "")})
            else:
                formatted.append({"role": msg["role"], "content": msg.get("content", "")})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if openai_tools:
            payload["tools"] = openai_tools

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            if resp.status_code == 400 and "tools" in payload:
                # Some local Ollama models do not support native tool calling; retry plain chat
                payload.pop("tools", None)
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        msg_obj = data.get("message") or {}
        tool_calls: list[ToolCallRequest] = []
        for raw_tc in msg_obj.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append(
                ToolCallRequest(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )
        return LLMResponse(
            text=(msg_obj.get("content") or "").strip(),
            tool_calls=tool_calls,
            provider=self.name,
            model=self.model,
            raw=data,
        )

    async def chat_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        system_prompt: str = "Analyze this screen or camera frame concisely for voice playback.",
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt, "images": [image_b64]},
            ],
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = ((data.get("message") or {}).get("content") or "").strip()
        return LLMResponse(text=text, provider=self.name, model=self.model, raw=data)


class FreeOpenAIProvider(BaseLLMProvider):
    """Zero-API-key, zero-local-RAM public OpenAI-compatible chat provider (Pollinations anonymous tier).

    Used automatically when no paid cloud API key or local Ollama server is active so
    J.A.R.V.I.S. can hold genuine, context-aware multi-turn conversations out of the box.
    """

    def __init__(
        self,
        model: str = "openai-fast",
        endpoint: str = "https://text.pollinations.ai/openai",
    ) -> None:
        self.name = "free-ai"
        self.model = model
        self.endpoint = endpoint

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        openai_tools: list[dict[str, Any]],
        gemini_declarations: list[dict[str, Any]],
        temperature: float = 0.65,
    ) -> LLMResponse:
        formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                formatted.append({"role": role, "content": content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "temperature": max(0.3, min(1.0, float(temperature))),
            "max_tokens": 500,
        }

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=True) as client:
            for _attempt in range(2):
                try:
                    resp = await client.post(
                        self.endpoint,
                        headers={"Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    msg_obj = (data.get("choices") or [{}])[0].get("message") or {}
                    text = str(msg_obj.get("content") or "").strip()
                    # Strip any leaked <think>...</think> blocks if a reasoning model emits them
                    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
                    if text:
                        return LLMResponse(
                            text=text,
                            tool_calls=[],
                            provider=self.name,
                            model=self.model,
                            raw=data,
                        )
                except Exception as exc:
                    last_err = exc
        if last_err is not None:
            raise last_err
        return LLMResponse(text="", tool_calls=[], provider=self.name, model=self.model)


def resolve_llm_provider(config: JarvisConfig) -> BaseLLMProvider | None:
    """Resolve the active LLM provider based on config and available API keys."""
    choice = config.llm_provider.lower().strip()

    if choice == "offline":
        return None
    if choice == "gemini" and config.gemini_api_key:
        return GeminiProvider(config.gemini_api_key, config.gemini_model)
    if choice == "openai" and config.openai_api_key:
        return OpenAICompatibleProvider("openai", config.openai_api_key, config.openai_model, config.openai_base_url)
    if choice == "groq" and config.groq_api_key:
        return OpenAICompatibleProvider("groq", config.groq_api_key, config.groq_model, "https://api.groq.com/openai/v1")
    if choice == "ollama":
        return OllamaProvider(config.ollama_url, config.ollama_model)

    # Auto-resolution priority: Gemini -> OpenAI -> Groq -> Ollama (probed lazily) -> Offline
    if choice == "auto":
        if config.gemini_api_key:
            return GeminiProvider(config.gemini_api_key, config.gemini_model)
        if config.openai_api_key:
            return OpenAICompatibleProvider("openai", config.openai_api_key, config.openai_model, config.openai_base_url)
        if config.groq_api_key:
            return OpenAICompatibleProvider("groq", config.groq_api_key, config.groq_model, "https://api.groq.com/openai/v1")
        return OllamaProvider(config.ollama_url, config.ollama_model)

    return None
