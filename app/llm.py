"""Multi-provider language model client supporting cloud APIs and local inference."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
OLLAMA_PROBE_TIMEOUT_SECONDS = 1.5
VALID_PROVIDERS = frozenset({"auto", "gemini", "groq", "ollama", "local_hf"})

# Per-million token USD pricing rates: (input_rate, output_rate).
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.1-70b-versatile": (0.59, 0.79),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "qwen-qwq-32b": (0.29, 0.39),
}

_PROVIDER_DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini": (0.15, 0.60),
    "groq": (0.59, 0.79),
    "ollama": (0.0, 0.0),
    "local_hf": (0.0, 0.0),
}


class LLMError(Exception):
    """Base exception for language model client failures."""


class LLMTimeoutError(LLMError):
    """Exception raised when a language model request exceeds its timeout."""


class LLMProviderError(LLMError):
    """Exception raised when a language model backend returns an error."""


class LLMConfigurationError(LLMError):
    """Exception raised when provider settings or credentials are invalid."""


class LLMGeneration(BaseModel):
    """Structured generation payload returned by LLMClient."""

    model_config = ConfigDict(extra="forbid")

    text: str
    provider: str
    model: str
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    estimated_cost_usd: float = Field(..., ge=0.0)
    latency_ms: float = Field(..., ge=0.0)


def _approx_token_count(text: str) -> int:
    """Estimate token count when a backend omits token usage metadata."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute estimated USD token cost for a completed generation call."""
    if provider in {"ollama", "local_hf"}:
        return 0.0
    model_key = model.strip().lower()
    in_rate, out_rate = _PROVIDER_DEFAULT_PRICING_PER_1M.get(provider, (0.0, 0.0))
    for known_prefix, rates in _MODEL_PRICING_PER_1M.items():
        if model_key == known_prefix or model_key.startswith(f"{known_prefix}-"):
            in_rate, out_rate = rates
            break
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (
        completion_tokens / 1_000_000.0
    ) * out_rate
    return round(max(0.0, cost), 8)


def _probe_ollama(base_url: str, timeout: float = OLLAMA_PROBE_TIMEOUT_SECONDS) -> bool:
    """Return True when the local Ollama server replies with HTTP 200."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = httpx.get(url, timeout=timeout)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def _supports_cpu_bfloat16(torch_module: Any) -> bool:
    """Return True only when hardware CPU BF16 acceleration is available."""
    try:
        config_info = str(torch_module.__config__.show()).lower()
        return "avx512_bf16" in config_info or "amx_bf16" in config_info
    except Exception:
        return False


class LLMClient:
    """Unified generation client across Gemini, Groq, Ollama, and local Transformers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._provider = self._resolve_provider(settings)
        self._model = self._resolve_model(settings, self._provider)
        self._gemini_client: Any = None
        self._hf_tokenizer: Any = None
        self._hf_model: Any = None
        self._hf_lock = threading.Lock()

    @staticmethod
    def _resolve_provider(settings: Settings) -> str:
        """Select and validate the active provider from runtime settings."""
        requested = settings.llm_provider.strip().lower()
        if requested not in VALID_PROVIDERS:
            raise LLMConfigurationError(
                f"Unsupported LLM_PROVIDER value: {settings.llm_provider!r}."
            )

        if requested == "auto":
            if settings.gemini_api_key:
                return "gemini"
            if settings.groq_api_key:
                return "groq"
            if settings.ollama_base_url and _probe_ollama(settings.ollama_base_url):
                return "ollama"
            return "local_hf"

        if requested == "gemini" and not settings.gemini_api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY must be set when LLM_PROVIDER is gemini."
            )
        if requested == "groq" and not settings.groq_api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY must be set when LLM_PROVIDER is groq."
            )
        if requested == "ollama" and not settings.ollama_base_url:
            raise LLMConfigurationError(
                "OLLAMA_BASE_URL must be set when LLM_PROVIDER is ollama."
            )
        if requested == "local_hf" and not settings.local_hf_model:
            raise LLMConfigurationError(
                "LOCAL_HF_MODEL must be set when LLM_PROVIDER is local_hf."
            )
        return requested

    @staticmethod
    def _resolve_model(settings: Settings, provider: str) -> str:
        """Map the resolved provider identifier to its configured model name."""
        if provider == "gemini":
            return settings.gemini_model
        if provider == "groq":
            return settings.groq_model
        if provider == "ollama":
            return settings.ollama_model
        if provider == "local_hf":
            return settings.local_hf_model
        raise LLMConfigurationError(f"No model configured for provider: {provider!r}.")

    @property
    def provider_name(self) -> str:
        """Return the active resolved provider name."""
        return self._provider

    @property
    def model_name(self) -> str:
        """Return the active resolved model identifier."""
        return self._model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 420,
        temperature: float = 0.0,
    ) -> LLMGeneration:
        """Execute a single prompt completion against the active backend."""
        start = time.perf_counter()
        if self._provider == "gemini":
            text, prompt_tokens, completion_tokens = self._generate_gemini(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self._provider == "groq":
            text, prompt_tokens, completion_tokens = self._generate_groq(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self._provider == "ollama":
            text, prompt_tokens, completion_tokens = self._generate_ollama(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self._provider == "local_hf":
            text, prompt_tokens, completion_tokens = self._generate_local_hf(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )
        else:
            raise LLMConfigurationError(f"Unsupported provider: {self._provider!r}.")

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        cost_usd = _estimate_cost_usd(
            provider=self._provider,
            model=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return LLMGeneration(
            text=text,
            provider=self._provider,
            model=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
        )

    def _get_gemini_client(self) -> Any:
        """Initialize and cache the Google GenAI client lazily."""
        if self._gemini_client is None:
            try:
                from google import genai
                from google.genai import types as genai_types
            except ImportError as exc:
                raise LLMConfigurationError(
                    "The google-genai package is required for the gemini provider."
                ) from exc

            timeout_ms = max(1000, int(self._settings.llm_timeout_seconds * 1000))
            self._gemini_client = genai.Client(
                api_key=self._settings.gemini_api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )
        return self._gemini_client

    def _generate_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        """Call the Gemini API via google-genai."""
        from google.genai import errors as genai_errors
        from google.genai import types as genai_types

        client = self._get_gemini_client()
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        try:
            response = client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=config,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise LLMTimeoutError("Gemini request timed out.") from exc
        except genai_errors.APIError as exc:
            message = str(exc)
            status_code = getattr(exc, "code", None)
            if status_code in {408, 504} or "timeout" in message.lower() or "deadline" in message.lower():
                raise LLMTimeoutError(f"Gemini request timed out: {message}") from exc
            raise LLMProviderError(f"Gemini API error: {message}") from exc
        except Exception as exc:
            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                raise LLMTimeoutError(f"Gemini request timed out: {exc}") from exc
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        text = self._extract_gemini_text(response)
        if not text:
            raise LLMProviderError("Gemini returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        if prompt_tokens <= 0:
            prompt_tokens = _approx_token_count(f"{system_prompt}\n{user_prompt}")
        if completion_tokens <= 0:
            completion_tokens = _approx_token_count(text)
        return text, prompt_tokens, completion_tokens

    @staticmethod
    def _extract_gemini_text(response: Any) -> str:
        """Extract plain text from a Gemini generate_content response object."""
        direct = getattr(response, "text", None)
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        candidates = getattr(response, "candidates", None) or []
        parts_text: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    parts_text.append(part_text.strip())
        return "\n".join(parts_text).strip()

    def _generate_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        """Call the Groq OpenAI-compatible chat completions endpoint."""
        headers = {
            "Authorization": f"Bearer {self._settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        try:
            with httpx.Client(timeout=self._settings.llm_timeout_seconds) as client:
                response = client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Groq request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise LLMProviderError(
                f"Groq HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMProviderError(f"Groq request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices, list):
            raise LLMProviderError("Groq response contained no choices.")
        message = choices[0].get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise LLMProviderError("Groq returned empty message content.")

        usage = data.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            or _approx_token_count(f"{system_prompt}\n{user_prompt}")
        )
        completion_tokens = int(
            usage.get("completion_tokens") or _approx_token_count(text)
        )
        return text, prompt_tokens, completion_tokens

    def _generate_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        """Call the local Ollama chat endpoint."""
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            with httpx.Client(timeout=self._settings.llm_timeout_seconds) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Ollama request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise LLMProviderError(
                f"Ollama HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc

        message = data.get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise LLMProviderError("Ollama returned empty message content.")

        prompt_tokens = int(
            data.get("prompt_eval_count")
            or _approx_token_count(f"{system_prompt}\n{user_prompt}")
        )
        completion_tokens = int(
            data.get("eval_count") or _approx_token_count(text)
        )
        return text, prompt_tokens, completion_tokens

    def _load_local_hf(self) -> tuple[Any, Any, Any]:
        """Lazy-load the local HuggingFace tokenizer and causal language model."""
        with self._hf_lock:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise LLMConfigurationError(
                    "The torch and transformers packages are required for local_hf."
                ) from exc

            if self._hf_tokenizer is None or self._hf_model is None:
                thread_count = min(6, os.cpu_count() or 4)
                torch.set_num_threads(thread_count)
                dtype = (
                    torch.bfloat16
                    if _supports_cpu_bfloat16(torch)
                    else torch.float32
                )
                try:
                    tokenizer = AutoTokenizer.from_pretrained(self._model)
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            self._model,
                            dtype=dtype,
                        )
                    except TypeError:
                        model = AutoModelForCausalLM.from_pretrained(
                            self._model,
                            torch_dtype=dtype,
                        )
                    model.eval()
                except Exception as exc:
                    raise LLMProviderError(
                        f"Failed to load local model {self._model!r}: {exc}"
                    ) from exc
                self._hf_tokenizer = tokenizer
                self._hf_model = model

            return torch, self._hf_tokenizer, self._hf_model

    def _generate_local_hf(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        """Run deterministic CPU inference with a lazy-loaded Transformers model."""
        torch, tokenizer, model = self._load_local_hf()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if getattr(tokenizer, "chat_template", None):
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_prompt = f"{system_prompt}\n\n{user_prompt}\n"

        try:
            inputs = tokenizer(formatted_prompt, return_tensors="pt")
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            pad_token_id = (
                tokenizer.eos_token_id
                if tokenizer.eos_token_id is not None
                else tokenizer.pad_token_id
            )
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                )
            generated_ids = output_ids[0][prompt_tokens:]
            completion_tokens = int(generated_ids.shape[-1])
            text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        except Exception as exc:
            raise LLMProviderError(f"Local model inference failed: {exc}") from exc

        if not text:
            raise LLMProviderError("Local model returned empty text.")
        return text, prompt_tokens, completion_tokens
