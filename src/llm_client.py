import json
import re
import time
from typing import Type, TypeVar

import requests
from groq import APIError, BadRequestError, Groq, RateLimitError
from pydantic import BaseModel, ValidationError

from config import GROQ_API_KEY, LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_NUM_CTX

T = TypeVar("T", bound=BaseModel)

_groq_client: Groq | None = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def _extract_json_block(text: str) -> str:
    """Strips <think> tags, markdown fences, or surrounding prose around a JSON object."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _call_ollama_structured(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float,
    max_retries: int,
    enable_thinking: bool = False,
) -> T:
    """
    Calls local Ollama /api/chat with structured JSON outputs.
    Mode 0: exact Pydantic JSON schema in `format` (used when thinking is off)
    Mode 1: `"format": "json"` with schema in prompt (used when thinking is on to avoid grammar stalls)
    """
    url = f"{OLLAMA_BASE_URL}/api/chat"
    schema = response_model.model_json_schema()
    schema_hint = (
        "\n\nReturn ONLY a valid JSON object matching this exact JSON Schema:\n"
        f"{json.dumps(schema)}"
    )

    model_lower = model.lower()
    is_qwen3 = model_lower.startswith("qwen3:")

    # qwen3 with think=True stalls under strict JSON Schema grammar; use format="json" directly
    mode = 1 if (enable_thinking and is_qwen3) else 0
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            payload: dict = {
                "model": model,
                "stream": False,
                "keep_alive": "15m",
                "format": schema if mode == 0 else "json",
                "messages": [
                    {"role": "system", "content": system_prompt + schema_hint},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {
                    "temperature": temperature,
                    "num_ctx": OLLAMA_NUM_CTX,
                    "num_predict": 4096 if enable_thinking else 2048,
                },
            }
            if is_qwen3:
                payload["think"] = enable_thinking

            resp = requests.post(url, json=payload, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            content = (data.get("message", {}).get("content") or "").strip()
            if not content:
                raise ValueError("Ollama returned empty content.")

            cleaned = _extract_json_block(content)
            return response_model.model_validate_json(cleaned)

        except requests.ConnectionError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {OLLAMA_BASE_URL}. "
                "Make sure Ollama is running (`ollama serve` or open the Ollama app)."
            ) from exc

        except (
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            requests.RequestException,
        ) as exc:
            last_error = exc
            if mode == 0 and attempt >= 2:
                mode = 1
                print("  [Ollama] Switching to generic json format fallback...")
            else:
                print(
                    f"  [Ollama retry {attempt}/{max_retries}] {type(exc).__name__}: {str(exc)[:140]}"
                )
            time.sleep(1)

    raise RuntimeError(f"Ollama call failed after {max_retries} attempts: {last_error}")


def _call_groq_structured(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float,
    max_retries: int,
) -> T:
    client = get_groq_client()
    schema = response_model.model_json_schema()
    is_gpt_oss = "gpt-oss" in model.lower()
    effective_temp = max(temperature, 0.1) if is_gpt_oss else temperature
    mode = 0

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict = {
                "model": model,
                "temperature": effective_temp,
                "max_completion_tokens": 4096,
            }
            if is_gpt_oss:
                kwargs["extra_body"] = {"reasoning_effort": "low"}

            if mode == 0:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": False,
                        "schema": schema,
                    },
                }
                kwargs["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            elif mode == 1:
                kwargs["response_format"] = {"type": "json_object"}
                schema_hint = (
                    "\n\nReturn ONLY a raw valid JSON object (no markdown, no explanation) "
                    f"matching this JSON Schema:\n{json.dumps(schema)}"
                )
                kwargs["messages"] = [
                    {"role": "system", "content": system_prompt + schema_hint},
                    {"role": "user", "content": user_prompt},
                ]
            else:
                schema_hint = (
                    "\n\nCRITICAL: Output ONLY a raw JSON object starting with '{' and ending with '}' "
                    f"matching this JSON Schema:\n{json.dumps(schema)}"
                )
                kwargs["messages"] = [
                    {"role": "system", "content": system_prompt + schema_hint},
                    {"role": "user", "content": user_prompt},
                ]

            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("Model returned empty content.")

            cleaned = _extract_json_block(content)
            return response_model.model_validate_json(cleaned)

        except BadRequestError as exc:
            last_error = exc
            if mode < 2:
                mode += 1
                print(
                    f"  [Groq] Switching to {'json_object' if mode == 1 else 'plain-text JSON'} fallback..."
                )
            else:
                time.sleep(2 * attempt)

        except RateLimitError as exc:
            last_error = exc
            msg = str(exc)
            if "tokens per day" in msg.lower() or "requests per day" in msg.lower():
                raise RuntimeError(
                    f"Groq DAILY quota exhausted for {model}: {msg}"
                ) from exc
            wait_sec = min(45, 8 * attempt)
            print(
                f"  [Groq minute limit] Waiting {wait_sec}s before retry {attempt}/{max_retries}..."
            )
            time.sleep(wait_sec)

        except (ValidationError, json.JSONDecodeError, ValueError, APIError) as exc:
            last_error = exc
            print(
                f"  [Groq retry {attempt}/{max_retries}] {type(exc).__name__}: {str(exc)[:140]}"
            )
            time.sleep(2 * attempt)

    raise RuntimeError(f"Groq call failed after {max_retries} attempts: {last_error}")


def call_structured_llm(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float = 0.4,
    max_retries: int = 4,
    enable_thinking: bool = False,
) -> T:
    """Unified entry point that routes to local Ollama or Groq based on LLM_PROVIDER."""
    if LLM_PROVIDER == "ollama":
        return _call_ollama_structured(
            model,
            system_prompt,
            user_prompt,
            response_model,
            temperature,
            max_retries,
            enable_thinking=enable_thinking,
        )
    return _call_groq_structured(
        model, system_prompt, user_prompt, response_model, temperature, max_retries
    )
