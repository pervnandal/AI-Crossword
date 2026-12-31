import json
import re
import time
from typing import Type, TypeVar

from groq import APIError, BadRequestError, Groq, RateLimitError
from pydantic import BaseModel, ValidationError

from config import GROQ_API_KEY

T = TypeVar("T", bound=BaseModel)

_client: Groq | None = None


def get_groq_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def _extract_json_block(text: str) -> str:
    """Strips markdown fences or leading/trailing prose around a JSON object."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def call_structured_llm(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float = 0.4,
    max_retries: int = 5,
) -> T:
    """
    Calls Groq and validates the JSON response locally with Pydantic.
    Progressively falls back across 3 modes if Groq's server-side JSON validator fails:
      mode 0: json_schema
      mode 1: json_object
      mode 2: plain text + local JSON extraction (immune to Groq 400 json_validate_failed)
    """
    client = get_groq_client()
    schema = response_model.model_json_schema()
    is_gpt_oss = "gpt-oss" in model.lower()

    # gpt-oss reasoning models occasionally stall into empty output at exact 0.0
    effective_temp = max(temperature, 0.1) if is_gpt_oss else temperature
    mode = 0  # 0 = json_schema, 1 = json_object, 2 = plain text

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict = {
                "model": model,
                "temperature": effective_temp,
                "max_completion_tokens": 4096,
            }
            if is_gpt_oss:
                # Keep reasoning concise so tokens are left for the JSON output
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
                # Mode 2: no server-side response_format constraint
                schema_hint = (
                    "\n\nCRITICAL: Output ONLY a raw JSON object starting with '{' and ending with '}' "
                    "(no markdown fences, no commentary) matching this JSON Schema:\n"
                    f"{json.dumps(schema)}"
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
                mode_name = "json_object" if mode == 1 else "plain-text JSON"
                print(f"  [Groq] Switching to {mode_name} fallback mode...")
            else:
                wait_sec = 2 * attempt
                print(
                    f"  [Groq retry {attempt}/{max_retries}] BadRequestError: {str(exc)[:140]}"
                )
                time.sleep(wait_sec)

        except RateLimitError as exc:
            last_error = exc
            wait_sec = min(35, 5 * attempt)
            print(
                f"  [Groq rate limit] Waiting {wait_sec}s before retry {attempt}/{max_retries}..."
            )
            time.sleep(wait_sec)

        except (ValidationError, json.JSONDecodeError, ValueError, APIError) as exc:
            last_error = exc
            wait_sec = 2 * attempt
            print(
                f"  [Groq retry {attempt}/{max_retries}] {type(exc).__name__}: {str(exc)[:140]}"
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"Groq call failed after {max_retries} attempts: {last_error}")
