import json
import logging
import os
import re

import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("meetingmind.llm")

JSON_SYSTEM = "Return only valid JSON. No markdown fences, no commentary."


def call_llm(prompt: str, system: str = JSON_SYSTEM, json_mode: bool = True) -> str:
    """One place that talks to whichever LLM_PROVIDER is set in .env.
    Every new agent calls this instead of repeating provider code."""
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "groq":
        key = os.getenv("GROQ_API_KEY", "")
        if not key:
            raise RuntimeError("GROQ_API_KEY missing in .env. Get a free key at https://console.groq.com/keys")
        url = "https://api.groq.com/openai/v1/chat/completions"
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = httpx.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    if provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY missing in .env")
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 2000,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=180,
        )
        r.raise_for_status()
        return "".join(b["text"] for b in r.json()["content"] if b.get("type") == "text")

    if provider in ("openai", "deepseek"):
        if provider == "openai":
            url, key, model = "https://api.openai.com/v1/chat/completions", os.getenv("OPENAI_API_KEY", ""), "gpt-4o-mini"
        else:
            url = os.getenv("DEEPSEEK_URL", "https://api.deepseek.com/chat/completions")
            key, model = os.getenv("DEEPSEEK_API_KEY", ""), "deepseek-chat"
        if not key:
            raise RuntimeError(f"{provider.upper()}_API_KEY missing in .env")
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = httpx.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    # default: ollama
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    body = {
        "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False,
        # Ollama's default context window is small and silently cuts long
        # transcripts. 8192 keeps more of the meeting in view.
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    if json_mode:
        body["format"] = "json"
    r = httpx.post(f"{url}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


def call_llm_json(prompt: str, system: str = JSON_SYSTEM):
    """Same as call_llm but parses the reply as JSON (strips ``` fences if present)."""
    raw = call_llm(prompt, system=system, json_mode=True)
    cleaned = re.sub(r"^```json\s*|^```\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def chunk_text(text: str, max_chars: int = 9000) -> list[str]:
    """Split a long transcript on line breaks so each LLM call stays small."""
    chunks, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) + 1 > max_chars:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks
