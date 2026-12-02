import os
import re
import json
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("meetingmind.summary")

PROMPT_TEMPLATE = """You are an executive assistant and discussion analyst tailored for agile sprints, team standups, and group discussions (GDs).

Read the transcript below (which includes speaker labels and timestamps) and return ONLY valid JSON (no markdown fences, no commentary) with EXACTLY these keys:

- "summary": a tight 2-3 sentence executive summary of the meeting/discussion.
- "detailed_summary": chronological meeting minutes covering the key discussions, context, debates, and decisions made in clear prose paragraphs.
- "key_points": an array of 5-8 short, self-contained bullet points, each capturing one distinct fact, consensus, or decision. No duplicates, no filler.
- "speaker_contributions": an array of objects analyzing EACH participant's specific contributions, arguments, proposals, or status updates. For each speaker present in the transcript, include:
    - "speaker": the speaker label or their detected name (e.g. "Speaker 1", "Speaker 2", or actual names if addressed in conversation like "Alice", "Bob").
    - "role_or_perspective": a concise summary of their stance, role, or focus in the session (e.g. "Sprint lead - proposed Q4 roadmap", "Frontend engineer - raised checkout migration risks", "Discussion driver - advocated for staged rollout").
    - "key_points": an array of 2-5 clear bullet points stating the specific arguments, ideas, or updates contributed by this speaker.
    - "commitments": an array of tasks, deliverables, or promises this speaker agreed to own (or [] if none).
- "action_items": an array of objects representing concrete tasks agreed upon or assigned. Each object must have:
    - "task": a concise imperative task description (e.g. "Prepare deployment checklist").
    - "owner": the person's name or speaker label assigned to the task, or "Not specified".
    - "deadline": the agreed due date or timeframe (e.g. "Friday", "next week"), or "Not specified".
    - "priority": one of "high", "medium", "low" (high if urgent/blocking, low if optional/nice-to-have, otherwise medium).
    - "evidence": brief exact quote from the transcript showing where this was agreed (max 15 words).

Rules:
- Do not invent facts, tasks, or deadlines not present in the transcript.
- If no action items were mentioned, return an empty array [].
- If only one speaker is present or no speaker labels are in the transcript, provide one entry under "speaker_contributions" representing that speaker.

Transcript:
{transcript}
"""

REQUIRED_KEYS = ("summary", "detailed_summary", "key_points", "speaker_contributions", "action_items")


class SummaryAgent:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")
        self.groq_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.groq_url = "https://api.groq.com/openai/v1/chat/completions"
        self.deepseek_url = os.getenv("DEEPSEEK_URL", "https://api.deepseek.com/chat/completions")
        self.deepseek_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.openai_key = os.getenv("OPENAI_API_KEY", "")

    def run(self, transcript: str) -> dict:
        if not transcript.strip():
            return self._empty("No speech was detected in the uploaded file.")

        load_dotenv(override=True)
        provider = os.getenv("LLM_PROVIDER", self.provider).lower()
        prompt = PROMPT_TEMPLATE.format(transcript=transcript)

        try:
            if provider == "groq":
                return self._groq(prompt)
            if provider == "deepseek":
                return self._deepseek(prompt)
            if provider == "anthropic":
                return self._anthropic(prompt)
            if provider == "openai":
                return self._openai(prompt)
            return self._ollama(prompt)
        except OllamaUnavailable as exc:
            logger.warning("Ollama unavailable, using basic fallback: %s", exc)
            return self._fallback(transcript, reason=str(exc))
        except Exception as exc:
            logger.exception("Summary generation failed")
            return self._fallback(transcript, reason=f"AI summary failed ({exc}).")

    # ---- providers -----------------------------------------------------

    def _groq(self, prompt: str) -> dict:
        load_dotenv(override=True)
        key = os.getenv("GROQ_API_KEY", "").strip() or self.groq_key
        if not key:
            raise RuntimeError("GROQ_API_KEY is missing in .env. Get a free API key at https://console.groq.com/keys")
        model = os.getenv("GROQ_MODEL", self.groq_model)
        r = httpx.post(
            self.groq_url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON. No markdown fences, no commentary."},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
            },
            timeout=120,
        )
        r.raise_for_status()
        return self._parse(r.json()["choices"][0]["message"]["content"])

    def _ollama(self, prompt: str) -> dict:
        try:
            tags = httpx.get(f"{self.ollama_url}/api/tags", timeout=5)
            tags.raise_for_status()
            available = {m.get("name", "").split(":")[0] for m in tags.json().get("models", [])}
            wanted = self.ollama_model.split(":")[0]
            if wanted not in available:
                raise OllamaUnavailable(
                    f'Model "{self.ollama_model}" is not pulled. Run: ollama pull {self.ollama_model}'
                )
        except httpx.RequestError as exc:
            raise OllamaUnavailable(
                f"Can't reach Ollama at {self.ollama_url}. Make sure it's running (ollama serve)."
            ) from exc

        r = httpx.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": "Return only JSON. No markdown, no extra text."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
            },
            timeout=600,
        )
        r.raise_for_status()
        return self._parse(r.json()["message"]["content"])

    def _deepseek(self, prompt: str) -> dict:
        if not self.deepseek_key:
            raise RuntimeError("DEEPSEEK_API_KEY missing in .env")
        r = httpx.post(
            self.deepseek_url,
            headers={"Authorization": f"Bearer {self.deepseek_key}"},
            json={
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
            },
            timeout=600,
        )
        r.raise_for_status()
        return self._parse(r.json()["choices"][0]["message"]["content"])

    def _anthropic(self, prompt: str) -> dict:
        if not self.anthropic_key:
            raise RuntimeError("ANTHROPIC_API_KEY missing in .env")
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.anthropic_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 1500,
                "system": "Return only valid JSON. No markdown fences, no commentary.",
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=600,
        )
        r.raise_for_status()
        content = "".join(b["text"] for b in r.json()["content"] if b.get("type") == "text")
        return self._parse(content)

    def _openai(self, prompt: str) -> dict:
        if not self.openai_key:
            raise RuntimeError("OPENAI_API_KEY missing in .env")
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.openai_key}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
            timeout=600,
        )
        r.raise_for_status()
        return self._parse(r.json()["choices"][0]["message"]["content"])

    # ---- helpers ---------------------------------------------------------

    def _parse(self, raw: str) -> dict:
        cleaned = re.sub(r"^```json\s*|^```\s*", "", raw.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
        data = json.loads(cleaned)
        raw_items = data.get("action_items", [])
        normalized_items = []
        for it in raw_items if isinstance(raw_items, list) else []:
            if isinstance(it, dict) and str(it.get("task", "")).strip():
                p = str(it.get("priority", "medium")).lower()
                normalized_items.append({
                    "task": str(it.get("task", "")).strip(),
                    "owner": str(it.get("owner") or "Not specified").strip(),
                    "deadline": str(it.get("deadline") or "Not specified").strip(),
                    "priority": p if p in ("high", "medium", "low") else "medium",
                    "evidence": str(it.get("evidence") or "").strip(),
                })

        raw_contribs = data.get("speaker_contributions", [])
        normalized_contribs = []
        for c in raw_contribs if isinstance(raw_contribs, list) else []:
            if isinstance(c, dict) and str(c.get("speaker", "")).strip():
                kp = [str(p).strip() for p in c.get("key_points", []) if str(p).strip()]
                commits = [str(cm).strip() for cm in c.get("commitments", []) if str(cm).strip()]
                normalized_contribs.append({
                    "speaker": str(c.get("speaker", "Speaker")).strip(),
                    "role_or_perspective": str(c.get("role_or_perspective") or "Participant").strip(),
                    "key_points": kp,
                    "commitments": commits,
                })

        return {
            "summary": data.get("summary", ""),
            "detailed_summary": data.get("detailed_summary", data.get("summary", "")),
            "key_points": data.get("key_points", []),
            "speaker_contributions": normalized_contribs,
            "action_items": normalized_items,
            "degraded": False,
        }

    def _fallback(self, transcript: str, reason: str) -> dict:
        """Basic non-AI extraction, used only when the LLM call fails. Clearly
        labeled as degraded so it's obvious this isn't the real summary quality."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", transcript) if s.strip()]
        trigger_words = ["will", "need to", "should", "must", "complete", "finish", "send", "prepare", "create", "update"]
        actions = [
            {
                "task": s,
                "owner": "Not specified",
                "deadline": "Not specified",
                "priority": "medium",
                "evidence": "",
            }
            for s in sentences if any(w in s.lower() for w in trigger_words)
        ]
        return {
            "summary": f"⚠️ AI summary unavailable ({reason}). Showing a basic extraction instead.",
            "detailed_summary": " ".join(sentences[:8]) or "Not enough transcript content to summarize.",
            "key_points": sentences[:5],
            "speaker_contributions": [],
            "action_items": actions[:10],
            "degraded": True,
        }

    def _empty(self, message: str) -> dict:
        return {
            "summary": message,
            "detailed_summary": message,
            "key_points": [],
            "speaker_contributions": [],
            "action_items": [],
            "degraded": False,
        }


class OllamaUnavailable(Exception):
    pass
