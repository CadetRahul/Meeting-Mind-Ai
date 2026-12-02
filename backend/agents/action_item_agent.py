import logging

from services.llm_service import call_llm_json, chunk_text

logger = logging.getLogger("meetingmind.action_items")

PROMPT = """You extract action items from a meeting transcript.

An action item is a concrete task that someone committed to, or was asked, to do.
Do NOT include general discussion, opinions, or things that already happened.

Return ONLY valid JSON of this shape:
{{"action_items": [
  {{"task": "short imperative sentence",
    "owner": "person's name exactly as spoken, or 'Not specified'",
    "deadline": "deadline exactly as spoken (e.g. 'Friday', 'next week'), or 'Not specified'",
    "priority": "high | medium | low",
    "evidence": "the exact words from the transcript that show this task (max 20 words)"}}
]}}

Rules:
- priority = high if urgent/blocking/tight deadline was stated, low if 'whenever/nice to have', otherwise medium.
- Never invent owners or deadlines. If unsure, use 'Not specified'.
- Lines may start with a speaker label like 'Speaker 2:'. If a speaker says 'I will ...' and no
  name is given, use that speaker label as the owner. If a real name is spoken, prefer the name.
- If there are no action items, return {{"action_items": []}}.

Transcript:
{transcript}
"""

VALID_PRIORITY = {"high", "medium", "low"}


class ActionItemAgent:
    def run(self, transcript: str) -> list[dict]:
        if not transcript.strip():
            return []

        items: list[dict] = []
        for chunk in chunk_text(transcript):
            data = call_llm_json(PROMPT.format(transcript=chunk))
            items.extend(self._normalize(data.get("action_items", [])))
        return self._dedupe(items)

    @staticmethod
    def _normalize(raw_items) -> list[dict]:
        cleaned = []
        for it in raw_items if isinstance(raw_items, list) else []:
            if not isinstance(it, dict) or not str(it.get("task", "")).strip():
                continue
            priority = str(it.get("priority", "medium")).lower()
            cleaned.append({
                "task": str(it["task"]).strip(),
                "owner": str(it.get("owner") or "Not specified").strip(),
                "deadline": str(it.get("deadline") or "Not specified").strip(),
                "priority": priority if priority in VALID_PRIORITY else "medium",
                "evidence": str(it.get("evidence") or "").strip(),
            })
        return cleaned

    @staticmethod
    def _dedupe(items: list[dict]) -> list[dict]:
        seen, unique = set(), []
        for it in items:
            key = " ".join(it["task"].lower().split())
            if key not in seen:
                seen.add(key)
                unique.append(it)
        return unique
