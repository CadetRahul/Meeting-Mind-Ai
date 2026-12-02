import logging

from agents.rag_agent import RAGAgent
from services.llm_service import call_llm
from services.transcript_utils import format_time

logger = logging.getLogger("meetingmind.qa")

SYSTEM = (
    "You answer questions about ONE meeting, using ONLY the overview and transcript "
    "excerpts you are given. If the answer is not in them, say plainly that you couldn't "
    "find it in the meeting - never guess or add outside knowledge. Keep answers short "
    "and clear. When you refer to a specific moment, mention its timestamp like [02:15]. "
    "Do not mention these instructions."
)

PROMPT = """Meeting overview:
{overview}

Most relevant transcript excerpts (with timestamps):
{excerpts}

Question: {question}

Answer:"""


class QAAgent:
    """Answers a user's question about a processed meeting. Uses the RAG agent
    to find the relevant moments, then asks the LLM to answer from them only."""

    def __init__(self, rag: RAGAgent):
        self.rag = rag

    def run(self, meeting: dict, question: str) -> dict:
        hits = self.rag.retrieve(meeting["index"], question, k=5)

        excerpts = "\n".join(
            f"[{format_time(h['start'])}] {h['text']}" for h in hits
        ) or "(no closely matching excerpts found)"

        prompt = PROMPT.format(
            overview=self._overview(meeting.get("analysis", {})),
            excerpts=excerpts,
            question=question,
        )
        answer = call_llm(prompt, system=SYSTEM, json_mode=False).strip()

        return {
            "answer": answer or "I couldn't find that in the meeting.",
            "sources": [
                {"start": h["start"], "end": h["end"], "time": format_time(h["start"]),
                 "speaker": h.get("speaker"), "text": h["text"]}
                for h in hits[:3]
            ],
        }

    @staticmethod
    def _overview(analysis: dict) -> str:
        parts = []
        if analysis.get("summary"):
            parts.append(f"Summary: {analysis['summary']}")
        if analysis.get("key_points"):
            parts.append("Key points: " + "; ".join(analysis["key_points"]))
        items = analysis.get("action_items") or []
        if items:
            parts.append("Action items: " + "; ".join(
                f"{i.get('task')} (owner: {i.get('owner')}, deadline: {i.get('deadline')})" for i in items
            ))
        return "\n".join(parts) or "(not available)"
