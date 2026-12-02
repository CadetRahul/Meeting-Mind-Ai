# Future Agents — placeholders only

These agents are intentionally NOT connected to the current workflow:

- calendar_agent.py
- email_agent.py
- mcp_agent.py

Already built and connected (see `agents/orchestrator.py`):

- Speaker Diarization Agent
- Action Item Agent
- Sentiment Agent
- RAG Agent
- Q&A Agent

To add another agent: build it in `agents/`, then call it from `agents/orchestrator.py`
using `self._optional(...)` so a failure never breaks the whole upload.
