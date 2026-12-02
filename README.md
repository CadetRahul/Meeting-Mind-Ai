# MeetingMind AI

High-speed, free, and privacy-preserving meeting intelligence platform running 100% locally.

```
Media Upload → FFmpeg 
     ├── Concurrent: Whisper Transcription (beam_size=3, small)
     └── Concurrent: Speaker Diarization (sherpa-onnx, multi-threaded)
           ↓
     Fast Speaker Alignment (< 5ms)
           ↓
     Unified Meeting Minutes & Action Items Agent (Single LLM Call via Ollama)
           ├── Calendar Agent (Google Calendar 1-click holds & .ics export)
           ├── Email Agent (Professional executive follow-up email in text & HTML)
           └── RAG & Q&A Agent ("Ask this meeting")
```

## Agents & Modules

| Agent | Responsibility | Output / UI Location |
|---|---|---|
| **Transcription** | `faster-whisper` speech-to-text with timestamps (`beam_size=3`, `small`) | Transcript panel |
| **Speaker Diarization** | Identifies who spoke when (Speaker 1, 2, …) using `sherpa-onnx` (runs concurrently with Whisper) | Speakers panel, labeled transcript |
| **Summary & Minutes** | Single-pass executive summary, chronological meeting minutes, and decisions | Summary & Key points panels |
| **Action Items** | Concrete tasks with assignees, deadlines, and priorities extracted in the same pass | Action items table |
| **Calendar Agent** | Direct 1-click Google Calendar add links and downloadable `.ics` calendar files | Calendar holds panel |
| **Email Agent** | Formatted executive follow-up email drafts (plain text + styled HTML) | Follow-up Email panel |
| **RAG & Q&A** | Chunks transcript and enables semantic/BM25 question-answering on demand | Ask this meeting panel |

## Run (VS Code, Windows)

Requirements: Python 3.11+, Node.js 20+, FFmpeg on PATH, Ollama.

```bash
ollama pull llama3.2
ollama pull nomic-embed-text     # optional: semantic search (otherwise BM25 keyword search is used)
ollama serve                     # skip if Ollama is already running
```

Backend (Terminal 1):
```bash
cd backend
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
uvicorn main:app --reload
```

Frontend (Terminal 2):
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Performance Tuning Settings (`backend/.env`)

- `WHISPER_MODEL` — `small` (multilingual default) or `base` / `small.en`
- `WHISPER_LANGUAGE` — `en` (or `auto` for automatic detection)
- `ENABLE_DIARIZATION` — `true` / `false`
- `DIARIZATION_THREADS` — number of CPU threads allocated to voice recognition (defaults to 4)
- `LLM_PROVIDER` — `ollama` (default local & free)
