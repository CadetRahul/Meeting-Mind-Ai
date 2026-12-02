import asyncio
import importlib.util
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from services.media_service import prepare_audio
from agents.orchestrator import MeetingOrchestrator
from services.meeting_store import save_meeting, load_meeting
from services.job_manager import job_manager

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("meetingmind.main")

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
AUDIO_DIR = BASE_DIR / "audio"
UPLOAD_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

app = FastAPI(title="MeetingMind AI - MVP")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = MeetingOrchestrator()

ALLOWED = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v",
    ".mp3", ".wav", ".m4a", ".ogg", ".flac",
}
MAX_BYTES = 500 * 1024 * 1024  # 500 MB


@app.get("/")
def root():
    return {"message": "MeetingMind AI MVP is running"}


@app.get("/api/health")
def health():
    """Lets the frontend show *why* something might fail before the user
    even uploads a file, instead of a confusing error after the fact."""
    load_dotenv(BASE_DIR / ".env", override=True)
    status = {"ffmpeg": False, "ollama": False}

    status["ffmpeg"] = shutil.which("ffmpeg") is not None

    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    status["provider"] = provider
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if provider == "groq":
        status["groq"] = bool(groq_key)
        status["ollama"] = True  # Not blocking since Groq is active
        if not groq_key:
            status["groq_hint"] = "GROQ_API_KEY is missing in backend/.env. Get a free key at https://console.groq.com/keys"
    elif provider == "ollama":
        try:
            url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
            r = httpx.get(f"{url}/api/tags", timeout=3)
            r.raise_for_status()
            model = os.getenv("OLLAMA_MODEL", "llama3.2").split(":")[0]
            names = {m.get("name", "").split(":")[0] for m in r.json().get("models", [])}
            status["ollama"] = model in names
            if not status["ollama"]:
                status["ollama_hint"] = f"Ollama is running but model '{model}' isn't pulled yet."
        except Exception:
            status["ollama"] = False
            status["ollama_hint"] = "Ollama isn't reachable. Start it with: ollama serve"
    else:
        status["ollama"] = True  # not using ollama, so it's not a blocker

    # Transcription provider status
    trans_provider = os.getenv("TRANSCRIPTION_PROVIDER", "deepgram").lower()
    status["transcription_provider"] = trans_provider
    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()

    if trans_provider == "deepgram":
        status["deepgram"] = bool(deepgram_key)
        if not deepgram_key:
            status["deepgram_hint"] = "DEEPGRAM_API_KEY is missing in backend/.env. (Falling back to Groq Cloud Whisper automatically)."
    elif trans_provider == "groq":
        status["groq_transcription"] = bool(groq_key)
        if not groq_key:
            status["groq_transcription_hint"] = "GROQ_API_KEY is missing for Groq cloud transcription."
    else:
        status["groq_transcription"] = True

    # If deepgram is selected but key is missing, groq fallback keeps the app ready
    if trans_provider == "deepgram":
        trans_ok = bool(deepgram_key) or bool(groq_key)
    elif trans_provider == "groq":
        trans_ok = bool(groq_key)
    else:
        trans_ok = True

    # Optional features: they never block "ready", they just tell the UI what's available.
    status["search"] = "keyword"
    if provider == "ollama":
        try:
            url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
            embed = os.getenv("EMBED_MODEL", "nomic-embed-text").split(":")[0]
            tags = httpx.get(f"{url}/api/tags", timeout=1).json().get("models", [])
            if embed in {m.get("name", "").split(":")[0] for m in tags}:
                status["search"] = "semantic"
        except Exception:
            pass
    status["diarization"] = importlib.util.find_spec("sherpa_onnx") is not None

    llm_ok = status["groq"] if provider == "groq" else status["ollama"]
    status["ready"] = bool(status["ffmpeg"] and llm_ok and trans_ok)
    return status


def _run_processing_worker(job_id: str, input_path: Path, audio_path: Path, filename: str):
    job = job_manager.get_job(job_id)
    if not job:
        return

    try:
        file_size_mb = round(input_path.stat().st_size / (1024 * 1024), 2)
        job.add_log(f"Upload received: '{filename}' ({file_size_mb} MB).")
        job.update_progress(5, "audio_extraction", "Extracting audio", "Extracting and normalizing audio with FFmpeg...")
        job.add_log("Starting FFmpeg conversion to 16kHz mono WAV...")

        prepare_audio(input_path, audio_path)
        job.add_log("Audio extraction completed. Normalized WAV ready.")

        trans_prov = os.getenv("TRANSCRIPTION_PROVIDER", "deepgram").lower()
        deepgram_k = os.getenv("DEEPGRAM_API_KEY", "").strip()
        groq_k = os.getenv("GROQ_API_KEY", "").strip()
        if trans_prov == "deepgram" and deepgram_k:
            init_trans_msg = "Starting Deepgram Cloud transcription & cloud diarization..."
        elif groq_k:
            init_trans_msg = "Starting Groq cloud transcription & speaker diarization..."
        else:
            init_trans_msg = "Starting parallel Whisper transcription & speaker diarization..."
        job.update_progress(10, "transcription", "Transcribing speech", init_trans_msg)

        def on_prog(pct: int, stage_id: str, stage_label: str, msg: str, meta: dict = None):
            job.update_progress(pct, stage_id, stage_label, msg, meta)

        def on_lg(msg: str, level: str = "info"):
            job.add_log(msg, level=level)

        result = orchestrator.process_meeting(audio_path, on_progress=on_prog, on_log=on_lg)

        qa_ready = False
        if result.get("index"):
            try:
                save_meeting(job_id, {
                    "filename": filename,
                    "analysis": result["analysis"],
                    "segments": result["segments"],
                    "index": result["index"],
                })
                qa_ready = True
            except Exception:
                logger.exception("Couldn't save meeting %s", job_id)
                result["notes"].append("Q&A is unavailable for this meeting (couldn't save it).")

        final_payload = {
            "job_id": job_id,
            "filename": filename,
            "analysis": result["analysis"],
            "transcript": result["transcript"],
            "segments": result["segments"],
            "speakers": result["speakers"],
            "notes": result["notes"],
            "qa_ready": qa_ready,
            "search_mode": (result.get("index") or {}).get("mode"),
        }
        job.set_completed(final_payload)

    except Exception as exc:
        logger.exception("Analysis pipeline failed for job %s (%s)", job_id, filename)
        stage = job.stage or "unknown"
        msg = str(exc)
        hint = ""
        if "ffmpeg" in msg.lower():
            stage = "audio_extraction"
            hint = "FFmpeg conversion failed. Ensure FFmpeg is installed, on PATH, and the file codec is valid."
        elif "ollama" in msg.lower() or "llm" in stage or "tags" in msg.lower():
            stage = "llm_generation"
            hint = "Ollama connection or model error. Check if Ollama is running and run 'ollama list' in PowerShell."
        elif "transcription" in stage or "whisper" in msg.lower():
            stage = "transcription"
            hint = "Transcription encountered an error. Check if audio is intelligible and system has available RAM."
        elif "diariz" in msg.lower():
            stage = "diarization"
            hint = "Speaker diarization failed. The voice model files in backend/models may be incomplete."

        job.set_failed(stage=stage, message=msg, exc=exc, hint=hint)
    finally:
        input_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)


@app.post("/api/analyze")
async def analyze_meeting(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED:
        raise HTTPException(status_code=400, detail="Upload MP4/MOV/MKV/WEBM video or MP3/WAV/M4A audio.")

    job_id = uuid4().hex
    input_path = UPLOAD_DIR / f"{job_id}{extension}"
    audio_path = AUDIO_DIR / f"{job_id}.wav"

    try:
        size = 0
        with input_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    input_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="File too large (max 500MB).")
                buffer.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {exc}")

    # Register job and launch background worker thread
    job = job_manager.create_job(job_id, file.filename or "recording")
    worker = threading.Thread(
        target=_run_processing_worker,
        args=(job_id, input_path, audio_path, file.filename or "recording"),
        daemon=True,
    )
    worker.start()

    return {
        "job_id": job_id,
        "filename": file.filename,
        "status": "processing",
    }


@app.get("/api/jobs/{job_id}/stream")
async def stream_job_events(job_id: str):
    """Server-Sent Events endpoint streaming real-time progress, log lines, and errors."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    job.register_listener(q, loop)

    async def event_generator():
        try:
            # Emit initial snapshot event
            initial_state = {
                "type": "init",
                "status": job.status,
                "stage": job.stage,
                "stage_label": job.stage_label,
                "progress": job.progress,
                "message": job.message,
                "logs": list(job.logs),
                "error": job.error,
                "result": job.result,
            }
            yield f"data: {json.dumps(initial_state)}\n\n"

            if job.status in ("completed", "failed"):
                return

            while True:
                try:
                    # Timeout after 20s of silence to send a keep-alive ping
                    event = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") in ("complete", "error"):
                        break
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            job.unregister_listener(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/status")
def get_job_status(job_id: str):
    """Polling fallback endpoint returning the full status and error diagnostics."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


class AskRequest(BaseModel):
    job_id: str
    question: str


@app.post("/api/ask")
def ask_meeting(req: AskRequest):
    """Q&A Agent endpoint: ask a question about an already-analysed meeting."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Type a question first.")
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Please keep the question under 500 characters.")

    try:
        meeting = load_meeting(req.job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid meeting id.")
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found. Analyze the file again.")

    try:
        return orchestrator.qa_agent.run(meeting, question)
    except Exception as exc:
        logger.exception("Q&A failed for %s", req.job_id)
        raise HTTPException(status_code=500, detail=f"Couldn't answer that: {exc}")


@app.get("/api/calendar/ics/{job_id}", response_class=PlainTextResponse)
def download_calendar_ics(job_id: str):
    """Download standard iCalendar (.ics) holds for this meeting's action items."""
    try:
        meeting = load_meeting(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid meeting id.")
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    events = meeting.get("analysis", {}).get("calendar_events", [])
    if not events:
        raise HTTPException(status_code=404, detail="No calendar events available for this meeting.")

    ics_parts = [e["ics_content"].strip() for e in events if e.get("ics_content")]
    body = "\r\n".join(ics_parts)
    return PlainTextResponse(
        content=body,
        media_type="text/calendar",
        headers={"Content-Disposition": f'attachment; filename="meeting_{job_id[:8]}.ics"'},
    )

