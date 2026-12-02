import asyncio
import datetime
import logging
import threading
import traceback
from typing import Any

logger = logging.getLogger("meetingmind.jobs")


class MeetingJob:
    def __init__(self, job_id: str, filename: str):
        self.job_id = job_id
        self.filename = filename
        self.status = "processing"  # "processing", "completed", "failed"
        self.stage = "audio_extraction"
        self.stage_label = "Extracting audio"
        self.progress = 5
        self.message = "File received, starting audio extraction..."
        self.logs: list[dict] = []
        self.error: dict | None = None
        self.result: dict | None = None
        self.created_at = datetime.datetime.now().isoformat()
        self.updated_at = self.created_at
        self._listeners: list[tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = []
        self._lock = threading.Lock()

    def add_log(self, message: str, level: str = "info"):
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        entry = {"time": now_str, "level": level, "message": str(message)}
        with self._lock:
            self.logs.append(entry)
            if len(self.logs) > 600:
                self.logs.pop(0)
        self._broadcast({"type": "log", **entry})

    def update_progress(self, progress: int, stage: str, stage_label: str, message: str, meta: dict | None = None):
        with self._lock:
            self.progress = min(100, max(0, int(progress)))
            self.stage = stage
            self.stage_label = stage_label
            self.message = message
            self.updated_at = datetime.datetime.now().isoformat()

        payload = {
            "type": "progress",
            "progress": self.progress,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "message": self.message,
            "meta": meta or {},
        }
        self._broadcast(payload)

    def set_completed(self, result: dict):
        with self._lock:
            self.status = "completed"
            self.progress = 100
            self.stage = "complete"
            self.stage_label = "Analysis complete"
            self.message = "All meeting insights generated successfully."
            self.result = result
            self.updated_at = datetime.datetime.now().isoformat()

        self.add_log("✓ Processing finished successfully! Loading insights...", level="success")
        self._broadcast({"type": "complete", "result": result})

    def set_failed(self, stage: str, message: str, exc: Exception | None = None, hint: str = ""):
        tb_str = traceback.format_exc() if exc else ""
        if "NoneType: None" in tb_str:
            tb_str = ""
        error_info = {
            "stage": stage,
            "message": str(message),
            "exception_type": type(exc).__name__ if exc else "RuntimeError",
            "traceback": tb_str,
            "hint": hint,
            "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        }
        with self._lock:
            self.status = "failed"
            self.error = error_info
            self.stage = stage
            self.stage_label = f"Failed at {stage}"
            self.message = f"Error during {stage}: {message}"
            self.updated_at = datetime.datetime.now().isoformat()

        self.add_log(f"❌ Failed during [{stage}]: {message}", level="error")
        if hint:
            self.add_log(f"💡 Solution Hint: {hint}", level="warn")
        self._broadcast({"type": "error", "error": error_info})

    def register_listener(self, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop):
        with self._lock:
            self._listeners.append((queue, loop))

    def unregister_listener(self, queue: asyncio.Queue):
        with self._lock:
            self._listeners = [(q, l) for (q, l) in self._listeners if q is not queue]

    def _broadcast(self, event_data: dict):
        with self._lock:
            listeners = list(self._listeners)
        for q, loop in listeners:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(q.put_nowait, event_data)
            except Exception:
                pass

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "job_id": self.job_id,
                "filename": self.filename,
                "status": self.status,
                "stage": self.stage,
                "stage_label": self.stage_label,
                "progress": self.progress,
                "message": self.message,
                "logs": list(self.logs),
                "error": self.error,
                "result": self.result,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
            }


class JobManager:
    def __init__(self):
        self._jobs: dict[str, MeetingJob] = {}
        self._lock = threading.Lock()

    def create_job(self, job_id: str, filename: str) -> MeetingJob:
        with self._lock:
            job = MeetingJob(job_id, filename)
            self._jobs[job_id] = job
            # Keep max 50 jobs in memory
            if len(self._jobs) > 50:
                oldest_key = next(iter(self._jobs))
                del self._jobs[oldest_key]
            return job

    def get_job(self, job_id: str) -> MeetingJob | None:
        with self._lock:
            return self._jobs.get(job_id)


job_manager = JobManager()
