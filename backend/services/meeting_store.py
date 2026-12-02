"""Saves each processed meeting as a small JSON file so the Q&A box can
answer questions about it later (even after a server restart)."""
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_JOB_ID = re.compile(r"[0-9a-f]{32}")


def _path(job_id: str) -> Path:
    # job_id comes from the browser, so only accept the exact format we generate
    if not _JOB_ID.fullmatch(job_id or ""):
        raise ValueError("Invalid meeting id.")
    return DATA_DIR / f"{job_id}.json"


def save_meeting(job_id: str, data: dict) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    path = _path(job_id)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_meeting(job_id: str) -> dict | None:
    path = _path(job_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
