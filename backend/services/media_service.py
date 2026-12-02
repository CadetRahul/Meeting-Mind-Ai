from pathlib import Path
import subprocess

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def prepare_audio(input_path: Path, audio_path: Path) -> None:
    """Convert video OR audio to mono 16 kHz WAV for Whisper."""
    command = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-ac", "1", "-ar", "16000", str(audio_path)
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed. Install FFmpeg and add it to PATH.\n" + result.stderr[-1500:]
        )
