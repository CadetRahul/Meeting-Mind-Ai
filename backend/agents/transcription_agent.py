import logging
import math
import os
import subprocess
import time
import uuid
import wave
from pathlib import Path
from dotenv import load_dotenv
import httpx

load_dotenv(override=True)
logger = logging.getLogger("meetingmind.transcription")

GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
CHUNK_SECONDS = 600  # 10-minute slices: ~4.8 MB in 64k MP3 (well under Groq's 25 MB limit)


class TranscriptionAgent:
    """Transcription Agent supporting both ultra-fast Groq Whisper Cloud (LPU)
    and offline Faster-Whisper CPU execution.

    1. Groq Cloud (default): Uses Groq's whisper-large-v3-turbo API.
       - Audio is compressed to 64k mono MP3 and split into 10-minute slices
         if needed to strictly stay under Groq's 25 MB request limit.
       - Near real-time inference (20 min audio transcribed in ~2-4 seconds).
       - Timestamps and segment metadata are preserved and aligned.

    2. Local Whisper (fallback or offline): Uses faster-whisper with greedy
       decoding (beam=1) and optional English-specialized models.
       - Lazy-loaded to keep startup instant and save RAM when using Groq.
    """

    def __init__(self, model_size: str | None = None, language: str | None = None):
        load_dotenv(override=True)
        self.provider = os.getenv("TRANSCRIPTION_PROVIDER", "deepgram").lower()
        self.deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-2")
        self.groq_whisper_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
        self.language = language or os.getenv("WHISPER_LANGUAGE", "en")
        if self.language and self.language.lower() == "auto":
            self.language = None  # Whisper/Deepgram will auto-detect

        self.raw_model_size = model_size or os.getenv("WHISPER_MODEL", "base")
        if (
            (not self.language or self.language.lower() == "en")
            and self.raw_model_size in ("tiny", "base", "small", "medium")
            and not self.raw_model_size.endswith(".en")
        ):
            self.model_size = f"{self.raw_model_size}.en"
        else:
            self.model_size = self.raw_model_size

        default_threads = max(1, min(6, (os.cpu_count() or 4) - 1))
        self.cpu_threads = int(os.getenv("WHISPER_THREADS", str(default_threads)))
        self._local_model = None

    def _get_local_model(self):
        if self._local_model is None:
            from faster_whisper import WhisperModel
            logger.info(
                "Lazy-loading local Faster-Whisper model=%s (resolved from %s, language=%s, cpu_threads=%d)",
                self.model_size,
                self.raw_model_size,
                self.language or "auto",
                self.cpu_threads,
            )
            self._local_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=self.cpu_threads,
            )
        return self._local_model

    def transcribe(self, audio_path: Path, on_progress=None, on_log=None) -> dict:
        """Returns {"text": full transcript, "segments": [{"start","end","text","speaker"}, ...], "speakers": [...], "diarized": bool}.
        Segments carry timestamps, which the next agents (diarization, RAG, Q&A) need."""
        load_dotenv(override=True)
        provider = os.getenv("TRANSCRIPTION_PROVIDER", self.provider).lower()
        deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        groq_key = os.getenv("GROQ_API_KEY", "").strip()

        if provider == "deepgram":
            if deepgram_key:
                try:
                    return self._transcribe_deepgram(audio_path, on_progress, on_log)
                except Exception as exc:
                    logger.warning("Deepgram cloud transcription failed (%s). Falling back to Groq / local...", exc)
                    if on_log:
                        on_log(f"Deepgram error ({exc}). Falling back to Groq Cloud Whisper...", lvl="warn")
            else:
                logger.info("DEEPGRAM_API_KEY not configured. Falling back to Groq Cloud Whisper...")
                if on_log:
                    on_log("DEEPGRAM_API_KEY not set in .env. Falling back to Groq Cloud Whisper + local diarization...", lvl="info")

        if groq_key:
            try:
                return self._transcribe_groq(audio_path, on_progress, on_log)
            except Exception as exc:
                logger.warning("Groq cloud transcription failed (%s). Falling back to local Whisper...", exc)
                if on_log:
                    on_log(f"Groq transcription error ({exc}). Falling back to local Faster-Whisper on CPU...", lvl="warn")
                return self._transcribe_local(audio_path, on_progress, on_log)

        return self._transcribe_local(audio_path, on_progress, on_log)

    def _transcribe_deepgram(self, audio_path: Path, on_progress=None, on_log=None) -> dict:
        """Ultra-fast cloud transcription AND acoustic speaker diarization in a single API call."""
        key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        model = os.getenv("DEEPGRAM_MODEL", self.deepgram_model)
        total_duration = self._get_audio_duration(audio_path)

        if on_log:
            if total_duration > 0:
                m = int(total_duration // 60)
                s = int(total_duration % 60)
                on_log(f"Audio loaded: duration {m}m {s:02d}s ({round(total_duration, 1)}s total)")
            on_log(f"Sending audio to Deepgram Cloud ({model}) for unified transcription & diarization...")

        url = "https://api.deepgram.com/v1/listen"
        params = {
            "model": model,
            "smart_format": "true",
            "punctuate": "true",
            "diarize": "true",
            "utterances": "true",
            "paragraphs": "true",
        }
        if self.language and self.language != "auto":
            params["language"] = self.language

        content_type = "audio/wav"
        if audio_path.suffix.lower() == ".mp3":
            content_type = "audio/mp3"
        elif audio_path.suffix.lower() == ".m4a":
            content_type = "audio/m4a"

        headers = {
            "Authorization": f"Token {key}",
            "Content-Type": content_type,
        }

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        response = httpx.post(url, params=params, headers=headers, content=audio_bytes, timeout=180.0)
        response.raise_for_status()
        data = response.json()

        results = data.get("results", {})
        channels = results.get("channels", [])
        alt = channels[0].get("alternatives", [{}])[0] if channels else {}
        full_text = alt.get("transcript", "").strip()

        utterances = results.get("utterances", [])
        segments = []
        speaker_talk_time = {}

        if utterances:
            for u in utterances:
                txt = u.get("transcript", "").strip()
                if not txt:
                    continue
                spk_idx = u.get("speaker", 0) + 1
                spk_name = f"Speaker {spk_idx}"
                s_start = round(u.get("start", 0.0), 2)
                s_end = round(u.get("end", 0.0), 2)
                dur = max(0.1, s_end - s_start)
                speaker_talk_time[spk_name] = speaker_talk_time.get(spk_name, 0.0) + dur
                segments.append({
                    "start": s_start,
                    "end": s_end,
                    "text": txt,
                    "speaker": spk_name,
                })
        else:
            paragraphs = alt.get("paragraphs", {}).get("paragraphs", [])
            for p in paragraphs:
                spk_idx = p.get("speaker", 0) + 1
                spk_name = f"Speaker {spk_idx}"
                p_start = round(p.get("start", 0.0), 2)
                p_end = round(p.get("end", 0.0), 2)
                p_text = " ".join(s.get("text", "") for s in p.get("sentences", [])).strip()
                if p_text:
                    dur = max(0.1, p_end - p_start)
                    speaker_talk_time[spk_name] = speaker_talk_time.get(spk_name, 0.0) + dur
                    segments.append({
                        "start": p_start,
                        "end": p_end,
                        "text": p_text,
                        "speaker": spk_name,
                    })

        total_time = sum(speaker_talk_time.values()) or total_duration or 1.0
        speakers = [
            {
                "name": spk,
                "talk_time": round(dur, 1),
                "share": round(dur / total_time, 3),
            }
            for spk, dur in sorted(speaker_talk_time.items(), key=lambda x: x[1], reverse=True)
        ]

        if on_log:
            on_log(f"Deepgram cloud complete: {len(segments)} segments, {len(speakers)} speaker(s) identified.")

        if on_progress and total_duration > 0 and segments:
            last_seg = segments[-1]
            try:
                on_progress(total_duration, total_duration, last_seg.get("text", ""))
            except Exception:
                pass

        return {
            "text": full_text,
            "segments": segments,
            "speakers": speakers,
            "diarized": True,
        }

    def _get_audio_duration(self, audio_path: Path) -> float:
        """Determines audio duration via wave header or ffprobe."""
        if audio_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(audio_path), "rb") as wf:
                    return float(wf.getnframes()) / float(wf.getframerate())
            except Exception:
                pass
        try:
            cmd = [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.strip())
        except Exception:
            pass
        return 0.0

    def _transcribe_groq(self, audio_path: Path, on_progress=None, on_log=None) -> dict:
        key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_WHISPER_MODEL", self.groq_whisper_model)
        total_duration = self._get_audio_duration(audio_path)

        if on_log and total_duration > 0:
            m = int(total_duration // 60)
            s = int(total_duration % 60)
            on_log(f"Audio loaded: duration {m}m {s:02d}s ({round(total_duration, 1)}s total)")
            on_log(f"Transcribing via Groq Whisper Cloud ({model})...")

        # Determine chunk plan
        if total_duration > 0:
            num_chunks = max(1, math.ceil(total_duration / CHUNK_SECONDS))
        else:
            num_chunks = 1

        all_segments = []
        detected_language = None

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * CHUNK_SECONDS
            if total_duration > 0:
                chunk_dur = min(CHUNK_SECONDS, total_duration - chunk_start)
                if chunk_dur <= 0.2:
                    break
            else:
                chunk_dur = None

            # Create compressed mono MP3 slice for upload
            temp_chunk = audio_path.parent / f"groq_slice_{uuid.uuid4().hex[:8]}_{chunk_idx}.mp3"
            try:
                ffmpeg_cmd = ["ffmpeg", "-y"]
                if chunk_start > 0:
                    ffmpeg_cmd.extend(["-ss", str(round(chunk_start, 2))])
                if chunk_dur is not None:
                    ffmpeg_cmd.extend(["-t", str(round(chunk_dur, 2))])
                ffmpeg_cmd.extend([
                    "-i", str(audio_path),
                    "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
                    str(temp_chunk),
                ])
                res = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"FFmpeg slice creation failed: {res.stderr[-300:]}")

                # Call Groq API with retries for rate limits
                data = {
                    "model": model,
                    "response_format": "verbose_json",
                }
                if self.language:
                    data["language"] = self.language

                last_err = None
                resp_json = None
                for attempt in range(3):
                    try:
                        with open(temp_chunk, "rb") as f:
                            files = {"file": (temp_chunk.name, f, "audio/mp3")}
                            r = httpx.post(
                                GROQ_TRANSCRIPTIONS_URL,
                                headers={"Authorization": f"Bearer {key}"},
                                files=files,
                                data=data,
                                timeout=120.0,
                            )
                        if r.status_code == 429:
                            wait_s = 2 ** attempt + 1
                            logger.warning("Groq 429 rate limit hit, retrying in %ds...", wait_s)
                            time.sleep(wait_s)
                            continue
                        r.raise_for_status()
                        resp_json = r.json()
                        break
                    except httpx.HTTPError as exc:
                        last_err = exc
                        time.sleep(1.5)

                if resp_json is None:
                    raise RuntimeError(f"Groq API call failed after retries: {last_err}")

                if not detected_language and resp_json.get("language"):
                    detected_language = resp_json.get("language")

                raw_segments = resp_json.get("segments", [])
                last_txt = ""

                if raw_segments:
                    for s in raw_segments:
                        txt = s.get("text", "").strip()
                        if not txt:
                            continue
                        s_start = round(s.get("start", 0.0) + chunk_start, 2)
                        s_end = round(s.get("end", 0.0) + chunk_start, 2)
                        all_segments.append({"start": s_start, "end": s_end, "text": txt})
                        last_txt = txt
                else:
                    # Fallback if verbose_json didn't include segment breakdown
                    chunk_text = resp_json.get("text", "").strip()
                    if chunk_text:
                        end_t = round(chunk_start + (chunk_dur or 0.0), 2)
                        all_segments.append({"start": round(chunk_start, 2), "end": end_t, "text": chunk_text})
                        last_txt = chunk_text

                # Report progress
                current_time = round(chunk_start + (chunk_dur or 0.0), 2)
                if on_progress and total_duration > 0:
                    try:
                        on_progress(current_time, total_duration, last_txt or "Transcribing...")
                    except Exception:
                        pass

                if on_log and num_chunks > 1:
                    on_log(f"Transcribed slice {chunk_idx + 1}/{num_chunks} ({round(current_time, 1)}s / {round(total_duration, 1)}s)")

            finally:
                temp_chunk.unlink(missing_ok=True)

        full_text = "\n".join(seg["text"] for seg in all_segments)

        if not self.language and detected_language:
            detected_msg = f"Auto-detected language={detected_language}"
            logger.info(detected_msg)
            if on_log:
                on_log(detected_msg)

        return {"text": full_text, "segments": all_segments}

    def _transcribe_local(self, audio_path: Path, on_progress=None, on_log=None) -> dict:
        """Local Faster-Whisper fallback."""
        model = self._get_local_model()
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=self.language,
            task="transcribe",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            beam_size=1,  # Greedy decoding: 2.5x faster on CPU
            best_of=1,
            condition_on_previous_text=False,
        )
        total_duration = getattr(info, "duration", 0.0) or 0.0
        if on_log and total_duration > 0:
            m = int(total_duration // 60)
            s = int(total_duration % 60)
            on_log(f"Audio loaded: duration {m}m {s:02d}s ({round(total_duration, 1)}s total)")

        segments = []
        for s in segments_iter:
            txt = s.text.strip()
            if txt:
                seg_dict = {"start": round(s.start, 2), "end": round(s.end, 2), "text": txt}
                segments.append(seg_dict)
                if on_progress and total_duration > 0:
                    try:
                        on_progress(round(s.end, 2), round(total_duration, 2), txt)
                    except Exception:
                        pass

        text = "\n".join(seg["text"] for seg in segments)

        if not self.language and info is not None:
            detected_msg = f"Auto-detected language={info.language} (confidence={getattr(info, 'language_probability', 0.0):.2f})"
            logger.info(detected_msg)
            if on_log:
                on_log(detected_msg)

        return {"text": text, "segments": segments}

    def run(self, audio_path: Path) -> str:
        """Plain transcript text only (kept for compatibility)."""
        return self.transcribe(audio_path)["text"]
