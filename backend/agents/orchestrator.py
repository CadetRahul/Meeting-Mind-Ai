import concurrent.futures
import logging
import os
from pathlib import Path

from agents.transcription_agent import TranscriptionAgent
from agents.summary_agent import SummaryAgent
from agents.speaker_diarization_agent import SpeakerDiarizationAgent
from agents.rag_agent import RAGAgent
from agents.qa_agent import QAAgent
from agents.future.calendar_agent import CalendarAgent
from agents.future.email_agent import EmailAgent
from services.transcript_utils import build_labeled_transcript, has_speakers

logger = logging.getLogger("meetingmind.orchestrator")


class MeetingOrchestrator:
    """High-Speed Pipeline:

        1. Concurrent Audio Phase (Parallel ThreadPool):
           - Transcription Agent (faster-whisper, tuned beam_size=3)
           - Speaker Diarization Agent (sherpa-onnx, multi-threaded)
        2. Alignment:
           - Fast timestamp assignment of speakers to transcript segments
        3. Unified Meeting Intelligence (Single LLM Call):
           - Summary & Meeting Minutes Agent (Executive summary, chronological minutes,
             key decisions, structured action items)
        4. Calendar & Email Integrations:
           - Calendar Agent (generates 1-click Google Calendar events & .ics)
           - Email Agent (generates executive follow-up email drafts in text & HTML)
        5. RAG Index & Q&A Agent:
           - Fast indexing for 'Ask this meeting' queries
    """

    def __init__(self):
        self.transcription_agent = TranscriptionAgent()
        self.summary_agent = SummaryAgent()
        self.diarization_agent = SpeakerDiarizationAgent()
        self.rag_agent = RAGAgent()
        self.qa_agent = QAAgent(self.rag_agent)
        self.calendar_agent = CalendarAgent()
        self.email_agent = EmailAgent()
        self.diarization_enabled = os.getenv("ENABLE_DIARIZATION", "true").lower() != "false"

    def process_meeting(self, audio_path: Path, on_progress=None, on_log=None) -> dict:
        notes: list[str] = []

        def log(msg: str, lvl: str = "info"):
            logger.info(msg)
            if on_log:
                on_log(msg, level=lvl)

        def progress(pct: int, stage_id: str, stage_label: str, msg: str, meta: dict = None):
            if on_progress:
                on_progress(pct, stage_id, stage_label, msg, meta)

        def format_time(sec: float) -> str:
            t = max(0, int(sec))
            h = t // 3600
            m = (t % 3600) // 60
            s = t % 60
            return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

        log(f"Starting pipeline on audio file: {audio_path.name}")

        # Check if GPU/CUDA is available
        cuda_present = False
        try:
            import torch
            cuda_present = torch.cuda.is_available()
        except Exception:
            pass

        tr_result = None
        turns = None

        provider = getattr(self.transcription_agent, "provider", "").lower()
        deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        is_deepgram = (provider == "deepgram" and bool(deepgram_key))
        is_groq = (provider == "groq" or (provider == "deepgram" and not deepgram_key)) and bool(os.getenv("GROQ_API_KEY", "").strip())
        groq_m = getattr(self.transcription_agent, "groq_whisper_model", "whisper-large-v3-turbo")
        deepgram_m = getattr(self.transcription_agent, "deepgram_model", "nova-2")

        if is_deepgram:
            # Deepgram handles both transcription & acoustic diarization in cloud in ~1-2s
            progress(10, "transcription", "Transcribing & Diarizing", f"Transcribing & diarizing via Deepgram Cloud ({deepgram_m})...")
            try:
                tr_result = self.transcription_agent.transcribe(audio_path, None, log)
            except Exception as exc:
                logger.exception("Deepgram transcription failed")
                log(f"Deepgram failed: {exc}", lvl="error")
                raise RuntimeError(f"Deepgram failed: {exc}") from exc
        elif not (cuda_present or is_groq):
            # Sequential pipeline on CPU only when running local faster-whisper (prevents core contention)
            def tr_callback(current_sec: float, total_sec: float, txt: str):
                ratio = min(1.0, current_sec / total_sec) if total_sec > 0 else 0.0
                pct = 10 + int(ratio * 45)  # spans 10% to 55%
                time_str = f"{format_time(current_sec)} / {format_time(total_sec)}"
                progress(
                    pct,
                    "transcription",
                    "Transcribing speech",
                    f"Transcribed {time_str} ({int(ratio * 100)}%)",
                    {"current": current_sec, "total": total_sec, "text": txt},
                )
                log(f"[{format_time(current_sec)}] {txt}")

            progress(10, "transcription", "Transcribing speech", "Transcribing speech with Whisper (local CPU)...")
            try:
                tr_result = self.transcription_agent.transcribe(audio_path, tr_callback, log)
            except Exception as exc:
                logger.exception("Transcription failed")
                log(f"Transcription failed: {exc}", lvl="error")
                raise RuntimeError(f"Transcription failed: {exc}") from exc

            if self.diarization_enabled:
                progress(55, "diarization", "Identifying speakers", "Detecting speaker voice turns...")
                turns = self._run_diarize(audio_path, notes, log)
        else:
            # Parallel pipeline: Groq cloud transcription (network I/O) and diarization run concurrently
            init_msg = f"Starting parallel Groq Cloud ({groq_m}) & diarization..." if is_groq else "Starting parallel Whisper transcription & diarization..."
            progress(10, "transcription", "Transcribing speech", init_msg)

            def tr_callback(current_sec: float, total_sec: float, txt: str):
                ratio = min(1.0, current_sec / total_sec) if total_sec > 0 else 0.0
                pct = 10 + int(ratio * 50)  # spans 10% to 60%
                time_str = f"{format_time(current_sec)} / {format_time(total_sec)}"
                progress(
                    pct,
                    "transcription",
                    "Transcribing speech",
                    f"Transcribed {time_str} ({int(ratio * 100)}%)",
                    {"current": current_sec, "total": total_sec, "text": txt},
                )
                log(f"[{format_time(current_sec)}] {txt}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_tr = executor.submit(self.transcription_agent.transcribe, audio_path, tr_callback, log)
                future_diar = None
                if self.diarization_enabled:
                    future_diar = executor.submit(self._run_diarize, audio_path, notes, log)

                try:
                    tr_result = future_tr.result()
                except Exception as exc:
                    logger.exception("Transcription failed")
                    log(f"Transcription failed: {exc}", lvl="error")
                    raise RuntimeError(f"Transcription failed: {exc}") from exc

                if future_diar:
                    turns = future_diar.result()

        transcript = tr_result.get("text", "")
        segments = tr_result.get("segments", [])
        speakers: list[dict] = tr_result.get("speakers", [])
        is_already_diarized = tr_result.get("diarized", False)
        has_speech = bool(transcript.strip())

        if is_already_diarized:
            progress(65, "diarization", "Speakers aligned", f"Deepgram Cloud aligned {len(speakers)} distinct speaker(s).")
            log(f"Deepgram cloud complete: {len(segments)} segments, {len(speakers)} speaker(s) identified.")
        else:
            progress(65, "diarization", "Aligning speakers", "Aligning detected speakers with transcript...")
            log(f"Transcription complete: extracted {len(segments)} segments ({len(transcript)} characters).")

            # 2) Fast speaker alignment (< 5ms)
            if has_speech and turns and segments:
                try:
                    assigned = self.diarization_agent.assign(segments, turns)
                    segments = assigned.get("segments", segments)
                    speakers = assigned.get("speakers", [])
                    log(f"Speaker alignment complete: {len(speakers)} distinct speaker(s) identified.")
                except Exception as exc:
                    logger.exception("Speaker assignment failed")
                    notes.append(f"Speaker alignment skipped: {exc}")
                    log(f"Speaker alignment skipped: {exc}", lvl="warn")
            else:
                if not has_speech:
                    log("No intelligible speech detected in this audio recording.", lvl="warn")

        # 3) Build labeled transcript for higher LLM accuracy
        labeled_transcript = build_labeled_transcript(segments) if has_speakers(segments) else transcript

        # 4) Unified Summary, Minutes & Action Items in ONE LLM call
        provider_info = f"{self.summary_agent.provider}"
        if self.summary_agent.provider == "groq":
            provider_info += f" ({self.summary_agent.groq_model})"
        elif self.summary_agent.provider == "ollama":
            provider_info += f" ({self.summary_agent.ollama_model})"

        progress(75, "llm_generation", "Generating minutes & actions", f"Querying {provider_info} for executive summary and action items...")
        log(f"Sending prompt to LLM ({provider_info}). Generating executive summary, chronological minutes, and action items...")

        analysis = self.summary_agent.run(labeled_transcript)
        if analysis.get("degraded"):
            log("LLM generation returned fallback extraction.", lvl="warn")
        else:
            action_count = len(analysis.get("action_items", []))
            point_count = len(analysis.get("key_points", []))
            log(f"LLM intelligence complete: {point_count} key points, {action_count} action items extracted.")

        # 5) Calendar events & Email draft preparation
        progress(90, "integrations", "Finalizing insights", "Generating calendar holds & follow-up email drafts...")
        calendar_events = []
        email_draft = {}
        if has_speech:
            try:
                action_items = analysis.get("action_items", [])
                calendar_events = self.calendar_agent.generate_events(action_items, meeting_title=audio_path.stem)
                if calendar_events:
                    log(f"Generated {len(calendar_events)} calendar hold event(s).")
            except Exception as exc:
                logger.warning("Calendar event generation skipped: %s", exc)

            try:
                email_draft = self.email_agent.generate_draft(
                    analysis,
                    filename=audio_path.name,
                    speakers=speakers,
                )
                if email_draft.get("subject"):
                    log("Generated follow-up executive email draft.")
            except Exception as exc:
                logger.warning("Email draft generation skipped: %s", exc)

        analysis["calendar_events"] = calendar_events
        analysis["email_draft"] = email_draft

        # 6) Index for Q&A (needs no LLM)
        progress(95, "indexing", "Building search index", "Indexing transcript for Q&A...")
        index = None
        if has_speech:
            index = self._optional(
                "RAGAgent",
                lambda: self.rag_agent.build_index(segments),
                notes,
                "Q&A search index couldn't be built",
            )
            if index:
                log(f"Search index built successfully ({index.get('mode', 'keyword')} mode).")

        progress(100, "complete", "Analysis complete", "Meeting analyzed successfully!")
        log("All pipeline stages completed successfully!")

        return {
            "transcript": transcript,
            "segments": segments,
            "speakers": speakers,
            "analysis": analysis,
            "index": index,
            "notes": notes,
        }

    def _run_diarize(self, audio_path: Path, notes: list[str], log_fn=None):
        """Runs diarization voice turn extraction safely."""
        try:
            logger.info("Running parallel speaker diarization on %s", audio_path.name)
            if log_fn:
                log_fn("Running speaker diarization on audio...")
            return self.diarization_agent.diarize(audio_path)
        except Exception as exc:
            logger.warning("Speaker diarization skipped (%s)", exc)
            notes.append(f"Speaker detection was skipped: {exc}")
            if log_fn:
                log_fn(f"Speaker detection skipped: {exc}", lvl="warn")
            return None

    @staticmethod
    def _optional(name: str, fn, notes: list[str], note_text: str):
        """Run an optional agent. On failure return None and record a note."""
        try:
            logger.info("Running %s", name)
            return fn()
        except Exception as exc:
            logger.exception("%s failed - continuing without it", name)
            notes.append(f"{note_text}: {exc}")
            return None
