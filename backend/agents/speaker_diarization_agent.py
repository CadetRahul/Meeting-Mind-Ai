import logging
import os
import tarfile
import urllib.request
import wave
from pathlib import Path

logger = logging.getLogger("meetingmind.diarization")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_ARCHIVE = "sherpa-onnx-pyannote-segmentation-3-0"
SEGMENTATION_URL = f"{_BASE}/speaker-segmentation-models/{SEGMENTATION_ARCHIVE}.tar.bz2"
EMBEDDING_FILE = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
EMBEDDING_URL = f"{_BASE}/speaker-recongition-models/{EMBEDDING_FILE}"


class DiarizationUnavailable(Exception):
    """Raised when speaker detection can't run (package/model missing)."""


class SpeakerDiarizationAgent:
    """Answers 'who spoke when' using sherpa-onnx (runs on CPU, no PyTorch and
    no account/token needed). The two small model files are downloaded once
    into backend/models/ the first time it runs.

    Optional .env settings:
      DIARIZATION_NUM_SPEAKERS=2    (default -1 = detect automatically)
      DIARIZATION_THRESHOLD=0.5     (higher = fewer speakers, lower = more)
      DIARIZATION_THREADS=2
    """

    def __init__(self):
        self.num_speakers = int(os.getenv("DIARIZATION_NUM_SPEAKERS", "-1"))
        self.threshold = float(os.getenv("DIARIZATION_THRESHOLD", "0.72"))
        default_threads = str(min(4, os.cpu_count() or 2))
        self.threads = int(os.getenv("DIARIZATION_THREADS", default_threads))
        self._engine = None  # loaded lazily on first use

    # ---- public --------------------------------------------------------

    def diarize(self, audio_path: Path) -> list[tuple[float, float, int]]:
        """Extract voice turns directly from audio without waiting for transcription."""
        return self._diarize(audio_path)

    def assign(self, segments: list[dict], turns: list[tuple[float, float, int]]) -> dict:
        """Map extracted voice turns onto transcript segments."""
        if not turns:
            return {"segments": segments, "speakers": []}
        labeled = self._assign(segments, turns)
        return {"segments": labeled, "speakers": self._talk_time(labeled)}

    def run(self, audio_path: Path, segments: list[dict]) -> dict:
        """Adds a "speaker" label to every transcript segment.
        Returns {"segments": [...], "speakers": [{"name","talk_time","share"}]}."""
        turns = self.diarize(audio_path)
        if not turns:
            raise DiarizationUnavailable("No speech turns were detected in the audio.")
        return self.assign(segments, turns)

    # ---- engine --------------------------------------------------------

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise DiarizationUnavailable(
                "Speaker detection needs the 'sherpa-onnx' package. Run: pip install sherpa-onnx"
            ) from exc

        segmentation_model = self._ensure_segmentation_model()
        embedding_model = self._ensure_embedding_model()

        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation_model)
                ),
                num_threads=self.threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding_model), num_threads=self.threads
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=self.num_speakers, threshold=self.threshold
            ),
            min_duration_on=float(os.getenv("DIARIZATION_MIN_DURATION_ON", "0.6")),
            min_duration_off=float(os.getenv("DIARIZATION_MIN_DURATION_OFF", "0.5")),
        )
        if not config.validate():
            raise DiarizationUnavailable("Speaker detection config is invalid (model files may be corrupt).")
        self._engine = sherpa_onnx.OfflineSpeakerDiarization(config)
        return self._engine

    def _diarize(self, audio_path: Path) -> list[tuple[float, float, int]]:
        import numpy as np

        engine = self._load_engine()
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise DiarizationUnavailable("Expected a mono 16-bit WAV file.")
            if wf.getframerate() != engine.sample_rate:
                raise DiarizationUnavailable(
                    f"Expected {engine.sample_rate} Hz audio, got {wf.getframerate()} Hz."
                )
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        samples = samples.astype(np.float32) / 32768.0

        logger.info("Diarizing %.1f min of audio", len(samples) / engine.sample_rate / 60)
        result = engine.process(samples).sort_by_start_time()
        return [(r.start, r.end, r.speaker) for r in result]

    # ---- model download ------------------------------------------------

    def _ensure_segmentation_model(self) -> Path:
        model = MODELS_DIR / SEGMENTATION_ARCHIVE / "model.onnx"
        if model.exists():
            return model
        archive = MODELS_DIR / f"{SEGMENTATION_ARCHIVE}.tar.bz2"
        self._download(SEGMENTATION_URL, archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(MODELS_DIR, filter="data")
        archive.unlink(missing_ok=True)
        if not model.exists():
            raise DiarizationUnavailable("Downloaded segmentation model archive looked wrong.")
        return model

    def _ensure_embedding_model(self) -> Path:
        model = MODELS_DIR / EMBEDDING_FILE
        if not model.exists():
            self._download(EMBEDDING_URL, model)
        return model

    @staticmethod
    def _download(url: str, dest: Path) -> None:
        MODELS_DIR.mkdir(exist_ok=True)
        logger.info("Downloading speaker model (one-time): %s", dest.name)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise DiarizationUnavailable(
                f"Couldn't download the speaker model ({exc}). Check your internet connection."
            ) from exc

    # ---- mapping speakers onto transcript segments -----------------------

    @staticmethod
    def _assign(segments: list[dict], turns: list[tuple[float, float, int]]) -> list[dict]:
        if not segments:
            return []
        if not turns:
            return segments

        # 1. Map each segment to the best overlapping turn
        raw_assignments = []
        turn_durations: dict[int, float] = {}

        for seg in segments:
            best_id, best_overlap = None, 0.0
            seg_len = max(0.1, seg["end"] - seg["start"])
            for start, end, spk in turns:
                overlap = min(seg["end"], end) - max(seg["start"], start)
                if overlap > best_overlap:
                    best_id, best_overlap = spk, overlap
            if best_id is None:
                mid = (seg["start"] + seg["end"]) / 2
                best_id = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]

            raw_assignments.append((seg, best_id))
            turn_durations[best_id] = turn_durations.get(best_id, 0.0) + seg_len

        total_speech_time = sum(turn_durations.values()) or 1.0

        # 2. Prune only phantom micro-blips (< 1.5s total or < 0.8% of talk time)
        valid_speakers = {
            spk for spk, dur in turn_durations.items()
            if dur >= 1.5 or (dur / total_speech_time) >= 0.008
        }
        if not valid_speakers:
            valid_speakers = set(turn_durations.keys())

        # Build clean sequential names ordered by total speaking time
        sorted_speakers = sorted(valid_speakers, key=lambda s: turn_durations.get(s, 0.0), reverse=True)
        speaker_names = {spk: f"Speaker {idx + 1}" for idx, spk in enumerate(sorted_speakers)}

        labeled = []
        last_valid_id = sorted_speakers[0] if sorted_speakers else None

        for seg, spk_id in raw_assignments:
            assigned_id = spk_id
            if assigned_id not in valid_speakers:
                assigned_id = last_valid_id or sorted_speakers[0]
            else:
                last_valid_id = assigned_id

            name = speaker_names.get(assigned_id, "Speaker 1")
            labeled.append({**seg, "speaker": name})

        # 3. Consolidate consecutive segments from the same speaker
        merged = []
        for item in labeled:
            if not merged:
                merged.append(dict(item))
            else:
                last = merged[-1]
                if last["speaker"] == item["speaker"] and (item["start"] - last["end"]) < 3.0:
                    last["end"] = item["end"]
                    last["text"] = f"{last['text']} {item['text']}".strip()
                else:
                    merged.append(dict(item))

        return merged

    @staticmethod
    def _talk_time(segments: list[dict]) -> list[dict]:
        totals: dict[str, float] = {}
        for seg in segments:
            totals[seg["speaker"]] = totals.get(seg["speaker"], 0.0) + max(0.0, seg["end"] - seg["start"])
        grand = sum(totals.values()) or 1.0
        return [
            {"name": name, "talk_time": round(t, 1), "share": round(t / grand, 3)}
            for name, t in totals.items()
        ]
