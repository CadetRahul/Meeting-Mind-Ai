"""Small helpers shared by several agents."""


def format_time(seconds: float) -> str:
    """72.4 -> '01:12'  (or '1:02:03' for long meetings)."""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def has_speakers(segments: list[dict]) -> bool:
    return any(seg.get("speaker") for seg in segments)


def build_labeled_transcript(segments: list[dict]) -> str:
    """'Speaker 1: text' lines, merging consecutive lines from the same speaker.
    Falls back to plain text lines when there are no speaker labels."""
    if not has_speakers(segments):
        return "\n".join(seg["text"] for seg in segments)

    lines, current_speaker, buffer = [], None, []
    for seg in segments:
        speaker = seg.get("speaker") or "Unknown"
        if speaker != current_speaker and buffer:
            lines.append(f"{current_speaker}: {' '.join(buffer)}")
            buffer = []
        current_speaker = speaker
        buffer.append(seg["text"])
    if buffer:
        lines.append(f"{current_speaker}: {' '.join(buffer)}")
    return "\n".join(lines)
