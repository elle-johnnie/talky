"""Speech to text with mlx-whisper, plus simple delivery metrics."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from .audio import SAMPLE_RATE

# Whisper tends to clean up disfluencies. Priming it with disfluent text makes it keep
# "um"/"uh" so filler counts are real; the vocabulary helps with technical terms.
_DISFLUENT_PRIMER = "Um, so, uh, I think, like, the main thing was, you know, the latency."

FILLERS = ["um", "uh", "erm", "like", "you know", "kind of", "sort of", "basically",
           "actually", "i mean", "right"]


@dataclass
class Transcript:
    text: str
    duration_s: float
    words: int
    wpm: float
    fillers: dict[str, int]
    long_pauses: int  # gaps of 2s+ between segments

    def metrics_line(self) -> str:
        top = ", ".join(f"{k} ×{v}" for k, v in sorted(self.fillers.items(), key=lambda x: -x[1]))
        return (f"{self.duration_s:.0f}s, {self.words} words, {self.wpm:.0f} wpm, "
                f"{self.long_pauses} long pauses, fillers: {top or 'none'}")

    def to_dict(self) -> dict:
        return asdict(self)


def count_fillers(text: str) -> dict[str, int]:
    lower = text.lower()
    out = {}
    for f in FILLERS:
        n = len(re.findall(rf"\b{re.escape(f)}\b", lower))
        if n:
            out[f] = n
    return out


def build_prompt(vocabulary: list[str]) -> str:
    vocab = ", ".join(vocabulary[:60])
    return f"{_DISFLUENT_PRIMER} Terms: {vocab}." if vocab else _DISFLUENT_PRIMER


def transcribe(audio: np.ndarray, model: str, vocabulary: list[str] | None = None) -> Transcript:
    import mlx_whisper  # slow import; keep it out of CLI startup

    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model,
        language="en",
        initial_prompt=build_prompt(vocabulary or []),
        condition_on_previous_text=False,  # reduces repetition loops on long answers
        verbose=None,
    )
    segments = result.get("segments", [])
    text = " ".join(s["text"].strip() for s in segments).strip() or result["text"].strip()
    return metrics_for(text, len(audio) / SAMPLE_RATE, segments)


def metrics_for(text: str, duration_s: float, segments: list[dict] | None = None) -> Transcript:
    words = len(text.split())
    pauses = 0
    for a, b in zip(segments or [], (segments or [])[1:]):
        if b["start"] - a["end"] >= 2.0:
            pauses += 1
    return Transcript(
        text=text,
        duration_s=duration_s,
        words=words,
        wpm=words / (duration_s / 60) if duration_s > 0 else 0.0,
        fillers=count_fillers(text),
        long_pauses=pauses,
    )
