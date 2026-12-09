"""Settings, read from talky.toml in the current directory if present."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # Local LLM served by Ollama.
    llm_model: str = "qwen3:14b"
    ollama_host: str = "http://localhost:11434"
    think: bool = True  # let the model reason before answering: slower, better feedback
    num_ctx: int = 16384

    # Speech to text (mlx-whisper, runs on the Apple GPU).
    whisper_model: str = "mlx-community/whisper-large-v3-mlx"

    # Your material. Stories are markdown files; context files are job posts, notes, etc.
    stories_dir: str = "star-stories"
    context_files: list[str] = field(default_factory=list)

    # Where recordings, transcripts and feedback go.
    sessions_dir: str = "sessions"

    # Timing. answer_seconds is a hard cap on each recording.
    prep_seconds: int = 60
    answer_seconds: int = 180
    speak_questions: bool = False  # read questions aloud (same as --speak)
    speak_feedback: bool = True  # when speaking, also read a short feedback debrief

    # Text to speech. "kokoro" (local neural voice) or "say" (macOS built-in).
    tts_engine: str = "kokoro"
    tts_model: str = "mlx-community/Kokoro-82M-bf16"
    tts_voice: str = "af_heart"  # Kokoro voices: af_heart, af_bella, am_michael, bf_emma, bm_george...
    tts_speed: float = 1.0
    say_voice: str = ""  # voice for the `say` fallback; empty = system default
    # Extra pronunciations: "word" = "respelling" or "/phonemes/". See tts.py.
    pronunciations: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or Path("talky.toml")
        cfg = cls()
        if path.exists():
            data = tomllib.loads(path.read_text())
            known = {f.name for f in fields(cls)}
            unknown = set(data) - known
            if unknown:
                raise SystemExit(f"Unknown keys in {path}: {', '.join(sorted(unknown))}")
            for k, v in data.items():
                setattr(cfg, k, v)
        return cfg
