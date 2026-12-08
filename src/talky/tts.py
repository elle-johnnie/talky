"""Read questions aloud: Kokoro (local neural TTS via mlx-audio), falling back to macOS `say`.

Before speaking, text goes through a pronunciation pass that rewrites terms TTS engines
tend to get wrong (k8s, PostgreSQL, O(n log n), 200ms...). Add your own in talky.toml:

    [pronunciations]
    "Nguyen" = "Win"            # respelling: works with Kokoro and `say`
    "Tableau" = "/tæblˈO/"          # phonemes between slashes: Kokoro only, most precise
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
import subprocess
import threading
import warnings

from .config import Config

# Whole-word replacements, case-sensitive. Respellings, not phonemes, so `say` can use them too.
DEFAULT_PRONUNCIATIONS: dict[str, str] = {
    "SDE I": "S D E one",
    "SDE II": "S D E two",
    "SDE III": "S D E three",
    "k8s": "Kubernetes",
    "kubectl": "cube control",
    "PostgreSQL": "Postgres",
    "MySQL": "My S Q L",
    "SQLite": "S Q Lite",
    "EventBridge": "Event Bridge",
    "ElastiCache": "Elasti Cache",
    "Redis": "Reddiss",
    "nginx": "engine X",
    "OAuth": "Oh Auth",
    "JSON": "Jason",
    "YAML": "Yamel",
    "GUI": "gooey",
    "SaaS": "sass",
    "PaaS": "pass",
    "IaaS": "eye as",
    "regex": "rej ex",
    "e.g.": "for example",
    "i.e.": "that is",
    "vs.": "versus",
    "vs": "versus",
    "w/": "with",
    "w/o": "without",
}

_UNITS = {"ms": "milliseconds", "KB": "kilobytes", "MB": "megabytes", "GB": "gigabytes",
          "TB": "terabytes", "PB": "petabytes", "QPS": "queries per second", "RPS": "requests per second",
          "TPS": "transactions per second"}


def _big_o(m: re.Match) -> str:
    inner = m.group(1)
    inner = re.sub(r"\^2\b|²", " squared", inner)
    inner = re.sub(r"\^3\b|³", " cubed", inner)
    inner = re.sub(r"\^(\w+)", r" to the \1", inner)
    inner = inner.replace("*", " times ").replace("+", " plus ")
    return f"O of {re.sub(r'\s+', ' ', inner).strip()}"


def apply_pronunciations(text: str, extra: dict[str, str] | None = None, phonemes: bool = True) -> str:
    """Rewrite text for speech. phonemes=False drops /.../ entries (for engines that can't use them)."""
    text = re.sub(r"\bO\(([^()]+)\)", _big_o, text)
    units = "|".join(_UNITS)
    text = re.sub(rf"(\d)\s?({units})\b", lambda m: f"{m.group(1)} {_UNITS[m.group(2)]}", text)

    table = {**DEFAULT_PRONUNCIATIONS, **(extra or {})}
    for word in sorted(table, key=len, reverse=True):  # longest first: "SDE II" before "SDE I"
        spoken = table[word]
        if spoken.startswith("/") and spoken.endswith("/"):
            if not phonemes:
                continue
            spoken = f"[{word}]({spoken})"  # misaki's inline-phoneme syntax
        # word boundaries that also work for keys starting/ending in punctuation ("e.g.", "w/")
        pattern = rf"(?<![\w/]){re.escape(word)}(?![\w/])"
        text = re.sub(pattern, lambda _m, s=spoken: s, text)
    return text


class Speaker:
    """Loads Kokoro in the background so it's ready by the time the first question arrives."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None
        self._error: str | None = None
        self._ready = threading.Event()
        if cfg.tts_engine == "kokoro":
            threading.Thread(target=self._load, daemon=True).start()
        else:
            self._ready.set()

    def _load(self) -> None:
        try:
            with _quiet():
                from mlx_audio.tts import load

                model = load(self.cfg.tts_model)
                # Warm up: builds the English pipeline and compiles kernels.
                for _ in model.generate("Ready.", voice=self.cfg.tts_voice, speed=self.cfg.tts_speed):
                    pass
            self._model = model
        except Exception as e:  # noqa: BLE001 - any failure means fall back to `say`
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._ready.set()

    @property
    def engine(self) -> str:
        self._ready.wait()
        return "kokoro" if self._model is not None else "say"

    @property
    def error(self) -> str | None:
        self._ready.wait()
        return self._error

    def spoken_text(self, text: str) -> str:
        return apply_pronunciations(text, self.cfg.pronunciations, phonemes=self.engine == "kokoro")

    def speak(self, text: str) -> None:
        spoken = self.spoken_text(text)
        if self._model is None:
            cmd = ["say", spoken] if not self.cfg.say_voice else ["say", "-v", self.cfg.say_voice, spoken]
            subprocess.run(cmd, check=False)
            return
        import numpy as np
        import sounddevice as sd

        with _quiet():
            chunks = [np.asarray(r.audio) for r in self._model.generate(
                spoken, voice=self.cfg.tts_voice, speed=self.cfg.tts_speed)]
        if chunks:
            sd.play(np.concatenate(chunks), self._model.sample_rate)
            sd.wait()


@contextlib.contextmanager
def _quiet():
    """mlx-audio, misaki and phonemizer print progress and warnings; keep the CLI clean."""
    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            yield
        finally:
            logging.disable(previous)
