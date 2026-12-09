"""Read questions aloud: Kokoro (local neural TTS via mlx-audio), falling back to macOS `say`.

Before speaking, text goes through a pronunciation pass that rewrites terms TTS engines
tend to get wrong (k8s, PostgreSQL, O(n log n), 200ms...). Add your own in talky.toml:

    [pronunciations]
    "Nguyen" = "Win"            # respelling: works with Kokoro and `say`
    "Tableau" = "/tæblˈO/"          # phonemes between slashes: Kokoro only, most precise
"""

from __future__ import annotations

import contextlib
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
            with _quiet_imports():
                from mlx_audio.tts import load
            _silence_libraries()
            with _quiet_imports():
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

    # ---- playback ----
    # Speech runs on a background thread, one sentence at a time, so the screen and menus stay usable
    # and stop() can cut it off between (or in the middle of) sentences.

    _thread: threading.Thread | None = None
    _stop_flag: threading.Event | None = None
    _proc: subprocess.Popen | None = None

    def speak(self, text: str) -> None:
        """Speak and wait until done. Ctrl-C stops it."""
        self.speak_async(text)
        try:
            while self._thread and self._thread.is_alive():
                self._thread.join(0.1)
        finally:
            self.stop()

    def speak_async(self, text: str) -> None:
        """Start speaking and return immediately."""
        self.stop()
        if not text.strip():
            return
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(text, self._stop_flag), daemon=True)
        self._thread.start()

    @property
    def speaking(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def stop(self) -> None:
        if not self._thread:
            return
        if self._stop_flag:
            self._stop_flag.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._thread.join(timeout=10)  # the speech thread checks the flag every ~0.1s
        self._thread = None

    def _run(self, text: str, stop: threading.Event) -> None:
        spoken = self.spoken_text(text)  # waits for the model to finish loading
        if stop.is_set():
            return
        if self._model is None:
            cmd = ["say"] + (["-v", self.cfg.say_voice] if self.cfg.say_voice else []) + [spoken]
            self._proc = subprocess.Popen(cmd)
            self._proc.wait()
            return
        import numpy as np
        import sounddevice as sd

        # One segment per sentence: the first sentence starts playing almost immediately.
        segmented = re.sub(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", "\n", spoken.strip())
        rate = self._model.sample_rate
        block = rate // 10  # 0.1 s: how quickly stop() takes effect
        with sd.OutputStream(samplerate=rate, channels=1, dtype="float32") as out:
            for result in self._model.generate(segmented, voice=self.cfg.tts_voice,
                                               speed=self.cfg.tts_speed, split_pattern=r"\n+"):
                audio = np.asarray(result.audio, dtype=np.float32).reshape(-1, 1)
                for i in range(0, len(audio), block):
                    if stop.is_set():
                        return
                    out.write(audio[i:i + block])


def _silence_libraries() -> None:
    """Mute mlx-audio/misaki chatter without touching sys.stdout.

    Speech runs on a background thread while the CLI keeps printing, so redirecting stdout (which is
    process-wide) would swallow menus. Instead, shadow `print` in just the modules that print, and
    raise the log level of the noisy logger.
    """
    import importlib

    def _noop(*_args, **_kwargs):
        return None

    for name in ("mlx_audio.tts.models.kokoro.kokoro", "mlx_audio.tts.models.kokoro.pipeline", "misaki.en"):
        try:
            importlib.import_module(name).print = _noop  # module global shadows the builtin
        except ImportError:
            pass
    logging.getLogger("phonemizer").setLevel(logging.ERROR)


@contextlib.contextmanager
def _quiet_imports():
    """Hide import-time warnings (torch deprecations). Only warnings: never redirects stdout."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
