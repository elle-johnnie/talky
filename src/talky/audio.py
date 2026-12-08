"""Microphone recording with an Enter-to-stop prompt and a hard time cap."""

from __future__ import annotations

import queue
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16_000  # what Whisper expects


def _enter_pressed(timeout: float) -> bool:
    """True if a line was entered on stdin within `timeout` seconds (consumes it)."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if ready:
        sys.stdin.readline()
        return True
    return False


def _fmt(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60}:{s % 60:02d}"


def countdown(seconds: int, label: str) -> None:
    """Show a countdown; Enter skips it."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        sys.stdout.write(f"\r  {label} {_fmt(left)} left  (Enter to start now) ")
        sys.stdout.flush()
        if _enter_pressed(0.25):
            break
    sys.stdout.write("\r" + " " * 70 + "\r")
    sys.stdout.flush()


def record(max_seconds: int) -> np.ndarray:
    """Record mono 16 kHz audio until Enter is pressed or max_seconds elapses."""
    chunks: queue.Queue[np.ndarray] = queue.Queue()
    level = [0.0]

    def callback(indata, frames, t, status):  # runs on the audio thread
        chunks.put(indata.copy())
        level[0] = float(np.sqrt(np.mean(indata**2)))

    start = time.monotonic()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= max_seconds:
                sys.stdout.write("\n  Time's up.\n")
                break
            bars = min(20, int(level[0] * 200))
            warn = "  ⚠ 30s left" if max_seconds - elapsed <= 30 else ""
            sys.stdout.write(
                f"\r  ● REC {_fmt(elapsed)} / {_fmt(max_seconds)}  "
                f"[{'█' * bars}{' ' * (20 - bars)}]  Enter to stop{warn}   "
            )
            sys.stdout.flush()
            if _enter_pressed(0.2):
                break
    sys.stdout.write("\n")
    parts = []
    while not chunks.empty():
        parts.append(chunks.get())
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts)[:, 0]


def is_silent(audio: np.ndarray) -> bool:
    return audio.size < SAMPLE_RATE or float(np.sqrt(np.mean(audio**2))) < 0.003


def save_wav(audio: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SAMPLE_RATE)


def load_audio(path: Path) -> np.ndarray:
    """Load an audio file as mono float32 at 16 kHz (wav/flac/ogg/mp3 via libsndfile)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:  # simple linear resample; fine for speech
        n = int(len(mono) * SAMPLE_RATE / sr)
        mono = np.interp(np.linspace(0, len(mono), n, endpoint=False), np.arange(len(mono)), mono)
    return mono.astype(np.float32)


def play(path: Path) -> None:
    subprocess.run(["afplay", str(path)], check=False)

