"""talky: practice SDE interview answers out loud with a local LLM coach."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.markup import escape as esc
from rich.prompt import Prompt
from rich.table import Table

from . import audio, beginner, store
from .coach import CATEGORIES, Coach, CueCard, Feedback, Question
from .guidance import GuidanceContext, converse, seek_guidance
from .config import Config
from .material import load_context, load_stories, vocabulary
from .stt import Transcript, metrics_for, transcribe
from .tts import Speaker
from .ui import choose, edit_text

app = typer.Typer(add_completion=False, no_args_is_help=False, help=__doc__)
console = Console()


def _setup(context: list[Path]) -> tuple[Config, Coach, list[str]]:
    cfg = Config.load()
    stories = load_stories(Path(cfg.stories_dir))
    ctx = load_context(cfg.context_files + [str(p) for p in context])
    coach = Coach(cfg, stories, ctx)
    return cfg, coach, vocabulary(stories, ctx)


def _show_question(q: Question, speaker: Speaker | None) -> None:
    console.print()
    console.print(Panel(f"[bold]{esc(q.question)}[/bold]", title=f"[cyan]{q.category}[/cyan]",
                        subtitle=f"aim for ~{q.target_seconds}s", expand=False))
    if speaker:
        speaker.speak(q.question)


def spoken_debrief(f: Feedback) -> str:
    """A short version of the feedback for listening: verdict, the top fix, what to practice."""
    parts = [f.summary.strip()]
    if f.issues:
        top = f.issues[0]
        parts.append(f"The main thing to fix: {top.problem.strip()} Try this: {top.fix.strip()}")
    parts.append(f"For next time: {f.practice_next.strip()}")
    return "\n".join(parts)


def _show_feedback(t: Transcript, f: Feedback, prev: Feedback | None) -> None:
    s = f.scores
    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    for name in ("clarity", "conciseness", "structure", "relevance", "impact"):
        table.add_column(name)
    def cell(name: str) -> str:
        v = getattr(s, name)
        if prev is None:
            return str(v)
        d = v - getattr(prev.scores, name)
        return f"{v} ({'+' if d > 0 else ''}{d})" if d else str(v)
    table.add_row(*[cell(n) for n in ("clarity", "conciseness", "structure", "relevance", "impact")])

    console.print(Panel(table, title="Scores (3 = acceptable, 4 = strong)", expand=False))
    console.print(f"\n{esc(f.summary)}\n")
    if f.strengths:
        console.print("[green bold]Strengths[/]")
        for x in f.strengths:
            console.print(f"  + {esc(x)}")
    if f.issues:
        console.print("\n[yellow bold]Fix these[/]")
        for i in f.issues:
            console.print(f'  • [italic]"{esc(i.quote)}"[/]\n    {esc(i.problem)}\n    [bold]→[/] {esc(i.fix)}')
    if f.cut:
        console.print("\n[red bold]Cut[/]")
        for x in f.cut:
            console.print(f"  - {esc(x)}")
    if f.missing:
        console.print("\n[magenta bold]Missing[/]")
        for x in f.missing:
            console.print(f"  ? {esc(x)}")
    console.print(f"\n[bold]Delivery:[/] {esc(f.delivery)}")
    console.print(Panel(esc(f.tightened_answer), title="Tightened answer (your words, trimmed)",
                        border_style="green"))
    console.print(f"[bold]Practice next:[/] {esc(f.practice_next)}")


def _capture(cfg: Config, log: store.QuestionLog, attempt: int, vocab: list[str],
             timed: bool, card: CueCard | None = None, view: str = "full") -> Transcript | None:
    if card:
        beginner.show_card(card, view)
    if timed:
        audio.countdown(cfg.prep_seconds, "Prep time:")
    else:
        Prompt.ask("  Press Enter to start recording", default="", show_default=False)
    rec = audio.record(cfg.answer_seconds)
    if audio.is_silent(rec):
        console.print("[red]  Didn't pick up any speech. Check the mic (and Terminal's microphone "
                      "permission in System Settings → Privacy & Security).[/]")
        return None
    wav = log.wav_path(attempt)
    audio.save_wav(rec, wav)
    with console.status(f"Transcribing {len(rec) / audio.SAMPLE_RATE:.0f}s of audio…"):
        t = transcribe(rec, cfg.whisper_model, vocab)
    console.print(Panel(esc(t.text) or "(empty)", title="What I heard", border_style="blue"))
    console.print(f"  [dim]{t.metrics_line()}[/]")

    choice = choose("Transcript look right?", [
        ("g", "Get feedback"),
        ("e", "Fix the transcript first"),
        ("r", "Re-record"),
    ])
    if choice == "r":
        return _capture(cfg, log, attempt, vocab, timed=False, card=card, view=view)
    if choice == "e":
        edited = edit_text(t.text, "Fix the transcript", reflow=True)
        if edited and edited.strip() != t.text:
            # keep timing metrics from the audio, recompute word-based ones
            t = metrics_for(edited.strip(), t.duration_s)
            t.long_pauses = 0
    return t


def _menu(options: list[tuple[str, str]], default: str, speaker: Speaker | None) -> str:
    """The after-feedback menu. Choosing anything stops speech that's still playing."""
    try:
        return choose("What next?", options, default)
    finally:
        if speaker:
            speaker.stop()


@app.command()
def practice(
    category: Optional[str] = typer.Option(None, "--category", "-c",
                                           help=f"One of: {', '.join(CATEGORIES)}. Default: mixed."),
    timed: bool = typer.Option(False, "--timed", "-t",
                               help="Video-screen mode: prep countdown, then a hard answer cap."),
    speak: Optional[bool] = typer.Option(None, "--speak/--no-speak",
                                         help="Read questions and a short feedback debrief aloud."),
    question: Optional[str] = typer.Option(None, "--question", "-q", help="Practice this exact question."),
    context: list[Path] = typer.Option([], "--context", help="Extra context file (job post, notes). Repeatable."),
    beginner_mode: bool = typer.Option(False, "--beginner", "-b",
                                       help="Build the answer first: pick a story, draft bullets, refine "
                                            "them into a cue card, then record."),
) -> None:
    """Get asked a question, answer out loud, get coached, retry."""
    if category and category not in CATEGORIES:
        raise typer.BadParameter(f"category must be one of {CATEGORIES}")
    cfg, coach, vocab = _setup(context)
    speak = cfg.speak_questions if speak is None else speak
    speaker = Speaker(cfg) if speak else None  # starts loading the voice model in the background
    root = Path(cfg.sessions_dir)
    console.print(f"[dim]LLM {cfg.llm_model} · STT {cfg.whisper_model.split('/')[-1]} · "
                  f"{len(coach.stories)} stories loaded · Ctrl-C to quit[/]")

    pending: Question | None = None
    is_follow_up = False
    if question:
        pending = Question(question=question, category=category or "behavioral",  # type: ignore[arg-type]
                           why_asked="User-supplied question.", good_answer_hits=[],
                           suggested_story="", target_seconds=120)
    try:
        while True:
            if pending is None:
                with console.status("Thinking of a question…"):
                    pending = coach.new_question(category, store.recent_questions(root))
            q, pending = pending, None
            log = store.QuestionLog(root, q)
            ctx = GuidanceContext(question=q, save_to=log.dir / "guidance.md")
            _show_question(q, speaker)

            # Beginner mode preps a cue card first (not for follow-ups, which are short).
            card = beginner.prepare(coach, q, log, ctx) if beginner_mode and not is_follow_up else None
            view = "full"
            is_follow_up = False

            attempts: list[tuple[Transcript, Feedback]] = []
            while True:
                t = _capture(cfg, log, len(attempts) + 1, vocab, timed, card, view)
                if t is None:
                    continue
                with console.status("Coaching (the model thinks first; this can take a minute)…"):
                    f = coach.feedback(q, t, attempts, card, beginner.VIEWS[view])
                _show_feedback(t, f, attempts[-1][1] if attempts else None)
                if speaker and cfg.speak_feedback:
                    speaker.speak_async(spoken_debrief(f))  # menus stay usable; any choice stops it
                path = log.save(len(attempts) + 1, t, f)
                attempts.append((t, f))
                ctx.transcript, ctx.feedback, ctx.card = t, f, card
                console.print(f"  [dim]saved {path}[/]")

                if card:
                    options = [
                        ("r", "Retry with the full card"),
                        ("c", "Retry with cues only"),
                        ("h", "Retry with no notes"),
                        ("k", "Edit the card"),
                    ]
                    default = {"full": "c", "cues": "h", "none": "h"}[view]  # nudge towards recall
                else:
                    options, default = [("r", "Retry")], "r"
                if speaker:
                    options.append(("t", "Hear the tightened answer"))
                options += [
                    ("p", "Play my recording"),
                    ("g", "Seek guidance"),
                    ("f", "Answer the follow-up question"),
                    ("n", "Next question"),
                    ("q", "Quit"),
                ]
                console.print()
                nxt = _menu(options, default, speaker)
                while nxt in ("p", "k", "g", "t"):
                    if nxt == "t":
                        assert speaker is not None
                        speaker.speak_async(f.tightened_answer)
                    elif nxt == "p":
                        audio.play(log.wav_path(len(attempts)))
                    elif nxt == "g":
                        seek_guidance(coach, ctx)
                    else:
                        assert card is not None
                        edited = edit_text(card.render(), "Edit your card", hint=beginner.CARD_FORMAT)
                        card = beginner.parse_card(edited or "") or card
                        log.save_card(card, "(edited)")
                        ctx.card = card
                    nxt = _menu(options, default, speaker)
                if nxt in ("r", "c", "h"):
                    if card:
                        view = {"r": "full", "c": "cues", "h": "none"}[nxt]
                    _show_question(q, None)
                    continue
                if nxt == "f":
                    pending = coach.follow_up(q, f.follow_up_question)
                    is_follow_up = True
                if nxt == "q":
                    raise KeyboardInterrupt
                break
    except KeyboardInterrupt:
        if speaker:
            speaker.stop()
        console.print("\n[dim]Done. Sessions are in[/] " + str(root))


@app.command()
def ask(
    question: Optional[str] = typer.Argument(None, help="Your question. Leave out to pick a starter."),
    context: list[Path] = typer.Option([], "--context", help="Extra context file (job post, notes). Repeatable."),
) -> None:
    """Ask the coach anything: a concept, a tool, how to phrase something, which story to use."""
    cfg, coach, _ = _setup(context)
    from datetime import date
    ctx = GuidanceContext(save_to=Path(cfg.sessions_dir) / "guidance" / f"{date.today()}.md")
    try:
        if question:
            converse(coach, ctx, question)
        else:
            seek_guidance(coach, ctx)
    except KeyboardInterrupt:
        pass
    if ctx.save_to and ctx.save_to.exists():
        console.print(f"[dim]Saved to {ctx.save_to}[/]")


@app.command("transcribe")
def transcribe_file(path: Path) -> None:
    """Transcribe an audio file (useful for checking speech-to-text accuracy)."""
    cfg, coach, vocab = _setup([])
    with console.status("Transcribing…"):
        t = transcribe(audio.load_audio(path), cfg.whisper_model, vocab)
    console.print(t.text)
    console.print(f"[dim]{t.metrics_line()}[/]")


@app.command("say")
def say(text: str, engine: Optional[str] = typer.Option(None, help="kokoro or say")) -> None:
    """Speak some text the way questions are spoken, to audition voices and pronunciations."""
    cfg = Config.load()
    if engine:
        cfg.tts_engine = engine
    speaker = Speaker(cfg)
    with console.status("Loading voice…"):
        used = speaker.engine
    if speaker.error:
        console.print(f"[yellow]Kokoro unavailable ({speaker.error}); using say[/]")
    spoken = speaker.spoken_text(text)
    if spoken != text:
        console.print(f"[dim]spoken as:[/] {spoken}")
    console.print(f"[dim]{used}{' · ' + cfg.tts_voice if used == 'kokoro' else ''}[/]")
    speaker.speak(text)


@app.command("history")
def show_history(limit: int = 20) -> None:
    """List recent questions and your best scores on each."""
    cfg = Config.load()
    table = Table("when", "question", "best (cl/co/st/re/im)")
    for when, q, best in store.history(Path(cfg.sessions_dir), limit):
        table.add_row(when, q, "/".join(str(v) for v in best.values()) if best else "-")
    console.print(table)


@app.command()
def check() -> None:
    """Check the mic, Ollama, the model, and your stories."""
    cfg, coach, vocab = _setup([])
    ok = True
    try:
        names = [m.model for m in coach.client.list().models]
        if cfg.llm_model in names:
            console.print(f"[green]✓[/] Ollama is running and has {cfg.llm_model}")
        else:
            ok = False
            console.print(f"[red]✗[/] Ollama is running but lacks {cfg.llm_model}: ollama pull {cfg.llm_model}")
    except Exception as e:  # noqa: BLE001
        ok = False
        console.print(f"[red]✗[/] Can't reach Ollama at {cfg.ollama_host} ({e}). Try: brew services start ollama")
    console.print(f"[green]✓[/] {len(coach.stories)} stories in {cfg.stories_dir}/, "
                  f"{len(vocab)} vocabulary terms for speech recognition")
    if cfg.tts_engine == "kokoro":
        speaker = Speaker(cfg)
        with console.status("Loading Kokoro voice…"):
            engine = speaker.engine
        if engine == "kokoro":
            console.print(f"[green]✓[/] Kokoro voice {cfg.tts_voice} loaded (try: talky say \"hello\")")
        else:
            console.print(f"[yellow]![/] Kokoro failed to load, questions will use say: {speaker.error}")
    console.print("  Say something for 3 seconds…")
    import numpy as np
    import sounddevice as sd
    rec = sd.rec(3 * audio.SAMPLE_RATE, samplerate=audio.SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    rms = float(np.sqrt(np.mean(rec**2)))
    if audio.is_silent(rec[:, 0]):
        ok = False
        console.print(f"[red]✗[/] Mic level very low ({rms:.4f}). Grant your terminal microphone access.")
    else:
        console.print(f"[green]✓[/] Mic works (level {rms:.3f}). Transcribing…")
        console.print(f"  heard: {transcribe(rec[:, 0], cfg.whisper_model, vocab).text!r}")
    raise typer.Exit(0 if ok else 1)


def main() -> None:
    app()
