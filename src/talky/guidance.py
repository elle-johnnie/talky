"""Seek guidance: a short side conversation with the coach, aware of where you are in practice."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich.console import Console

from .coach import Coach, CueCard, Feedback, Question
from .stt import Transcript
from .ui import choose

console = Console()


@dataclass
class GuidanceContext:
    """What the coach knows about the current moment. Filled in as practice progresses."""

    question: Question | None = None
    story: str = ""
    notes: str = ""
    draft: list[str] = field(default_factory=list)
    card: CueCard | None = None
    transcript: Transcript | None = None
    feedback: Feedback | None = None
    save_to: Path | None = None  # markdown file the Q&A is appended to

    def describe(self, story_index: str) -> str:
        parts = []
        if self.question:
            q = self.question
            parts.append(f"Interview question ({q.category}): {q.question}\nWhat it probes: {q.why_asked}")
        else:
            parts.append("Not answering a specific question right now; studying in general.")
        if self.story:
            parts.append(f"Story they chose: {self.story}")
        if self.notes:
            parts.append(f"Their notes on that story:\n{self.notes[:4000]}")
        if self.draft:
            parts.append("Their draft bullets:\n" + "\n".join(f"- {b}" for b in self.draft))
        if self.card:
            parts.append(f"Their current cue card:\n{self.card.render()}")
        if self.transcript:
            parts.append(f'Their latest spoken answer (speech-to-text):\n"""{self.transcript.text}"""')
        if self.feedback:
            f = self.feedback
            parts.append(f"Your latest feedback: {f.summary}\nScores: {f.scores.model_dump()}\n"
                         f"Practice next: {f.practice_next}")
        parts.append(f"All their prepared stories:\n{story_index}")
        return "\n\n".join(parts)


def _starters(ctx: GuidanceContext) -> list[tuple[str, str]]:
    opts = []
    if ctx.question:
        opts.append(("w", "What is the interviewer really looking for here?"))
    opts.append(("c", "Explain a concept or tool"))
    if ctx.question:
        opts.append(("p", "How should I phrase something?"))
    if ctx.story or ctx.card or ctx.transcript:
        opts.append(("s", "Is my story strong enough? What's weakest?"))
    opts += [("a", "Ask my own question"), ("b", "Back")]
    return opts


def _starter_question(key: str) -> str | None:
    if key == "w":
        return ("What is the interviewer really looking for with this question, and what would make an "
                "answer stand out?")
    if key == "s":
        return "Honestly, is my story strong enough for this question? What's the weakest part, and how do I fix it?"
    if key == "c":
        topic = console.input("  Which concept or tool? ").strip()
        return f"Explain {topic} simply. How might I bring it up in this answer?" if topic else None
    if key == "p":
        part = console.input("  What do you want to phrase better? ").strip()
        return f"How should I phrase this, out loud and naturally: {part}" if part else None
    if key == "a":
        return console.input("  Your question: ").strip() or None
    return None


_MD = [
    (re.compile(r"\*\*(.+?)\*\*"), r"\1"),           # **bold**
    (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"), r"\1"),  # *italic*
    (re.compile(r"(?<!`)`([^`]+)`(?!`)"), r"\1"),     # `code`
    (re.compile(r"^(\s*)[*+] "), r"\1- "),            # "* item" bullets
    (re.compile(r"^#{1,6}\s+"), ""),                  # headings
]


def plain(line: str) -> str:
    """Strip light markdown so answers read cleanly in a terminal."""
    for pattern, repl in _MD:
        line = pattern.sub(repl, line)
    return line


def _stream_answer(coach: Coach, ctx: GuidanceContext, history: list[dict]) -> str:
    context = ctx.describe("\n".join(s.index_line() for s in coach.stories) or "(none)")
    status = console.status("Thinking…")
    status.start()
    started = False
    pieces: list[str] = []
    buffer = ""

    def emit(line: str) -> None:
        sys.stdout.write("  " + plain(line).rstrip() + "\n")
        sys.stdout.flush()

    try:
        for piece in coach.stream_guidance(context, history):
            if not piece:
                continue
            if not started:
                status.stop()
                started = True
                sys.stdout.write("\n")
            pieces.append(piece)
            buffer += piece
            # print whole lines as they complete, so markdown can be cleaned up per line
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                emit(line)
        if buffer.strip():
            emit(buffer)
    finally:
        if not started:
            status.stop()
    sys.stdout.write("\n")
    return "".join(pieces).strip()


def _save(ctx: GuidanceContext, question: str, answer: str) -> None:
    if not ctx.save_to:
        return
    ctx.save_to.parent.mkdir(parents=True, exist_ok=True)
    new = not ctx.save_to.exists()
    with ctx.save_to.open("a") as f:
        if new:
            title = ctx.question.question if ctx.question else "Guidance"
            f.write(f"# {title}\n\n")
        f.write(f"**Q ({datetime.now():%H:%M}):** {question}\n\n{answer}\n\n")


def converse(coach: Coach, ctx: GuidanceContext, first: str) -> None:
    """Answer `first`, then keep taking follow-ups until a blank line."""
    history: list[dict] = []
    question = first
    while question:
        history.append({"role": "user", "content": question})
        answer = _stream_answer(coach, ctx, history)
        history.append({"role": "assistant", "content": answer})
        _save(ctx, question, answer)
        question = console.input("  [dim]Follow-up (blank line to go back):[/] ").strip()


def seek_guidance(coach: Coach, ctx: GuidanceContext) -> None:
    console.print("\n[bold cyan]Seek guidance[/] [dim]· answers come from your local model; "
                  "double-check technical details you'd state as fact[/]")
    key = choose("What would help?", _starters(ctx))
    if key == "b":
        return
    question = _starter_question(key)
    if question:
        converse(coach, ctx, question)
    console.print("[dim]  Back to practice.[/]")
