"""Beginner mode: build the answer before saying it.

Step 1: pick a story (the coach checks it fits the question).
Step 2: jot your key points from memory.
Step 3: refine them with the coach into a cue card: an opening line, 3-5 short cues, a closing line.
Then record with the card in view, and work towards answering without it.
"""

from __future__ import annotations

import re

from rich.console import Console
from rich.panel import Panel
from rich.markup import escape as esc

from .coach import Coach, CueCard, Question, TalkingPoint
from .material import Story
from .guidance import GuidanceContext, seek_guidance
from .store import QuestionLog
from .ui import choose, edit_text, pick

console = Console()

CARD_FORMAT = "Format: 'Open: …', '1. cue — what to say', 'Close: …'"

# How much of the card is visible while recording, from most help to least.
VIEWS = {
    "full": "the full card",
    "cues": "only the short cues",
    "none": "nothing (answered from memory)",
}


def _step(n: int, title: str) -> None:
    console.print(f"\n[bold cyan]Step {n} of 3 · {title}[/]")


def _find_story(coach: Coach, text: str) -> Story | None:
    text = text.strip()
    if text.isdigit() and 1 <= int(text) <= len(coach.stories):
        return coach.stories[int(text) - 1]
    if story := coach.story(text):
        return story
    lower = text.lower()
    return next((s for s in coach.stories if lower and lower in s.title.lower()), None)


def _pick_story(coach: Coach, q: Question, ctx: GuidanceContext) -> tuple[str, str]:
    """Returns (label, notes) for the chosen story. notes is empty for a story with no file."""
    _step(1, "Pick your story")
    other = "__other__"
    options = [(s.key, s.title + ("  ★ suggested" if s.key == q.suggested_story else ""))
               for s in coach.stories] + [(other, "Something else (describe it)")]
    while True:
        choice = pick("Which story will you tell?", options, default=q.suggested_story or None) \
            if coach.stories else other
        if choice == other:
            text = ""
            while not text:
                text = console.input("  Describe the story in a few words: ").strip()
            story = _find_story(coach, text)
        else:
            story = coach.story(choice)
            text = story.title if story else choice
        label = f"{story.title}: {story.hook}" if story and story.hook else (story.title if story else text)
        notes = story.text if story else ""
        with console.status("Checking how well it fits the question…"):
            fit = coach.assess_story(q, label, notes)
        color = {"strong": "green", "okay": "yellow", "weak": "red"}[fit.fits]
        body = f"{esc(fit.verdict)}\n\n[bold]Lead with:[/] {esc(fit.angle)}"
        better = coach.story(fit.better_story) if fit.better_story else None
        if better and story is not better:
            body += f"\n\n[bold]Possibly better:[/] {esc(better.title)}"
        console.print(Panel(body, title=f"[{color}]Fit: {fit.fits}[/]", border_style=color, expand=False))
        ctx.story, ctx.notes = label, notes

        if better and story is not better:
            options = [("k", "Keep my story"), ("b", f"Switch to {better.title}"),
                       ("o", "Pick another story"), ("g", "Seek guidance")]
            while (choice := choose("Go with this story?", options)) == "g":
                seek_guidance(coach, ctx)
            if choice == "b":
                return f"{better.title}: {better.hook}" if better.hook else better.title, better.text
        elif fit.fits == "weak":
            options = [("k", "Use it anyway"), ("o", "Pick another story"), ("g", "Seek guidance")]
            while (choice := choose("Go with this story?", options)) == "g":
                seek_guidance(coach, ctx)
        else:
            choice = "k"
        if choice != "o":
            return label, notes


def _draft_points(coach: Coach, notes: str, ctx: GuidanceContext) -> list[str]:
    _step(2, "Your key points")
    console.print("  From memory, jot 3-5 bullets: the context, what [bold]you[/] did, and the result.\n"
                  "  Fragments are fine. Blank line when done."
                  + ("  Type [bold]?[/] to peek at your notes," if notes else "")
                  + " [bold]??[/] to ask the coach.")
    points: list[str] = []
    while True:
        line = console.input("  • ").strip()
        if line == "??":
            ctx.draft = list(points)
            seek_guidance(coach, ctx)
            continue
        if line == "?" and notes:
            console.print(Panel(esc(notes), title="Your notes", border_style="dim"))
            continue
        if not line:
            if points:
                return points
            continue
        points.append(line.lstrip("-*• ").strip())


def show_card(card: CueCard, view: str = "full") -> None:
    if view == "none":
        console.print(Panel("[dim]No notes this time. You've got this.[/]", title="Cue card", expand=False))
        return
    if view == "cues":
        body = "\n".join(f"  {i}. [bold]{esc(p.cue)}[/]" for i, p in enumerate(card.points, 1))
    else:
        body = (f"[bold]Open:[/] {esc(card.opening_line)}\n\n"
                + "\n".join(f"  {i}. [bold]{esc(p.cue)}[/]  [dim]{esc(p.say)}[/]"
                            for i, p in enumerate(card.points, 1))
                + f"\n\n[bold]Close:[/] {esc(card.closing_line)}")
    console.print(Panel(body, title="Cue card", border_style="green", expand=False))


def parse_card(text: str) -> CueCard | None:
    """Parse a card edited by hand (the format CueCard.render writes)."""
    opening = closing = ""
    points: list[TalkingPoint] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := re.match(r"(?i)^open(?:ing)?\s*:\s*(.+)", line):
            opening = m.group(1).strip()
        elif m := re.match(r"(?i)^clos(?:e|ing)\s*:\s*(.+)", line):
            closing = m.group(1).strip()
        elif m := re.match(r"^(?:\d+[.)]|[-*•])\s*(.+)", line):
            body = m.group(1).strip()
            parts = re.split(r"\s+[—–-]\s+", body, maxsplit=1)
            cue, say = (parts[0], parts[1]) if len(parts) == 2 else (body, body)
            points.append(TalkingPoint(cue=cue.strip(), say=say.strip()))
    if not points:
        return None
    # model_construct: the 3-5 point limit steers the model; your own edits can have any number.
    return CueCard.model_construct(opening_line=opening, points=points, closing_line=closing,
                                   changes=[], gaps=[])


def _refine(coach: Coach, q: Question, label: str, notes: str, draft: list[str],
            ctx: GuidanceContext) -> CueCard | None:
    """Returns the final card, or None to start the bullets over."""
    _step(3, "Shape it into a cue card")
    with console.status("Shaping your points into a cue card…"):
        card = coach.refine_points(q, label, notes, draft)
    while True:
        show_card(card)
        if card.changes:
            console.print("  [dim]What I changed:[/]")
            for c in card.changes:
                console.print(f"  [dim]- {esc(c)}[/]")
        if card.gaps:
            console.print("  [yellow bold]Questions for you:[/]")
            for g in card.gaps:
                console.print(f"  [yellow]? {esc(g)}[/]")
        console.print()
        choice = choose("Cue card ready. What next?", [
            ("r", "Ready to record"),
            ("a", "Answer the questions / ask for changes" if card.gaps else "Ask for changes"),
            ("e", "Edit it myself"),
            ("s", "Redo my bullets"),
            ("g", "Seek guidance"),
        ])
        if choice == "g":
            ctx.card = card
            seek_guidance(coach, ctx)
            continue
        if choice == "r":
            return card
        if choice == "s":
            return None
        if choice == "a":
            reply = console.input("  Your reply: ").strip()
            if reply:
                with console.status("Revising…"):
                    card = coach.refine_points(q, label, notes, draft, previous=card, comment=reply)
        if choice == "e":
            edited = edit_text(card.render(), "Edit your card", hint=CARD_FORMAT)
            if edited is None:  # closed without saving changes
                continue
            parsed = parse_card(re.sub(r"(?m)^#.*$", "", edited))
            if parsed:
                card = parsed
            else:
                console.print("  [red]Couldn't read any points from that; kept the previous card.[/]")


def prepare(coach: Coach, q: Question, log: QuestionLog, ctx: GuidanceContext) -> CueCard:
    label, notes = _pick_story(coach, q, ctx)
    while True:
        draft = _draft_points(coach, notes, ctx)
        ctx.draft = draft
        card = _refine(coach, q, label, notes, draft, ctx)
        if card:
            ctx.card = card
            path = log.save_card(card, label)
            console.print(f"  [dim]saved {path}[/]")
            console.print("\n  Say it like you'd tell a colleague: glance at the cues, don't read the lines.")
            return card
