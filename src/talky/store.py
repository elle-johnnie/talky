"""Save each question's attempts to sessions/<date>/<time>-<slug>/."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .coach import CueCard, Feedback, Question
from .stt import Transcript


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50]


class QuestionLog:
    def __init__(self, root: Path, q: Question):
        now = datetime.now()
        self.dir = root / now.strftime("%Y-%m-%d") / f"{now:%H%M%S}-{_slug(q.question)}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q = q
        (self.dir / "question.json").write_text(q.model_dump_json(indent=2))

    def wav_path(self, attempt: int) -> Path:
        return self.dir / f"attempt-{attempt}.wav"

    def save_card(self, card: "CueCard", story: str) -> Path:
        (self.dir / "cue-card.json").write_text(json.dumps({"story": story, **card.model_dump()}, indent=2))
        path = self.dir / "cue-card.md"
        path.write_text(f"# {self.q.question}\n\nStory: {story}\n\n{card.render()}\n")
        return path

    def save(self, attempt: int, t: Transcript, f: Feedback) -> Path:
        data = {"transcript": t.to_dict(), "feedback": f.model_dump()}
        (self.dir / f"attempt-{attempt}.json").write_text(json.dumps(data, indent=2))
        md = self.dir / f"attempt-{attempt}.md"
        md.write_text(render_markdown(self.q, attempt, t, f))
        return md


def render_markdown(q: Question, attempt: int, t: Transcript, f: Feedback) -> str:
    s = f.scores
    lines = [
        f"# {q.question}",
        "",
        f"*{q.category}* · attempt {attempt} · {t.metrics_line()}",
        "",
        f"**Scores:** clarity {s.clarity} · conciseness {s.conciseness} · structure {s.structure} "
        f"· relevance {s.relevance} · impact {s.impact}",
        "",
        f.summary,
        "",
        "## Your answer",
        "",
        t.text,
        "",
        "## Strengths",
        *[f"- {x}" for x in f.strengths],
        "",
        "## Issues",
        *[f"- > {i.quote}\n  - {i.problem}\n  - **Fix:** {i.fix}" for i in f.issues],
        "",
        "## Cut",
        *[f"- {x}" for x in f.cut],
        "",
        "## Missing",
        *[f"- {x}" for x in f.missing],
        "",
        f"**Delivery:** {f.delivery}",
        "",
        "## Tightened answer",
        "",
        f.tightened_answer,
        "",
        f"**Practice next:** {f.practice_next}",
        "",
        f"**Likely follow-up:** {f.follow_up_question}",
        "",
    ]
    return "\n".join(lines)


def recent_questions(root: Path, limit: int = 50) -> list[str]:
    files = sorted(root.glob("*/*/question.json"), reverse=True)[:limit]
    out = []
    for p in files:
        try:
            out.append(json.loads(p.read_text())["question"])
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return out


def history(root: Path, limit: int = 20) -> list[tuple[str, str, dict | None]]:
    """(when, question, best scores) for the most recent questions."""
    rows = []
    for qp in sorted(root.glob("*/*/question.json"), reverse=True)[:limit]:
        q = json.loads(qp.read_text())["question"]
        best = None
        for ap in sorted(qp.parent.glob("attempt-*.json")):
            sc = json.loads(ap.read_text())["feedback"]["scores"]
            if best is None or sum(sc.values()) > sum(best.values()):
                best = sc
        when = f"{qp.parent.parent.name} {qp.parent.name[:2]}:{qp.parent.name[2:4]}"
        rows.append((when, q, best))
    return rows
