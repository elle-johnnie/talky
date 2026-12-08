"""Load the candidate's own material: STAR stories and context files (job posts, notes)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Story:
    key: str  # file stem, e.g. "05-cdk-v2-migration"
    title: str
    hook: str
    best_for: str
    text: str

    def index_line(self) -> str:
        line = f"- [{self.key}] {self.title}"
        if self.hook:
            line += f" — {self.hook}"
        if self.best_for:
            line += f" (best for: {self.best_for})"
        return line


def _clean(md: str) -> str:
    md = re.sub(r"!\[\[.*?\]\]|!\[.*?\]\(.*?\)", "", md)  # image embeds
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)  # comments
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def _field(md: str, name: str) -> str:
    m = re.search(rf"\*\*{name}:\*\*\s*(.+)", md)
    return m.group(1).strip() if m else ""


def load_stories(directory: Path) -> list[Story]:
    if not directory.is_dir():
        return []
    stories = []
    for path in sorted(directory.glob("*.md")):
        text = _clean(path.read_text())
        title_m = re.search(r"^#\s+(.+)$", text, flags=re.M)
        title = re.sub(r"^\d+\.\s*", "", title_m.group(1)) if title_m else path.stem
        stories.append(Story(path.stem, title, _field(text, "Hook"), _field(text, "Best for"), text))
    return stories


def load_context(paths: list[str], limit_chars: int = 6000) -> str:
    """Concatenate context files, truncated so the prompt stays small."""
    parts = []
    for p in paths:
        path = Path(p).expanduser()
        if path.is_file():
            parts.append(f"### {path.name}\n{_clean(path.read_text())[:limit_chars]}")
    return "\n\n".join(parts)


# Words that Whisper often gets wrong but appear in the candidate's notes.
_TERM = re.compile(r"\b(?:[A-Z][a-zA-Z0-9]*[A-Z0-9][a-zA-Z0-9]*|[A-Z]{2,}[a-z]*s?)\b")


def vocabulary(stories: list[Story], context: str = "") -> list[str]:
    """Acronyms and CamelCase terms (SQS, DynamoDB, CDK...) to prime speech recognition."""
    counts: dict[str, int] = {}
    for t in _TERM.findall(" ".join(s.text for s in stories) + " " + context):
        if len(t) > 1 and t not in {"STAR", "S", "T", "A", "R", "I"}:
            counts[t] = counts.get(t, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda x: -x[1])]
