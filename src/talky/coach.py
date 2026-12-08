"""The interviewer/coach: generates questions and critiques spoken answers via Ollama."""

from __future__ import annotations

import random
import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field

from .config import Config
from .material import Story
from .stt import Transcript

Category = Literal["behavioral", "technical", "system-design", "motivation", "resume"]
CATEGORIES: list[str] = list(Category.__args__)  # type: ignore[attr-defined]


# ---------- schemas (Ollama constrains output to these) ----------

class Question(BaseModel):
    question: str = Field(description="The question exactly as the interviewer would say it.")
    category: Category
    why_asked: str = Field(description="One sentence: what the interviewer is really probing for.")
    good_answer_hits: list[str] = Field(description="3-5 things a strong answer covers.")
    suggested_story: str = Field(description="Key of the best-fitting story, without brackets, or empty string.")
    target_seconds: int = Field(description="Ideal spoken length in seconds: 60-120 for most, up to 180 for design.")


class Issue(BaseModel):
    quote: str = Field(description="Short verbatim excerpt from the transcript.")
    problem: str
    fix: str = Field(description="Concrete rewording or restructuring.")


class Scores(BaseModel):
    clarity: int = Field(ge=1, le=5)
    conciseness: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    impact: int = Field(ge=1, le=5, description="Concrete results, numbers, ownership.")


class Feedback(BaseModel):
    summary: str = Field(description="2-3 sentence overall verdict, direct and specific.")
    scores: Scores
    strengths: list[str]
    issues: list[Issue] = Field(description="The 2-5 most important problems, worst first.")
    cut: list[str] = Field(description="Short phrases or ideas (not the whole answer) that could be dropped.")
    missing: list[str] = Field(description="What a strong answer has that this one lacks.")
    delivery: str = Field(description="Comment on pace, fillers and pauses using the metrics.")
    tightened_answer: str = Field(
        description="A rewritten answer in the candidate's own voice and words, spoken-style, "
        "at the target length. Uses only facts from the transcript or the candidate's notes."
    )
    practice_next: str = Field(description="The single most valuable thing to change on the retry.")
    follow_up_question: str = Field(description="A probing follow-up a real interviewer would ask.")


# ---------- prompts ----------

QUESTION_SYSTEM = """You are a senior software engineer who interviews SDE candidates at large tech companies.
You ask realistic questions of the kind actually asked in SDE loops and recorded video screens.
Vary the questions: avoid anything in the "recently asked" list, and avoid generic textbook phrasing when a
more specific, realistic version exists. Ask one question only."""

FEEDBACK_SYSTEM = """You are a demanding but supportive interview coach for software engineers.
You are reviewing a SPOKEN answer that was transcribed by speech recognition.

Rules:
- Judge it as a listener would: spoken answers should be shorter and plainer than written ones.
- Focus on clarity and conciseness: a clear one-line answer up front, a logical order (STAR for behavioral),
  specific actions owned by the candidate ("I", not "we"), a concrete result, no rambling or repeated points.
- Quote the transcript verbatim when pointing at problems.
- The transcript may contain speech-recognition errors, especially for technical terms. Do not criticize
  wording that is plausibly a transcription error; mentally correct it.
- Never invent facts. The tightened answer may only use facts present in the transcript or in the
  candidate's notes provided. If a number would help but isn't known, write a placeholder like [X%].
- The tightened answer keeps the story the candidate told, unless it clearly doesn't answer the question
  and the notes of a better story are provided; then base it on those notes and say so in the summary.
- The tightened answer must be noticeably shorter or clearer than the original, never padded.
- Scores: 3 = acceptable in a real interview, 4 = strong, 5 = exceptional. Be calibrated, not generous.
- Pace guide: 130-160 wpm is comfortable; over 180 is rushed, under 110 drags."""


def _story_index(stories: list[Story]) -> str:
    return "\n".join(s.index_line() for s in stories) or "(none provided)"


class Coach:
    def __init__(self, cfg: Config, stories: list[Story], context: str):
        self.cfg = cfg
        self.stories = stories
        self.context = context
        self.client = ollama.Client(host=cfg.ollama_host)

    def _chat(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        resp = self.client.chat(
            model=self.cfg.llm_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=schema.model_json_schema(),
            think=self.cfg.think,
            options={"num_ctx": self.cfg.num_ctx, "temperature": 0.6},
        )
        return schema.model_validate_json(resp.message.content)

    def story(self, key: str) -> Story | None:
        key = key.strip().strip("[]").strip()
        if not key:
            return None
        return next((s for s in self.stories if s.key == key), None) or next(
            (s for s in self.stories if s.key.startswith(key) or key.startswith(s.key)), None)

    def story_told(self, text: str) -> Story | None:
        """The story whose notes share the most distinctive words with the answer."""
        words = {w for w in re.findall(r"[a-z0-9]{4,}", text.lower())}
        best, best_score = None, 0
        for s in self.stories:
            score = len(words & set(re.findall(r"[a-z0-9]{4,}", s.text.lower())))
            if score > best_score:
                best, best_score = s, score
        return best if best_score >= 8 else None

    def new_question(self, category: str | None, recent: list[str]) -> Question:
        cat = category or random.choice(CATEGORIES)
        user = f"""Ask one {cat} interview question for a software engineer (SDE II level).

Category guidance:
- behavioral: leadership principles style ("Tell me about a time..."), conflict, failure, ambiguity, ownership.
- technical: conceptual questions answered verbally (trade-offs, how something works, debugging approach).
- system-design: a scoped design prompt answerable verbally in about 3 minutes.
- motivation: why this company/role, career goals, why leaving.
- resume: a deep-dive question about one specific project in the candidate's stories below.

Candidate's prepared stories (key, hook, what they suit):
{_story_index(self.stories)}

Job / company context:
{self.context or "(none provided)"}

Recently asked (do not repeat or closely paraphrase):
{chr(10).join("- " + q for q in recent[-25:]) or "(none)"}

Prefer a question one of the stories would answer well, and set suggested_story to its key."""
        q = self._chat(QUESTION_SYSTEM, user, Question)
        assert isinstance(q, Question)
        story = self.story(q.suggested_story)
        q.suggested_story = story.key if story else ""
        q.target_seconds = max(45, min(180, q.target_seconds))
        return q

    def feedback(self, q: Question, t: Transcript, previous: list[tuple[Transcript, Feedback]]) -> Feedback:
        notes = ""
        told = self.story_told(t.text)
        if told:
            notes += f"Notes for the story the candidate appears to be telling [{told.key}]:\n{told.text}\n\n"
        expected = self.story(q.suggested_story)
        if expected and expected is not told:
            notes += f"Notes for the story that was expected to fit best [{expected.key}]:\n{expected.text}\n"
        history = ""
        if previous:
            last_t, last_f = previous[-1]
            history = f"""
This is attempt {len(previous) + 1}. Previous attempt's transcript:
\"\"\"{last_t.text}\"\"\"
Your previous advice was: {last_f.practice_next}
Previous scores: {last_f.scores.model_dump()}
Say explicitly in the summary what improved and what didn't."""

        user = f"""Question ({q.category}): {q.question}
What the interviewer is probing: {q.why_asked}
A strong answer covers: {"; ".join(q.good_answer_hits)}
Target length: about {q.target_seconds} seconds.

Delivery metrics (measured from the audio): {t.metrics_line()}

All of the candidate's stories (they may have chosen a different one, which is fine if it fits):
{_story_index(self.stories)}

{notes}
{history}

Transcript of the candidate's spoken answer:
\"\"\"{t.text}\"\"\""""
        f = self._chat(FEEDBACK_SYSTEM, user, Feedback)
        assert isinstance(f, Feedback)
        return f

    def follow_up(self, parent: Question, follow_up_text: str) -> Question:
        return Question(
            question=follow_up_text,
            category=parent.category,
            why_asked="Follow-up probing the previous answer.",
            good_answer_hits=["Direct answer in the first sentence", "Specific detail, not generalities"],
            suggested_story=parent.suggested_story,
            target_seconds=60,
        )
