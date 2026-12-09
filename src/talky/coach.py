"""The interviewer/coach: generates questions and critiques spoken answers via Ollama."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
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
    issues: list[Issue] = Field(description="Up to 4 problems that would matter to an interviewer, worst first. "
                                "Fewer (even one) for a strong answer.")
    cut: list[str] = Field(description="Short verbatim phrases that could be dropped (filler, repeats, "
                           "tangents), quoted from the transcript, never commentary. Empty if nothing "
                           "needs cutting.")
    missing: list[str] = Field(description="What a strong answer has that this one lacks.")
    delivery: str = Field(description="Comment on pace, fillers and pauses using the metrics.")
    tightened_answer: str = Field(
        description="The candidate's answer on a good day: their story, their words and voice, natural "
        "spoken sentences with transitions, filler and repeats removed. Uses only facts from the "
        "transcript or the candidate's notes."
    )
    practice_next: str = Field(description="The single most valuable thing to change on the retry.")
    follow_up_question: str = Field(description="A probing follow-up a real interviewer would ask.")


class StoryFit(BaseModel):
    fits: Literal["strong", "okay", "weak"]
    verdict: str = Field(description="At most 2 short sentences: why it does or doesn't answer the question.")
    angle: str = Field(description="One sentence: which part of the story to lead with for THIS question.")
    better_story: str = Field(description="Key of a clearly better story from the list, or empty string.")


class TalkingPoint(BaseModel):
    cue: str = Field(description="2-5 word memory cue, in the candidate's words. Glanceable.")
    say: str = Field(description="One short spoken sentence, at most 20 words, first person, contractions OK.")


class CueCard(BaseModel):
    opening_line: str = Field(description="One sentence, at most 20 words, that answers the question directly.")
    points: list[TalkingPoint] = Field(min_length=3, max_length=5,
                                       description="3-5 points in STAR order (situation, task, actions, result).")
    closing_line: str = Field(description="One sentence: the result and/or what you learned.")
    changes: list[str] = Field(description="Short notes on what you changed from the candidate's draft and why.")
    gaps: list[str] = Field(description="Questions for the candidate about missing facts (e.g. the measured "
                                        "result). Empty if nothing important is missing.")

    def render(self) -> str:
        lines = [f"Open: {self.opening_line}", ""]
        lines += [f"{i}. {p.cue} — {p.say}" for i, p in enumerate(self.points, 1)]
        lines += ["", f"Close: {self.closing_line}"]
        return "\n".join(lines)

    def cues_only(self) -> str:
        return "  ·  ".join(p.cue for p in self.points)


# ---------- prompts ----------

QUESTION_SYSTEM = """You are a senior software engineer who interviews SDE candidates at large tech companies.
You ask realistic questions of the kind actually asked in SDE loops and recorded video screens.
Vary the questions: avoid anything in the "recently asked" list, and avoid generic textbook phrasing when a
more specific, realistic version exists. Ask one question only."""

FEEDBACK_SYSTEM = """You are a supportive, honest interview coach for software engineers.
You are reviewing a SPOKEN answer that was transcribed by speech recognition.

The goal is an answer that is clear and sounds like a real person: a confident engineer explaining
something they did to a colleague. Not a press release, not a résumé bullet, not a summary.

What to keep (this is what makes an answer sound human and shows how the candidate thinks):
- Their own phrasing and personality. Their voice matters more than the shortest possible wording.
- Connective tissue that makes it easy to follow out loud: "so", "that's when", "it turned out",
  "I ended up", "the tricky part was".
- Their reasoning: what they noticed, what they suspected, why they chose a fix. Interviewers are
  probing for judgment, and "I noticed X, so I checked Y" shows it; "Analyzed X; did Y" hides it.
- A short reflective close ("that taught me…") when it's genuine.

What to cut: filler ("um", "like", "you know"), false starts, saying the same thing twice, tangents,
backstory the question didn't ask for, and anything that buries the main point.

Length:
- Compare the measured duration with the target length. If the answer is at or under the target and
  doesn't repeat itself, length is NOT a problem: don't ask for it to be shorter, and score conciseness
  4 or 5. Only push for cuts when it runs well over the target or circles back on itself.
- When it does need shortening, cut whole sentences, repeats and detours. Don't compress the sentences
  that remain: dropping articles, verbs and transitions ("Logs blamed S3 writes; found OOM errors") is not
  tighter, it's harder to listen to. Never trade naturalness for brevity.

Rules:
- Quote the transcript verbatim when pointing at problems.
- Only raise issues that would actually matter to an interviewer. If the answer is strong, say so and
  list fewer issues; don't invent nitpicks to fill the list.
- The transcript may contain speech-recognition errors, especially for technical terms. Do not criticize
  wording that is plausibly a transcription error; mentally correct it.
- Never invent facts. The tightened answer may only use facts present in the transcript or in the
  candidate's notes provided. If a number would help but isn't known, write a placeholder like [X%].
- The tightened answer keeps the story the candidate told, unless it clearly doesn't answer the question
  and the notes of a better story are provided; then base it on those notes and say so in the summary.
- The tightened answer is the candidate's answer on a good day: the same story in their words, with the
  filler, repetition and stumbles removed, the main point up front, and the fixes you suggested applied.
  It must sound natural read aloud: full sentences, contractions, "I", transitions. It's about as long as
  their answer when that was within the target; shorter only by what you actually cut.
- Clear structure still matters: a direct answer up front, a logical order (STAR for behavioral),
  actions the candidate owned ("I", not "we"), a concrete result.
- Scores: 3 = acceptable in a real interview, 4 = strong, 5 = exceptional (rare: nothing you'd change).
  Be calibrated: not generous, and not harsh on an answer that already works.
- Pace guide: 130-160 wpm is comfortable; over 180 is rushed, under 110 drags."""


PREP_SYSTEM = """You are an interview coach helping a software engineer PREPARE an answer before saying it out loud.
The goal is a story that is complete, well structured, sounds natural when spoken, and is easy to recall
under pressure.

Rules:
- The candidate's draft is the source. Keep their words, their choice of details, and their order unless
  the order breaks STAR. Improve it; don't replace it with their notes.
- Their notes are only for checking facts and filling a gap they left (like the exact result). Don't pull
  in extra details they didn't choose; fewer details make a story easier to remember.
- 3 to 5 points, never more. Merge rather than add. Each "say" line is at most 20 words.
- Cues are tiny memory hooks (2-5 words) a person can glance at, not sentences.
- The "say" lines are how a relaxed, confident engineer would actually talk: short, plain, first person ("I"),
  contractions are fine, no buzzword stacking, no corporate filler. Full sentences, not telegraphic
  fragments. Keep a bit of their reasoning ("so I checked…", "turned out…"); it's what makes the story
  sound lived rather than summarized, and it's easier to recall.
- STAR order: one point of situation/context, at most one of task, 1-3 of action (the core), one of result.
- The opening line answers the question in one breath, before any backstory.
- Never invent facts, numbers, names or outcomes, and never derive new numbers (no turning "2 weeks
  instead of 3-4" into a percentage). Use only what the candidate wrote or what is in their notes. If
  something important is missing (usually the result), write [?] in its place and ask about it in gaps.
- gaps are only for facts that would clearly strengthen the answer. Don't ask about nice-to-haves.

Example of the style (a different story):
Draft: "db slow at peak" / "added read replicas + cache" / "p95 2s to 300ms"
Card:
  Open: I fixed our evening checkout slowdowns by taking read traffic off the main database.
  1. Peak-hour slowdowns: Every evening checkout crawled, about two seconds at p95.
  2. Reads were the problem: I found most load was reads hitting the primary.
  3. Replicas plus cache: I added read replicas and cached the hot product lookups.
  4. 2s to 300ms: p95 dropped from two seconds to about 300 milliseconds.
  Close: It taught me to profile first; the fix was simpler than the rewrite we'd planned."""


GUIDE_SYSTEM = """You are a friendly senior software engineer mentoring a candidate who is preparing for SDE
interviews. They are mid-practice and have paused to ask you something.

How to answer:
- Short and plain: usually under 150 words unless they ask for more. Lead with the direct answer.
- This is a terminal: plain text only. Simple "- " bullets are fine; no headings, bold, tables or code fences
  unless they ask for code.
- Explaining a concept or tool: a one-line definition, how it works in a sentence or two, when you'd use it
  or the main trade-off, then one sentence they could actually say in an interview, ideally tied to their
  story if it fits.
- Phrasing help: give one or two natural spoken versions, not essays.
- Ground advice in their situation below (question, story, notes, draft, feedback) when relevant.
- Be honest about uncertainty. If you're not sure about a technical detail (especially version-specific
  behavior of a tool), say so and suggest checking the official docs.
- Never invent facts about the candidate's own experience. Example sentences they could say may only use
  facts from their notes, draft, card or transcript; don't add outcomes or benefits they never mentioned.
  If advice depends on something you don't know (a number, what they did), ask them."""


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
        # a complete STAR story takes about a minute even when tight; shorter targets force clipped answers
        q.target_seconds = max(60 if q.category == "behavioral" else 45, min(180, q.target_seconds))
        return q

    def feedback(self, q: Question, t: Transcript, previous: list[tuple[Transcript, Feedback]],
                 card: CueCard | None = None, card_view: str = "the full card") -> Feedback:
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
        prepared = ""
        if card:
            prepared = f"""
The candidate is in beginner mode. They prepared this cue card; while answering they could see {card_view}:
{card.render()}
Check which points they covered, in what order, and whether it sounded natural rather than read out.
Name any missed points in "missing". Keep it encouraging: lead with what worked, and keep issues to the
2-3 that matter most. The tightened answer should follow the card's structure."""

        user = f"""Question ({q.category}): {q.question}
What the interviewer is probing: {q.why_asked}
A strong answer covers: {"; ".join(q.good_answer_hits)}
Target length: about {q.target_seconds} seconds.

Delivery metrics (measured from the audio): {t.metrics_line()}

All of the candidate's stories (they may have chosen a different one, which is fine if it fits):
{_story_index(self.stories)}

{notes}
{history}
{prepared}

Transcript of the candidate's spoken answer:
\"\"\"{t.text}\"\"\""""
        f = self._chat(FEEDBACK_SYSTEM, user, Feedback)
        assert isinstance(f, Feedback)
        return f

    def assess_story(self, q: Question, choice: str, notes: str) -> StoryFit:
        user = f"""Interview question ({q.category}): {q.question}
What the interviewer is probing: {q.why_asked}

The candidate plans to answer with this story: {choice}
{f"Their notes on it:{chr(10)}{notes}" if notes else "(No notes on file; that's all they wrote.)"}

All of their prepared stories:
{_story_index(self.stories)}

Does this story answer the question well? Be honest but practical: "okay" means usable with the right angle.
Only name a better_story if it is clearly a better fit."""
        fit = self._chat(PREP_SYSTEM, user, StoryFit)
        assert isinstance(fit, StoryFit)
        better = self.story(fit.better_story)
        fit.better_story = better.key if better else ""
        return fit

    def refine_points(self, q: Question, choice: str, notes: str, draft: list[str],
                      previous: CueCard | None = None, comment: str = "") -> CueCard:
        user = f"""Interview question ({q.category}): {q.question}
What the interviewer is probing: {q.why_asked}
A strong answer covers: {"; ".join(q.good_answer_hits) or "(not specified)"}
Target spoken length: about {q.target_seconds} seconds.

Story: {choice}
{f"Candidate's notes on this story (facts you may use):{chr(10)}{notes}" if notes else ""}

The candidate's own draft bullet points:
{chr(10).join("- " + b for b in draft)}
"""
        if previous:
            user += f"""
Your previous cue card:
{previous.render()}

THE CANDIDATE REPLIED: "{comment}"
Apply this first: if they asked for a change, make it; if they gave you a missing fact, put it on the card
(replacing the matching [?]) and drop that gap. List each change you made in "changes"."""
        else:
            user += "\nTurn this draft into a cue card."
        card = self._chat(PREP_SYSTEM, user, CueCard)
        assert isinstance(card, CueCard)
        return card

    def stream_guidance(self, context: str, history: list[dict]) -> Iterator[str]:
        """Stream an answer to the last user message in history. Yields "" while the model is still
        thinking (so the caller can show a spinner), then pieces of the answer."""
        system = GUIDE_SYSTEM + "\n\nWhere the candidate is right now:\n" + context
        stream = self.client.chat(
            model=self.cfg.llm_model,
            messages=[{"role": "system", "content": system}, *history],
            stream=True,
            think=self.cfg.think,
            options={"num_ctx": self.cfg.num_ctx, "temperature": 0.5},
        )
        for chunk in stream:
            if chunk.message.content:
                yield chunk.message.content
            elif chunk.message.thinking:
                yield ""

    def follow_up(self, parent: Question, follow_up_text: str) -> Question:
        return Question(
            question=follow_up_text,
            category=parent.category,
            why_asked="Follow-up probing the previous answer.",
            good_answer_hits=["Direct answer in the first sentence", "Specific detail, not generalities"],
            suggested_story=parent.suggested_story,
            target_seconds=60,
        )
