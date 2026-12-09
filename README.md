# talky

Practice SDE interview answers out loud, coached by a local LLM. Nothing leaves your Mac.

1. The coach asks a realistic question, picked to fit your STAR stories and the job you're targeting.
2. You answer out loud. Press Enter to stop (or hit the time cap).
3. Whisper large-v3 transcribes it. You can fix any misheard words before feedback.
4. The coach scores clarity, conciseness, structure, relevance and impact, quotes the weak spots,
   says what to cut and what's missing, comments on pace and fillers, and writes a tightened
   version in your own words using only facts from your answer or your story notes.
5. Retry and it compares against your last attempt, answer the follow-up it would ask, or move on.

Every attempt is saved under `sessions/<date>/` as audio, JSON and a readable markdown file.

## Setup (once)

```bash
brew install ollama && brew services start ollama
```

```bash
ollama pull qwen3:14b
```

```bash
uv sync
```

```bash
uv run talky check
```

`check` verifies Ollama, the model, your stories and the mic. The first time you record, macOS asks
whether your terminal app may use the microphone; allow it (System Settings → Privacy & Security →
Microphone if you missed the prompt).

## Use

```bash
uv run talky practice
```

Menus work with the arrow keys and Enter, or press an option's letter and then Enter.

| Option | What it does |
| --- | --- |
| `-c behavioral` | Category: `behavioral`, `technical`, `system-design`, `motivation`, `resume`. Mixed by default. |
| `-b`, `--beginner` | Build the answer before recording it (see below). |
| `-t`, `--timed` | Video-screen mode: 60 s prep countdown, then a 3 min hard cap. |
| `--context FILE` | Tailor questions to a job post or prep notes. Repeatable. |
| `-q "..."` | Practice one exact question. |
| `--speak` | Read questions and a short feedback debrief aloud with a local neural voice (see below). |

```bash
uv run talky practice -c behavioral --timed --context job-posting.md
```

```bash
uv run talky history
```

```bash
uv run talky transcribe some-recording.wav
```

## Beginner mode

```bash
uv run talky practice --beginner -c behavioral
```

For getting a story into shape before you say it out loud. After the question:

1. **Pick your story.** Choose one of your stories by number (the coach's suggestion is starred) or
   describe a different one. The coach says how well it fits the question, what to lead with, and
   offers a better story if there clearly is one.
2. **Jot your key points.** From memory, 3–5 rough bullets: the context, what you did, the result.
   Type `?` to peek at your notes if you're stuck.
3. **Shape it into a cue card.** The coach turns your bullets into a card: a one-sentence opening that
   answers the question, 3–5 short cues each with a natural spoken line, and a closing line. It keeps your
   words and the details you chose, won't invent facts, and asks you about anything important that's
   missing. Reply to answer its questions or request changes, edit the card yourself, or redo your bullets.

Then you record with the card on screen, and the feedback checks which points you covered and whether it
sounded natural rather than read out. Each retry can show less: the full card, only the cues, or nothing,
so you build up to telling the story from memory. The card is saved as `cue-card.md` in the session folder.

## Seek guidance

Stuck on a concept, unsure what a question is after, or can't find the words? Choose **Seek guidance**
from any menu in practice (story fit, cue card, after feedback), or type `??` while jotting bullets. Pick a
starter or ask your own question:

- What is the interviewer really looking for here?
- Explain a concept or tool (and how you might bring it up in this answer)
- How should I phrase something?
- Is my story strong enough? What's weakest?

The coach knows where you are: the question, your story and notes, your bullets, your cue card, and your
latest answer and feedback. So its advice is about your answer, not generic. Answers print as they're
written, you can ask follow-ups, and a blank line takes you back to where you were. Each exchange is saved
to `guidance.md` in the session folder.

You can also ask outside a practice round:

```bash
uv run talky ask "explain backpressure in message queues"
```

```bash
uv run talky ask
```

These save to `sessions/guidance/<date>.md`.

Answers come from your local model, which can be confidently wrong about technical details. It's told to
flag uncertainty and never to invent facts about your experience, but check anything you'd state as fact
in an interview against the official docs.

## Spoken questions and feedback

`--speak` reads each question aloud before you record. After feedback it also reads a short debrief: the
overall verdict, the most important fix, and what to practice next. The full feedback stays on screen. The
debrief plays in the background, so you can choose from the menu at any time, and any choice stops it. The
menu also offers **Hear the tightened answer**, which reads the coach's rewrite so you can hear how it sounds
at a natural pace. Speech always stops before recording starts. To keep spoken questions but skip the
debrief, set `speak_feedback = false`.

The voice is [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), a small
local text-to-speech model (about 330 MB, downloaded on first use). It loads in the background while
the coach writes the question and takes well under a second per question after that. If it can't load,
talky falls back to macOS `say`.

Before speaking, a pronunciation pass rewrites terms voices get wrong: `k8s` → Kubernetes,
`SDE II` → S D E two, `O(n log n)` → O of n log n, `200ms` → 200 milliseconds, `JSON` → Jason, and more
(see `DEFAULT_PRONUNCIATIONS` in `src/talky/tts.py`). Add your own under `[pronunciations]` in
`talky.toml`, as a respelling (`"Nguyen" = "Win"`) or as IPA phonemes between slashes for exact control
(`"Tableau" = "/tæblˈO/"`). Audition the result:

```bash
uv run talky say "How would you shard a PostgreSQL table behind a k8s service?"
```

It prints what was actually sent to the voice, then speaks it. Change the voice with `tts_voice` (for
example `am_michael` or `bf_emma`).

## Running sandboxed

`scripts/talky-sandboxed` runs talky inside the macOS kernel sandbox (`sandbox-exec`, the same
mechanism Chrome and Claude Code use). It takes the same arguments as `talky`:

```bash
scripts/talky-sandboxed practice --speak
```

The profile is `scripts/talky.sb`. Inside it, talky and all 100+ Python packages it depends on:

| Can | Can't |
| --- | --- |
| Talk to Ollama on `localhost:11434` | Reach the internet, look up DNS, or listen on a port |
| Read this project, the Python interpreter and the Hugging Face model cache | Read anything else in your home folder (`~/.ssh`, `~/Documents`, shell config, browser data…) |
| Write to `sessions/` and per-user temp folders | Write anywhere else, including the source code, `.venv`, `.git`, `~/Library/LaunchAgents` or shell config |
| Use the GPU, mic and speakers | Read `transcriptions/`, PDFs or `.git` in this project |

Models run at full speed because nothing is virtualized. A container wouldn't work as well here:
on macOS, containers run Linux in a VM with no access to the Apple GPU, so MLX and Ollama would fall
back to the CPU.

What it doesn't cover:

- **Installing.** `uv sync` and model downloads run outside the sandbox (the sandbox blocks downloads),
  so package install steps run unsandboxed. `uv.lock` pins exact versions and hashes.
- **Ollama** runs as its own Homebrew service, outside the sandbox. Code inside can still send
  requests to its local API, and Ollama itself can reach the internet (for example to pull a model).
- **Editing** (fixing a transcript or a cue card) happens in talky's built-in editor, inside
  the terminal, so it works the same in the sandbox.
- If you set `sessions_dir` or `context_files` to paths outside this project, add them to `talky.sb`.

## Editing text

Fixing a transcript or editing a cue card opens a small editor right in the terminal:

| Key | Does |
| --- | --- |
| Ctrl-S (or Esc then Enter) | Save |
| Ctrl-Q or Ctrl-C | Cancel, keep the original |
| ⌥← / ⌥→ (or Ctrl-←/→) | Move a word |
| ↑ / ↓ | Move a line |
| Home / End, Ctrl-A / Ctrl-E | Start / end of line |
| ⌥⌫ | Delete the word before the cursor |
| Mouse click | Put the cursor there |

A transcript is shown wrapped into short lines so ↑/↓ move a line at a time; it's saved back as one
paragraph. In Terminal.app, if ⌥←/→ don't move by word, turn on Settings → Profiles → Keyboard →
"Use Option as Meta key", or use Ctrl-←/→.

## Your material

- **Stories:** one markdown file per story in `star-stories/`. A `# Title`, a `**Hook:**` line and a
  `**Best for:**` line make question targeting better; the full file is given to the coach when you tell
  that story, so feedback and rewrites stay grounded in your real details.
- **Speech-recognition vocabulary:** acronyms and CamelCase terms from your stories (SQS, DynamoDB, CDK…)
  are fed to Whisper automatically so it spells them right.
- Personal files (stories, transcriptions, PDFs, sessions) are in `.gitignore`.

## Settings

Copy `talky.example.toml` to `talky.toml`. The main levers:

- `llm_model`: `qwen3:14b` is the default for a 24 GB Mac. Larger models give sharper feedback if you have the RAM.
- `think = false` roughly halves feedback time at some cost in quality.
- `whisper_model`: `whisper-large-v3-turbo` is several times faster with slightly lower accuracy.

Timings on an M5 Pro: transcription ~5–10 s for a 2-minute answer, a question ~30 s, feedback ~50–60 s.

## How it's built

| File | Role |
| --- | --- |
| `src/talky/cli.py` | Commands and the practice loop |
| `src/talky/audio.py` | Mic recording (Enter to stop, time cap), countdown, playback |
| `src/talky/stt.py` | mlx-whisper transcription, filler / pace / pause metrics |
| `src/talky/coach.py` | Prompts and JSON schemas for questions, story fit, cue cards and feedback (Ollama structured output) |
| `src/talky/beginner.py` | Beginner mode: story pick, bullet drafting, cue card refinement |
| `src/talky/guidance.py` | Seek guidance: context-aware side conversation with the coach |
| `src/talky/ui.py` | Arrow-key menus |
| `src/talky/tts.py` | Kokoro / `say` speech and the pronunciation pass |
| `src/talky/material.py` | Loads stories and context files, extracts vocabulary |
| `src/talky/store.py` | Saves sessions, history |
