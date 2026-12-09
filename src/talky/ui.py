"""Menus: arrow keys + Enter, or a letter shortcut. Plain typed input when not on a terminal."""

from __future__ import annotations

import sys
from typing import Sequence

from rich.console import Console
from rich.markup import escape

console = Console()

Option = tuple[str, str]  # (key, label); key is a single character


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose(message: str, options: Sequence[Option], default: str | None = None) -> str:
    """Show a menu and return the chosen option's key. Ctrl-C raises KeyboardInterrupt."""
    default = default or options[0][0]
    if _interactive():
        import questionary

        choices = [questionary.Choice(title=label, value=key, shortcut_key=key) for key, label in options]
        answer = questionary.select(
            message,
            choices=choices,
            default=next(c for c in choices if c.value == default),
            qmark="",
            use_shortcuts=True,
            use_jk_keys=False,  # j/k would clash with letter shortcuts
            instruction="(↑/↓ or a letter, then Enter)",
        ).ask()
        if answer is None:  # Ctrl-C inside the menu
            raise KeyboardInterrupt
        return answer

    # Not a terminal (piped input, tests): list the options and read a key; empty means the default.
    console.print(f"  {escape(message)}")
    for key, label in options:
        mark = " (default)" if key == default else ""
        console.print(f"    {escape(key)}) {escape(label)}{mark}")
    keys = {k for k, _ in options}
    while True:
        answer = console.input("  > ").strip().lower()
        if not answer:
            return default
        if answer in keys:
            return answer
        console.print(f"  [red]Choose one of: {', '.join(sorted(keys))}[/]")


def pick(message: str, options: Sequence[tuple[str, str]], default: str | None = None) -> str:
    """A longer list without letter shortcuts (e.g. your stories). options: (value, label)."""
    if _interactive():
        import questionary

        choices = [questionary.Choice(title=label, value=value) for value, label in options]
        answer = questionary.select(
            message,
            choices=choices,
            default=next((c for c in choices if c.value == default), None),
            qmark="",
            instruction="(↑/↓ then Enter, or type to filter)",
            use_search_filter=True,
            use_jk_keys=False,
        ).ask()
        if answer is None:
            raise KeyboardInterrupt
        return answer

    console.print(f"  {escape(message)}")
    for i, (_, label) in enumerate(options, 1):
        console.print(f"    {i:>2}) {escape(label)}")
    while True:
        answer = console.input("  > ").strip()
        if not answer and default is not None:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        console.print(f"  [red]Enter a number from 1 to {len(options)}[/]")


EDIT_KEYS = (
    " Ctrl-S save · Ctrl-Q cancel · ⌥←/→ word · ↑/↓ line · Home/End or Ctrl-A/E line start/end"
    " · ⌥⌫ delete word · click to place the cursor "
)


def edit_text(text: str, title: str = "Edit", hint: str = "", reflow: bool = False) -> str | None:
    """Edit text right in the terminal. Returns the new text, or None if cancelled or unchanged.

    reflow: the text is one long paragraph (a transcript). It's wrapped into short lines so ↑/↓
    move a line at a time, then joined back into a single paragraph when you save.
    """
    if not _interactive():
        import click

        return click.edit(text)

    import shutil
    import textwrap

    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys

    original = text
    if reflow:
        width = max(40, min(100, shutil.get_terminal_size().columns - 6))
        text = textwrap.fill(" ".join(text.split()), width=width)

    kb = KeyBindings()

    @kb.add("c-s")
    @kb.add("escape", "enter")
    def _save(event) -> None:
        event.app.exit(result=event.app.current_buffer.text)

    @kb.add("c-q")
    @kb.add("c-c")
    def _cancel(event) -> None:
        event.app.exit(result=None)

    # Option/Alt+arrows (iTerm, VS Code, Ghostty send these) and Ctrl+arrows move by word.
    # Terminal.app sends Esc-b / Esc-f, which the built-in Emacs keys already handle.
    @kb.add("escape", "left")
    @kb.add(Keys.ControlLeft)
    def _word_left(event) -> None:
        buf = event.current_buffer
        buf.cursor_position += buf.document.find_previous_word_beginning() or 0

    @kb.add("escape", "right")
    @kb.add(Keys.ControlRight)
    def _word_right(event) -> None:
        buf = event.current_buffer
        buf.cursor_position += buf.document.find_next_word_ending() or 0

    @kb.add("home")
    def _home(event) -> None:
        buf = event.current_buffer
        buf.cursor_position += buf.document.get_start_of_line_position()

    @kb.add("end")
    def _end(event) -> None:
        buf = event.current_buffer
        buf.cursor_position += buf.document.get_end_of_line_position()

    console.print(f"  [bold]{escape(title)}[/]" + (f"  [dim]{escape(hint)}[/]" if hint else ""))
    session: PromptSession = PromptSession(
        multiline=True,
        key_bindings=kb,
        mouse_support=True,
        wrap_lines=True,
        prompt_continuation=lambda width, line, wrap: " " * width,
        bottom_toolbar=HTML(f"<b>{EDIT_KEYS}</b>"),
    )
    result = session.prompt("  ", default=text)

    if result is None:
        console.print("  [dim]Cancelled, nothing changed.[/]")
        return None
    if reflow:
        result = " ".join(result.split())
    if result.strip() == original.strip():
        return None
    return result
