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
