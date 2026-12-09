import io

from talky import ui

OPTS = [("r", "Ready to record"), ("a", "Ask for changes"), ("e", "Edit it myself")]


def run(monkeypatch, typed, fn):
    monkeypatch.setattr(ui, "_interactive", lambda: False)
    answers = iter(typed)
    monkeypatch.setattr(ui.console, "input", lambda prompt="": next(answers))
    out = io.StringIO()
    monkeypatch.setattr(ui.console, "file", out)
    return fn(), out.getvalue()


def test_choose_lists_keys_and_returns_choice(monkeypatch):
    result, shown = run(monkeypatch, ["e"], lambda: ui.choose("Next?", OPTS))
    assert result == "e"
    for key, label in OPTS:  # keys must be visible, not eaten as markup
        assert f"{key}) {label}" in shown


def test_choose_empty_means_default_and_rejects_bad_keys(monkeypatch):
    result, shown = run(monkeypatch, ["x", ""], lambda: ui.choose("Next?", OPTS, default="a"))
    assert result == "a"
    assert "Choose one of" in shown


def test_pick_by_number(monkeypatch):
    result, _ = run(monkeypatch, ["0", "2"], lambda: ui.pick("Story?", [("s1", "One"), ("s2", "Two")]))
    assert result == "s2"
