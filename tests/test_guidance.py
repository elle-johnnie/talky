from talky.guidance import GuidanceContext, plain
from talky.coach import Question


def test_plain_strips_light_markdown():
    assert plain("Focus on **how the migration** helped") == "Focus on how the migration helped"
    assert plain('*"After migrating, I re-bootstrapped."*') == '"After migrating, I re-bootstrapped."'
    assert plain("* first point") == "- first point"
    assert plain("## Heading") == "Heading"
    assert plain("use `sqs` here") == "use sqs here"
    assert plain("2 * 3 * 4 is 24") == "2 * 3 * 4 is 24"  # arithmetic untouched


def test_context_mentions_what_is_known():
    q = Question(question="Why us?", category="motivation", why_asked="fit", good_answer_hits=[],
                 suggested_story="", target_seconds=60)
    text = GuidanceContext(question=q, story="Migration", draft=["a", "b"]).describe("- [k] story")
    assert "Why us?" in text and "Migration" in text and "- a" in text
    assert "studying in general" in GuidanceContext().describe("")
