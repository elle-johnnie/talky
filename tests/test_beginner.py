from talky.beginner import parse_card
from talky.coach import CueCard, TalkingPoint


def test_round_trip():
    card = CueCard.model_construct(
        opening_line="I unblocked a launch by paying down infra debt first.",
        points=[TalkingPoint(cue="old toolkit blocked deploys", say="New functions wouldn't deploy."),
                TalkingPoint(cue="migrated in two weeks", say="I moved everything over in under two weeks.")],
        closing_line="No disruption, and the feature shipped.",
        changes=["x"], gaps=["y"])
    back = parse_card(card.render())
    assert back is not None
    assert back.opening_line == card.opening_line
    assert back.closing_line == card.closing_line
    assert [(p.cue, p.say) for p in back.points] == [(p.cue, p.say) for p in card.points]


def test_hand_written_card():
    text = """open: Short answer first
    - context - team had no alerts
    * my fix
    3) result — pages dropped by half
    Closing: learned to measure first"""
    card = parse_card(text)
    assert card is not None
    assert card.opening_line == "Short answer first"
    assert card.closing_line == "learned to measure first"
    assert [p.cue for p in card.points] == ["context", "my fix", "result"]
    assert card.points[1].say == "my fix"  # no separator: cue doubles as the line


def test_hyphenated_words_are_not_split():
    card = parse_card("1. real-time pipeline — I built it")
    assert card is not None and card.points[0].cue == "real-time pipeline"


def test_empty():
    assert parse_card("just prose, no bullets") is None
