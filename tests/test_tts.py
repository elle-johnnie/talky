from talky.tts import apply_pronunciations as ap


def test_defaults_whole_word():
    assert ap("We ran k8s and PostgreSQL") == "We ran Kubernetes and Postgres"
    assert ap("JSONB stays") == "JSONB stays"  # no partial-word replacement


def test_longest_match_first():
    assert ap("an SDE II role") == "an S D E two role"
    assert ap("an SDE III role") == "an S D E three role"


def test_big_o_and_units():
    assert ap("runs in O(n log n)") == "runs in O of n log n"
    assert ap("O(n^2) worst case") == "O of n squared worst case"
    assert ap("p99 of 200ms at 5 TB") == "p99 of 200 milliseconds at 5 terabytes"


def test_abbreviations():
    assert ap("caches, e.g. Redis vs. Memcached") == "caches, for example Reddiss versus Memcached"


def test_user_entries_and_phonemes():
    extra = {"Nguyen": "Win", "Tableau": "/tæblˈO/"}
    assert ap("Nguyen at Tableau", extra) == "Win at [Tableau](/tæblˈO/)"
    assert ap("Nguyen at Tableau", extra, phonemes=False) == "Win at Tableau"
