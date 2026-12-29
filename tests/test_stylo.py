import numpy as np

from stylo.corpus import extract_text, load_books
from stylo.memorization import SourceIndex
from stylo.models import BurrowsDelta
from stylo.normalize import normalize, words


def test_latin_lookalikes_become_cyrillic():
    assert normalize("вiдьма i пан", "uk") == "відьма і пан"


def test_foreign_words_are_kept():
    assert normalize("повість Boa constrictor", "uk") == "повість Boa constrictor"
    assert normalize("рrо", "uk") == "рrо"  # cannot become fully Cyrillic: leave it


def test_space_before_punctuation_is_removed():
    assert normalize("додому ; а там", "uk") == "додому; а там"


def test_apostrophes_and_quotes_are_unified():
    variants = ["«п'ять» – так", "“п’ять” — так", '"п`ять" -- так']
    assert {normalize(v, "uk") for v in variants} == {"пʼять — так"}


def test_stress_marks_are_removed_but_yi_survives():
    assert normalize("за́мок їжак йод", "uk") == "замок їжак йод"


def test_words_keep_apostrophe_and_hyphen():
    assert words("Пʼять будь-яких слів, 1841!") == ["пʼять", "будь-яких", "слів"]


def test_extract_skips_headings_and_notes():
    tei = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><front><p>Dedication</p></front>
    <body><head>Chapter</head><p>One<note><p>editor</p></note> two.</p><p>Three<ref>NOTE</ref>.</p></body>
    </text></TEI>""".encode()
    assert extract_text(tei, "en") == "One two.\nThree."


def test_delta_matches_hand_calculation():
    # Frequencies of (a, b): x = (.75, .25), y = (.25, .75) -> mean .5, std .25,
    # so z_x = (1, -1), z_y = (-1, 1). "a a b b" has z = (0, 0): distance 1 to both.
    model = BurrowsDelta(n_words=2).fit(["a a a b", "a b b b"], ["x", "y"])
    np.testing.assert_allclose(model.distances(["a a b b", "a a a b"]), [[1, 1], [0, 2]])
    assert list(model.predict(["a a a b"])) == ["x"]


def test_every_author_has_enough_books_for_leave_one_book_out():
    for lang in ("uk", "en"):
        counts = {}
        for book in load_books(lang):
            counts[book.author] = counts.get(book.author, 0) + 1
        assert min(counts.values()) >= 3


def test_overlap_finds_a_copied_run():
    index = SourceIndex(["один два три чотири пʼять шість сім вісім"], n=3)
    result = index.overlap("зовсім інше два три чотири пʼять і кінець")
    assert result.longest_text == "два три чотири пʼять"
    assert result.copied_share == 4 / 8


def test_overlap_of_unrelated_texts_is_zero():
    assert SourceIndex(["а б в г д"], n=3).overlap("в г а б д").longest_run == 0
