"""A pin must not be satisfiable by a substring of a different number.

The defect this test exists for actually shipped. C14 pinned the ablated
symmetry shift at 0.022 while the prose said 0.023, and the pin passed, because
"0.022" occurs inside the unrelated spine-coverage discrimination value
"-0.022" hundreds of lines away. A presence check that accepts a match inside
another number verifies nothing about the sentence it claims to guard.

These tests are written against the boundary rule, not against the current
implementation: a match counts only when the neighbouring characters are not
digits (and the preceding one is not a decimal point).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

from gd.verify_numbers import number_present  # noqa: E402


def test_the_shipped_defect_is_now_a_miss():
    """The exact string pair that let the C14 defect through must now fail."""
    page = "spine coverage changes by $-0.022$ and arms by $0.31$"
    assert number_present("0.022", page) is False, (
        "0.022 matched on the tail of -0.022, which is the hole that let the "
        "symmetry shift ship one decimal place wrong"
    )


def test_the_correct_value_is_still_found():
    """The control: without this, a function that always returns False passes."""
    assert number_present("0.022", "the shift is $0.022$ here") is True


def test_a_longer_number_does_not_satisfy_a_shorter_pin():
    for page in ("$10.0225$", "$70.022$", "$0.0228$", "$0.0221$"):
        assert number_present("0.022", page) is False, page


def test_a_shorter_number_does_not_satisfy_a_longer_pin():
    assert number_present("0.0225", "$0.022$") is False


def test_signs_are_deliberately_distinguished():
    """'-0.022' and '0.022' are different numbers; the pin must say which.

    This is not a stylistic choice. The shipped defect WAS a sign-insensitive
    match: the pin said 0.022, the prose said 0.023, and the pin was satisfied by
    the tail of "-0.022" in an unrelated row. So an unsigned pin does not match a
    signed occurrence, and a signed pin does not match an unsigned one.
    """
    assert number_present("0.022", "$-0.022$") is False, (
        "an unsigned pin matched a negative occurrence: that is the exact hole "
        "that let the symmetry shift ship one decimal place wrong"
    )
    assert number_present("-0.022", "$-0.022$") is True
    assert number_present("-0.022", "$0.022$") is False
    assert number_present("0.022", "$+0.022$") is True, (
        "a plus sign is not a minus: it states the same number the pin does"
    )


def test_punctuation_and_units_do_not_block_a_match():
    """A pin is a number; commas, braces, percent signs and units are prose."""
    assert number_present("0.022", "shift of 0.022,") is True
    assert number_present("0.022", "shift of 0.022}") is True
    assert number_present("0.022", "shift of 0.022%") is True
    assert number_present("0.022", "shift of 0.022~mm") is True


def test_a_match_after_a_rejected_one_is_still_found():
    """The scan must continue past a bad occurrence, not stop at the first."""
    page = "first $10.0225$ then $0.022$ at last"
    assert number_present("0.022", page) is True


def test_empty_needle_is_not_a_match():
    """An empty pin would otherwise match everything and pin nothing."""
    assert number_present("", "anything at all") is False


def test_integers_are_guarded_too():
    """A 32 must not be satisfied by 132 or 320."""
    assert number_present("32", "$132$") is False
    assert number_present("32", "$320$") is False
    assert number_present("32", "$32$") is True