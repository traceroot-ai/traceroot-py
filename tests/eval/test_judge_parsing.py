"""llm_judge score parsing is an unambiguous exact-value parser, not "first number
wins". A malformed/ambiguous response is an isolated scorer error with the raw text
preserved, never a wrong silent score."""

import pytest

from traceroot.eval import Scorer, evaluate
from traceroot.eval.scorers import _declared, _parse_judge_output, scorer_metadata
from traceroot.eval.transport import FakeTransport


def _p(text, score_range=None):
    return _parse_judge_output(text, "score", score_range)


def test_exact_number_response():
    assert _p("1.0") == 1.0
    assert _p("0.8") == 0.8
    assert _p("  0.0  ") == 0.0
    assert _p("-2") == -2.0


def test_trailing_period_tolerated():
    assert _p("1.0.") == 1.0


def test_single_number_in_prose():
    assert _p("The score is 0.8") == 0.8


@pytest.mark.parametrize(
    "text, expected",
    [
        ("score: 0.7", 0.7),
        ("Score = 0.7", 0.7),
        ("**Score:** 0.7", 0.7),
        ("The score is .5.", 0.5),
        ("Score: -1", -1.0),
        ("Score: 80%", 0.8),
    ],
)
def test_number_in_prose_needs_a_score_label(text, expected):
    assert _p(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The answer skips step 2, so it is wrong.",
        "Missing 1 of the required fields.",
        "Wrong on 3 counts.",
        "I would rate it 0.8",
        "0.8 is my final answer",
    ],
)
def test_unlabelled_number_in_prose_raises(text):
    with pytest.raises(ValueError, match="single numeric score"):
        _p(text)


@pytest.mark.parametrize(
    "text, expected",
    [("80%", 0.8), ("  100% ", 1.0), ("0%", 0.0), ("7.5%.", 0.075), ("-5%", -0.05)],
)
def test_percentage_is_read_as_a_fraction(text, expected):
    assert _p(text) == pytest.approx(expected)


def test_score_range_accepts_values_inside_it():
    assert _p("0.8", (0, 1)) == 0.8
    assert _p("0", (0, 1)) == 0.0
    assert _p("1", (0, 1)) == 1.0
    assert _p("80%", (0, 1)) == 0.8
    assert _p("Score: 7", (1, 10)) == 7.0


@pytest.mark.parametrize("text", ["80", "1.5", "-0.1", "Score: 2", "150%"])
def test_score_range_rejects_values_outside_it(text):
    with pytest.raises(ValueError, match=r"outside the expected range \[0, 1\]"):
        _p(text, (0, 1))


def test_score_range_does_not_affect_classification():
    assert _parse_judge_output("billing", "classification", (0, 1)) == "billing"


def test_llm_judge_rejects_a_bad_score_range():
    for bad in ((1, 0), (0,), "01", (0, float("nan")), (0, float("inf")), (True, 2)):
        with pytest.raises(ValueError, match="score_range"):
            Scorer.llm_judge(name="j", model="m", rubric="r", score_range=bad)


def test_score_range_leaves_existing_judge_versions_unchanged():
    base = Scorer.llm_judge(name="j", model="m", rubric="r", threshold=0.8)
    same = Scorer.llm_judge(name="j", model="m", rubric="r", threshold=0.8, score_range=None)
    ranged = Scorer.llm_judge(name="j", model="m", rubric="r", threshold=0.8, score_range=(0, 1))
    other = Scorer.llm_judge(name="j", model="m", rubric="r", threshold=0.8, score_range=(0, 10))

    def version(judge):
        return scorer_metadata(judge)["version"]

    assert version(base) == version(same)
    assert len({version(base), version(ranged), version(other)}) == 3
    # The range is recorded in the judge's metadata when set, and absent otherwise.
    assert _declared(ranged, "score_range") == [0, 1]
    assert _declared(base, "score_range") is None


def test_evaluate_records_a_judge_reply_without_a_score_as_an_error_not_a_pass():
    replies = iter(
        [
            "The answer skips step 2, so it is wrong.",
            "Missing 1 of the required fields.",
            "80%",
            "Score: 0.7",
            "1.5",
        ]
    )
    judge = Scorer.llm_judge(
        name="quality",
        model="claude-sonnet-5",
        rubric="Grade the answer from 0 to 1.",
        threshold=0.8,
        score_range=(0, 1),
        complete=lambda model, messages: next(replies),
    )
    run = evaluate(
        name="r",
        dataset=[{"input": {"q": str(i)}, "id": f"c{i}"} for i in range(5)],
        task=lambda x: "ans",
        scorers=[judge],
        transport=FakeTransport(),
        max_concurrency=1,
    )
    scores = [[s.value for s in r.scores] for r in run.item_results]
    assert scores == [[], [], [0.8], [0.7], []]
    # The malformed and out-of-range replies are recorded as scorer errors, so a silent abstention
    # cannot satisfy this test; the two valid replies have none.
    has_error = ["quality" in r.scorer_errors for r in run.item_results]
    assert has_error == [True, True, False, False, True]


def test_footgun_multiple_numbers_does_not_become_first():
    # "Step 3: the score is 0.8" must NOT become 3.
    with pytest.raises(ValueError, match="single numeric score"):
        _p("Step 3: the score is 0.8")


def test_multiple_numbers_raise():
    with pytest.raises(ValueError):
        _p("1 out of 10")


def test_no_number_raises():
    with pytest.raises(ValueError):
        _p("no idea")


def test_error_preserves_raw_response_for_diagnosis():
    with pytest.raises(ValueError, match="Step 3"):
        _p("Step 3: the score is 0.8")


def test_classification_is_passthrough():
    assert _parse_judge_output("  billing  ", "classification") == "billing"
