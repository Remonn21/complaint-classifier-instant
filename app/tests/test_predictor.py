import pytest

import app
from predictor import UNSURE_BELOW, InputError, Predictor, dataset_style


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


def test_dataset_style_matches_the_kaggle_text():
    # stop words gone, numbers and punctuation gone, plurals to base form, "us" to "u" like the dataset
    assert dataset_style("My payments were charged to US banks, 10 fees! XXXX") == "payment charged u bank fee"


def test_probabilities_cover_5_teams_and_add_up_to_1(predictor):
    result = predictor.predict("My credit card was charged twice for one purchase.")
    assert set(result["probs"]) == set(predictor.labels) and len(result["probs"]) == 5
    assert sum(result["probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert result["team"] == max(result["probs"], key=result["probs"].get)
    assert result["unsure"] == (result["confidence"] < UNSURE_BELOW)


@pytest.mark.parametrize("text,team", list(zip(app.EXAMPLES, ["credit_card", "credit_reporting", "debt_collection",
                                                                "mortgages_and_loans", "retail_banking"])))
def test_clear_complaints_go_to_the_right_team(predictor, text, team):
    result = predictor.predict(text)
    assert result["team"] == team and not result["unsure"]


@pytest.mark.parametrize("text", ["", "   \n ", None, "123 456 !!!", "the and of my", "x" * 10_001])
def test_bad_input_is_refused(predictor, text):
    with pytest.raises(InputError):
        predictor.predict(text)


def test_very_long_complaint_is_cut_not_refused(predictor):
    assert predictor.predict("my mortgage escrow payment went up " * 280)["team"] == "mortgages_and_loans"


def test_app_clears_the_bars_and_explains_bad_input():
    assert app.classify("") == (None, "**Please type a complaint first.**")
    probs, note = app.classify(app.EXAMPLES[0])
    assert set(probs) == set(app.NAMES.values()) and "Credit card" in note
