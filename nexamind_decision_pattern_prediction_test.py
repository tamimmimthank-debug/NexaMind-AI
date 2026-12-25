from nexamind_decision_pattern_prediction_engine import (
    NexaMindDecisionPatternPredictionEngine
)


def run_tests():
    print("\n=== Pattern Prediction Tests ===")

    engine = NexaMindDecisionPatternPredictionEngine()

    patterns = [
        {
            "keyword": "python",
            "frequency": 3,
            "outcomes": {
                "successful": 5,
                "unsuccessful": 1,
                "neutral": 0
            }
        },
        {
            "keyword": "java",
            "frequency": 2,
            "outcomes": {
                "successful": 1,
                "unsuccessful": 4,
                "neutral": 0
            }
        }
    ]

    result = engine.predict(
        "Python দিয়ে AI তৈরি",
        patterns
    )

    assert result["success"]
    assert result["prediction_available"]
    assert result["prediction"] == "successful"
    print("PASS: Successful Outcome Prediction")

    assert result["confidence"] > 0
    print("PASS: Confidence Calculation")

    result = engine.predict(
        "Java দিয়ে Android তৈরি",
        patterns
    )

    assert result["prediction"] == "unsuccessful"
    print("PASS: Unsuccessful Outcome Prediction")

    result = engine.predict(
        "Python এবং Java",
        patterns
    )

    assert result["prediction"] == "successful"
    print("PASS: Multiple Pattern Analysis")

    result = engine.predict(
        "বাংলাদেশের ইতিহাস",
        patterns
    )

    assert not result["prediction_available"]
    assert result["prediction"] == "insufficient_data"
    print("PASS: Insufficient Data Handling")

    result = engine.predict("", patterns)
    assert not result["success"]
    print("PASS: Empty Query Rejection")

    result = engine.predict("Python", None)
    assert not result["success"]
    print("PASS: Invalid Pattern Rejection")

    result = engine.predict(
        "Python",
        patterns,
        minimum_frequency=0
    )
    assert not result["success"]
    print("PASS: Invalid Frequency Rejection")

    result = engine.predict(
        "Python",
        [
            {
                "keyword": "python",
                "frequency": 3,
                "outcomes": {
                    "successful": 0,
                    "unsuccessful": 0,
                    "neutral": 0
                }
            }
        ]
    )

    assert not result["prediction_available"]
    print("PASS: Zero Evidence Handling")

    status = engine.get_status()
    assert status["total_predictions"] == 9
    print("PASS: Prediction Status")

    assert engine.reset()
    assert engine.get_status()["total_predictions"] == 0
    print("PASS: Engine Reset")

    print("\n=== ১০/১০ TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
