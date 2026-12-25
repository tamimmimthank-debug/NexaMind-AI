from nexamind_decision_prediction_quality_engine import (
    NexaMindDecisionPredictionQualityEngine
)


def run_tests():
    print("\n=== Prediction Quality Tests ===")

    engine = NexaMindDecisionPredictionQualityEngine()

    successful_prediction = {
        "success": True,
        "prediction_available": True,
        "prediction": "successful",
        "confidence": 80
    }

    unsuccessful_prediction = {
        "success": True,
        "prediction_available": True,
        "prediction": "unsuccessful",
        "confidence": 75
    }

    result = engine.evaluate(
        successful_prediction,
        "successful"
    )
    assert result["correct"]
    print("PASS: Correct Prediction")

    result = engine.evaluate(
        unsuccessful_prediction,
        "successful"
    )
    assert not result["correct"]
    print("PASS: Incorrect Prediction")

    assert engine.get_accuracy() == 50.0
    print("PASS: Accuracy Calculation")

    result = engine.evaluate(
        successful_prediction,
        "successful"
    )
    assert result["correct"]
    assert engine.get_accuracy() == 66.67
    print("PASS: Multiple Evaluation")

    result = engine.evaluate(
        {"success": True, "prediction_available": False},
        "successful"
    )
    assert result["success"]
    assert not result["evaluated"]
    print("PASS: Unavailable Prediction Handling")

    result = engine.evaluate(
        successful_prediction,
        "invalid"
    )
    assert not result["success"]
    print("PASS: Invalid Actual Outcome Rejection")

    result = engine.evaluate(
        None,
        "successful"
    )
    assert not result["success"]
    print("PASS: Invalid Prediction Rejection")

    history = engine.get_history()
    assert len(history) == 3
    print("PASS: Evaluation History")

    assert len(engine.get_history(2)) == 2
    print("PASS: History Limit")

    status = engine.get_status()
    assert status["total_evaluations"] == 3
    assert status["correct_predictions"] == 2
    assert status["incorrect_predictions"] == 1
    assert status["pending_predictions"] == 1
    print("PASS: Quality Status")

    assert engine.reset()
    assert engine.get_status()["total_evaluations"] == 0
    assert engine.get_accuracy() == 0.0
    print("PASS: Engine Reset")

    print("\n=== ১১/১১ QUALITY TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
