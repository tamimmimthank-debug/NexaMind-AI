class NexaMindDecisionPredictionQualityEngine:
    VALID_OUTCOMES = {
        "successful",
        "unsuccessful",
        "neutral"
    }

    def __init__(self):
        self.total_evaluations = 0
        self.correct_predictions = 0
        self.incorrect_predictions = 0
        self.pending_predictions = 0
        self.outcome_stats = {
            outcome: {
                "correct": 0,
                "incorrect": 0
            }
            for outcome in self.VALID_OUTCOMES
        }
        self.history = []

    def evaluate(self, prediction, actual_outcome):
        if not isinstance(prediction, dict):
            return {
                "success": False,
                "reason": "invalid_prediction"
            }

        if actual_outcome not in self.VALID_OUTCOMES:
            return {
                "success": False,
                "reason": "invalid_actual_outcome"
            }

        if not prediction.get("success"):
            return {
                "success": False,
                "reason": "prediction_failed"
            }

        if not prediction.get("prediction_available"):
            self.pending_predictions += 1

            return {
                "success": True,
                "evaluated": False,
                "reason": "prediction_unavailable"
            }

        predicted_outcome = prediction.get("prediction")

        if predicted_outcome not in self.VALID_OUTCOMES:
            return {
                "success": False,
                "reason": "invalid_predicted_outcome"
            }

        is_correct = predicted_outcome == actual_outcome

        self.total_evaluations += 1

        if is_correct:
            self.correct_predictions += 1
            self.outcome_stats[actual_outcome]["correct"] += 1
        else:
            self.incorrect_predictions += 1
            self.outcome_stats[actual_outcome]["incorrect"] += 1

        accuracy = round(
            self.correct_predictions
            / self.total_evaluations * 100,
            2
        )

        record = {
            "predicted": predicted_outcome,
            "actual": actual_outcome,
            "correct": is_correct,
            "confidence": prediction.get("confidence", 0)
        }

        self.history.append(record)

        return {
            "success": True,
            "evaluated": True,
            "correct": is_correct,
            "predicted": predicted_outcome,
            "actual": actual_outcome,
            "accuracy": accuracy,
            "total_evaluations": self.total_evaluations
        }

    def get_accuracy(self):
        if self.total_evaluations == 0:
            return 0.0

        return round(
            self.correct_predictions
            / self.total_evaluations * 100,
            2
        )

    def get_history(self, limit=10):
        if not isinstance(limit, int) or limit < 1:
            return []

        return list(self.history[-limit:])

    def get_status(self):
        return {
            "total_evaluations": self.total_evaluations,
            "correct_predictions": self.correct_predictions,
            "incorrect_predictions": self.incorrect_predictions,
            "pending_predictions": self.pending_predictions,
            "accuracy": self.get_accuracy(),
            "outcome_stats": {
                key: dict(value)
                for key, value in self.outcome_stats.items()
            },
            "engine_ready": True
        }

    def reset(self):
        self.total_evaluations = 0
        self.correct_predictions = 0
        self.incorrect_predictions = 0
        self.pending_predictions = 0

        self.outcome_stats = {
            outcome: {
                "correct": 0,
                "incorrect": 0
            }
            for outcome in self.VALID_OUTCOMES
        }

        self.history = []
        return True
