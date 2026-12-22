
import math

from loss_functions import NexaMindLossFunctions


class NexaMindModelEvaluator:

    def __init__(self, model):
        if not callable(getattr(model, "predict", None)):
            raise TypeError("Model-এর predict() পদ্ধতি থাকতে হবে।")

        self.model = model

    def _validate_values(self, values, name):
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{name} অবশ্যই খালি নয় এমন List হতে হবে।")

        for value in values:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):
                raise TypeError(f"{name}-এর প্রতিটি মান সংখ্যা হতে হবে।")

            if not math.isfinite(value):
                raise ValueError(f"{name}-এ অসীম বা NaN মান গ্রহণযোগ্য নয়।")

    def evaluate(self, dataset):
        if not isinstance(dataset, list):
            raise TypeError("Dataset অবশ্যই List হতে হবে।")

        if not dataset:
            return {
                "total_samples": 0,
                "correct_predictions": 0,
                "incorrect_predictions": 0,
                "accuracy": 0.0,
                "average_loss": 0.0
            }

        correct = 0
        total_loss = 0.0

        for index, sample in enumerate(dataset):
            if not isinstance(sample, dict):
                raise TypeError(f"Sample {index} Dictionary হতে হবে।")

            if "inputs" not in sample or "targets" not in sample:
                raise ValueError(
                    f"Sample {index}-এ inputs এবং targets থাকতে হবে।"
                )

            inputs = sample["inputs"]
            targets = sample["targets"]

            self._validate_values(inputs, "Inputs")
            self._validate_values(targets, "Targets")

            predictions = self.model.predict(inputs)

            self._validate_values(predictions, "Predictions")

            if len(predictions) != len(targets):
                raise ValueError(
                    "Prediction ও Target-এর আকার সমান নয়।"
                )

            predicted_class = max(
                range(len(predictions)),
                key=lambda i: predictions[i]
            )

            actual_class = max(
                range(len(targets)),
                key=lambda i: targets[i]
            )

            if predicted_class == actual_class:
                correct += 1

            loss = NexaMindLossFunctions.mean_squared_error(
                predictions,
                targets
            )

            if not math.isfinite(loss) or loss < 0:
                raise ValueError("Model-এর Loss সঠিক নয়।")

            total_loss += loss

        total = len(dataset)

        return {
            "total_samples": total,
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
            "accuracy": round((correct / total) * 100, 2),
            "average_loss": round(total_loss / total, 6)
        }
