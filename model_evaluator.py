
from loss_functions import NexaMindLossFunctions


class NexaMindModelEvaluator:

    def __init__(self, model):
        self.model = model

    def evaluate(self, dataset):
        if not dataset:
            return {
                "total_samples": 0,
                "accuracy": 0.0,
                "average_loss": 0.0
            }

        correct = 0
        total_loss = 0.0

        for sample in dataset:
            inputs = sample["inputs"]
            targets = sample["targets"]

            predictions = self.model.predict(inputs)

            if len(predictions) != len(targets):
                raise ValueError("Prediction ও Target-এর আকার সমান নয়।")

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

            total_loss += (
                NexaMindLossFunctions.mean_squared_error(
                    predictions,
                    targets
                )
            )

        return {
            "total_samples": len(dataset),
            "correct_predictions": correct,
            "incorrect_predictions": len(dataset) - correct,
            "accuracy": round(
                (correct / len(dataset)) * 100,
                2
            ),
            "average_loss": round(
                total_loss / len(dataset),
                6
            )
        }
