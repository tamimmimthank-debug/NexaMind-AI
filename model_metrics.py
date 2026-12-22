
import math


class NexaMindModelMetrics:

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_samples = 0
        self.correct_predictions = 0
        self.incorrect_predictions = 0
        self.loss_history = []

    def record_prediction(self, correct):
        if not isinstance(correct, bool):
            raise TypeError("Prediction ফলাফল True অথবা False হতে হবে।")

        self.total_samples += 1

        if correct:
            self.correct_predictions += 1
        else:
            self.incorrect_predictions += 1

    def record_loss(self, loss):
        if (
            not isinstance(loss, (int, float))
            or isinstance(loss, bool)
        ):
            raise TypeError("Loss অবশ্যই সংখ্যা হতে হবে।")

        if not math.isfinite(loss):
            raise ValueError("Loss অবশ্যই একটি সীমিত সংখ্যা হতে হবে।")

        if loss < 0:
            raise ValueError("Loss ঋণাত্মক হতে পারবে না।")

        self.loss_history.append(float(loss))

    def get_accuracy(self):
        if self.total_samples == 0:
            return 0.0

        return (
            self.correct_predictions
            / self.total_samples
        ) * 100

    def get_average_loss(self):
        if not self.loss_history:
            return 0.0

        return sum(self.loss_history) / len(self.loss_history)

    def get_statistics(self):
        return {
            "total_samples": self.total_samples,
            "correct": self.correct_predictions,
            "incorrect": self.incorrect_predictions,
            "accuracy_percent": round(self.get_accuracy(), 2),
            "average_loss": round(self.get_average_loss(), 6)
        }
