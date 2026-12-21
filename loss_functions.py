
import math


class NexaMindLossFunctions:

    @staticmethod
    def mean_squared_error(predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError("Prediction ও Target-এর সংখ্যা সমান হতে হবে।")

        if not predictions:
            return 0.0

        errors = [
            (prediction - target) ** 2
            for prediction, target in zip(predictions, targets)
        ]

        return sum(errors) / len(errors)

    @staticmethod
    def mean_absolute_error(predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError("Prediction ও Target-এর সংখ্যা সমান হতে হবে।")

        if not predictions:
            return 0.0

        errors = [
            abs(prediction - target)
            for prediction, target in zip(predictions, targets)
        ]

        return sum(errors) / len(errors)

    @staticmethod
    def binary_cross_entropy(predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError("Prediction ও Target-এর সংখ্যা সমান হতে হবে।")

        if not predictions:
            return 0.0

        epsilon = 1e-12
        total_loss = 0.0

        for prediction, target in zip(predictions, targets):
            prediction = max(
                epsilon,
                min(1 - epsilon, prediction)
            )

            total_loss -= (
                target * math.log(prediction)
                + (1 - target) * math.log(1 - prediction)
            )

        return total_loss / len(predictions)

    @staticmethod
    def categorical_cross_entropy(predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError("Prediction ও Target-এর সংখ্যা সমান হতে হবে।")

        if not predictions:
            return 0.0

        epsilon = 1e-12
        total_loss = 0.0

        for prediction, target in zip(predictions, targets):
            prediction = max(epsilon, prediction)
            total_loss -= target * math.log(prediction)

        return total_loss / len(predictions)
