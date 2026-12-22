
import math

from loss_functions import NexaMindLossFunctions
from model_metrics import NexaMindModelMetrics


class NexaMindModelTrainer:

    def __init__(self, model, optimizer, backpropagation):
        if not callable(getattr(model, "forward", None)):
            raise TypeError("Model-এর forward() পদ্ধতি থাকতে হবে।")

        if not callable(getattr(backpropagation, "calculate_output_delta", None)):
            raise TypeError("সঠিক Backpropagation প্রয়োজন।")

        self.model = model
        self.optimizer = optimizer
        self.backpropagation = backpropagation
        self.metrics = NexaMindModelMetrics()
        self.epoch = 0

    def _validate_vector(self, values, expected_size, name):
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{name} অবশ্যই List বা Tuple হতে হবে।")

        if len(values) != expected_size:
            raise ValueError(f"{name}-এর Size সঠিক নয়।")

        for value in values:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):
                raise TypeError(f"{name}-এর প্রতিটি মান সংখ্যা হতে হবে।")

            if not math.isfinite(value):
                raise ValueError(f"{name}-এ NaN বা অসীম মান গ্রহণযোগ্য নয়।")

    def _validate_sample(self, sample):
        if not isinstance(sample, dict):
            raise TypeError("প্রতিটি Sample Dictionary হতে হবে।")

        if "inputs" not in sample or "targets" not in sample:
            raise ValueError("Sample-এ inputs এবং targets থাকতে হবে।")

        self._validate_vector(
            sample["inputs"],
            self.model.input_size,
            "Inputs"
        )

        self._validate_vector(
            sample["targets"],
            self.model.output_size,
            "Targets"
        )

    def _predict_class(self, values):
        return max(range(len(values)), key=lambda i: values[i])

    def train_sample(self, inputs, targets):
        self._validate_vector(inputs, self.model.input_size, "Inputs")
        self._validate_vector(targets, self.model.output_size, "Targets")

        hidden = []

        for j in range(self.model.hidden_size):
            total = self.model.bias_hidden[j]

            for i in range(self.model.input_size):
                total += inputs[i] * self.model.weights_input_hidden[i][j]

            hidden.append(self.model.sigmoid(total))

        predictions = self.model.forward(inputs)

        self._validate_vector(
            predictions,
            self.model.output_size,
            "Predictions"
        )

        loss = NexaMindLossFunctions.mean_squared_error(
            predictions,
            targets
        )

        output_deltas = self.backpropagation.calculate_output_delta(
            predictions,
            targets
        )

        hidden_deltas = self.backpropagation.calculate_hidden_delta(
            hidden,
            output_deltas,
            self.model.weights_hidden_output
        )

        self.backpropagation.update_weights(
            self.model.weights_hidden_output,
            hidden,
            output_deltas
        )

        self.backpropagation.update_biases(
            self.model.bias_output,
            output_deltas
        )

        self.backpropagation.update_weights(
            self.model.weights_input_hidden,
            inputs,
            hidden_deltas
        )

        self.backpropagation.update_biases(
            self.model.bias_hidden,
            hidden_deltas
        )

        self.metrics.record_loss(loss)
        self.metrics.record_prediction(
            self._predict_class(predictions)
            == self._predict_class(targets)
        )

        return loss

    def train(self, dataset, epochs=1):
        if not isinstance(dataset, list):
            raise TypeError("Dataset অবশ্যই List হতে হবে।")

        if not dataset:
            raise ValueError("Training Dataset খালি হতে পারবে না।")

        if (
            not isinstance(epochs, int)
            or isinstance(epochs, bool)
            or epochs < 1
        ):
            raise ValueError("Epoch অবশ্যই ধনাত্মক পূর্ণসংখ্যা হতে হবে।")

        # Training শুরুর আগে সব Sample যাচাই
        for sample in dataset:
            self._validate_sample(sample)

        self.metrics.reset()
        history = []

        for _ in range(epochs):
            total_loss = 0.0

            for sample in dataset:
                loss = self.train_sample(
                    sample["inputs"],
                    sample["targets"]
                )
                total_loss += loss

            average_loss = total_loss / len(dataset)
            self.epoch += 1

            history.append({
                "epoch": self.epoch,
                "average_loss": round(average_loss, 6)
            })

        return {
            "history": history,
            "metrics": self.metrics.get_statistics(),
            "total_epochs": self.epoch
        }
