
import math

from loss_functions import NexaMindLossFunctions
from model_metrics import NexaMindModelMetrics


class NexaMindModelTrainer:

    def __init__(self, model, optimizer, backpropagation):
        if not callable(getattr(model, "forward", None)):
            raise TypeError("Model-এর forward() পদ্ধতি থাকতে হবে।")
        if not callable(getattr(optimizer, "update", None)):
            raise TypeError("সঠিক Optimizer প্রয়োজন।")
        if not callable(getattr(backpropagation, "calculate_output_delta", None)):
            raise TypeError("সঠিক Backpropagation প্রয়োজন।")

        self.model = model
        self.optimizer = optimizer
        self.backpropagation = backpropagation
        self.metrics = NexaMindModelMetrics()
        self.epoch = 0

    def _validate_vector(self, values, size, name):
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{name} List অথবা Tuple হতে হবে।")
        if len(values) != size:
            raise ValueError(f"{name}-এর Size সঠিক নয়।")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name}-এর মান সংখ্যা হতে হবে।")
            if not math.isfinite(value):
                raise ValueError(f"{name}-এ NaN বা অসীম মান গ্রহণযোগ্য নয়।")

    def _validate_dataset(self, dataset):
        if not isinstance(dataset, list) or not dataset:
            raise ValueError("Dataset খালি অথবা ভুল Format-এর।")
        for sample in dataset:
            if not isinstance(sample, dict):
                raise TypeError("প্রতিটি Sample Dictionary হতে হবে।")
            if "inputs" not in sample or "targets" not in sample:
                raise ValueError("Sample-এ inputs এবং targets থাকতে হবে।")
            self._validate_vector(sample["inputs"], self.model.input_size, "Inputs")
            self._validate_vector(sample["targets"], self.model.output_size, "Targets")

    def _hidden_outputs(self, inputs):
        hidden = []
        for j in range(self.model.hidden_size):
            total = self.model.bias_hidden[j]
            for i in range(self.model.input_size):
                total += inputs[i] * self.model.weights_input_hidden[i][j]
            hidden.append(self.model.sigmoid(total))
        return hidden

    def _loss(self, predictions, targets):
        return NexaMindLossFunctions.mean_squared_error(predictions, targets)

    def _snapshot(self):
        return (
            [row[:] for row in self.model.weights_input_hidden],
            self.model.bias_hidden[:],
            [row[:] for row in self.model.weights_hidden_output],
            self.model.bias_output[:]
        )

    def _restore(self, snapshot):
        self.model.weights_input_hidden = [row[:] for row in snapshot[0]]
        self.model.bias_hidden = snapshot[1][:]
        self.model.weights_hidden_output = [row[:] for row in snapshot[2]]
        self.model.bias_output = snapshot[3][:]

    def train_sample(self, inputs, targets):
        self._validate_vector(inputs, self.model.input_size, "Inputs")
        self._validate_vector(targets, self.model.output_size, "Targets")

        hidden = self._hidden_outputs(inputs)
        predictions = self.model.forward(inputs)
        loss = self._loss(predictions, targets)

        output_deltas = self.backpropagation.calculate_output_delta(
            predictions, targets
        )
        hidden_deltas = self.backpropagation.calculate_hidden_delta(
            hidden, output_deltas, self.model.weights_hidden_output
        )

        for i in range(self.model.hidden_size):
            for j in range(self.model.output_size):
                gradient = hidden[i] * output_deltas[j]
                self.model.weights_hidden_output[i][j] = self.optimizer.update(
                    self.model.weights_hidden_output[i][j], gradient
                )

        for j in range(self.model.output_size):
            self.model.bias_output[j] = self.optimizer.update(
                self.model.bias_output[j], output_deltas[j]
            )

        for i in range(self.model.input_size):
            for j in range(self.model.hidden_size):
                gradient = inputs[i] * hidden_deltas[j]
                self.model.weights_input_hidden[i][j] = self.optimizer.update(
                    self.model.weights_input_hidden[i][j], gradient
                )

        for j in range(self.model.hidden_size):
            self.model.bias_hidden[j] = self.optimizer.update(
                self.model.bias_hidden[j], hidden_deltas[j]
            )

        return loss

    def evaluate(self, dataset):
        self._validate_dataset(dataset)
        self.metrics.reset()
        total_loss = 0.0

        for sample in dataset:
            predictions = self.model.forward(sample["inputs"])
            loss = self._loss(predictions, sample["targets"])
            total_loss += loss
            predicted_class = max(range(len(predictions)), key=lambda i: predictions[i])
            actual_class = max(range(len(sample["targets"])), key=lambda i: sample["targets"][i])
            self.metrics.record_loss(loss)
            self.metrics.record_prediction(predicted_class == actual_class)

        return {
            "average_loss": total_loss / len(dataset),
            "metrics": self.metrics.get_statistics()
        }

    def train(self, dataset, epochs=1, early_stopping=True, patience=100, min_delta=1e-7):
        self._validate_dataset(dataset)

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("Epoch ধনাত্মক পূর্ণসংখ্যা হতে হবে।")
        if not isinstance(patience, int) or isinstance(patience, bool) or patience < 1:
            raise ValueError("Patience ধনাত্মক পূর্ণসংখ্যা হতে হবে।")
        if not isinstance(min_delta, (int, float)) or isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta শূন্য অথবা ধনাত্মক সংখ্যা হতে হবে।")
        if not isinstance(early_stopping, bool):
            raise TypeError("early_stopping True অথবা False হতে হবে।")

        history = []
        best_loss = float("inf")
        best_snapshot = self._snapshot()
        wait = 0
        stopped_early = False

        for _ in range(epochs):
            total_loss = 0.0
            for sample in dataset:
                total_loss += self.train_sample(sample["inputs"], sample["targets"])

            average_loss = total_loss / len(dataset)
            self.epoch += 1
            history.append({"epoch": self.epoch, "average_loss": average_loss})

            if average_loss < best_loss:
                if best_loss - average_loss > min_delta:
                    wait = 0
                else:
                    wait += 1
                best_loss = average_loss
                best_snapshot = self._snapshot()
            else:
                wait += 1

            if early_stopping and wait >= patience:
                stopped_early = True
                break

        self._restore(best_snapshot)
        evaluation = self.evaluate(dataset)

        return {
            "history": history,
            "metrics": evaluation["metrics"],
            "total_epochs": self.epoch,
            "final_loss": evaluation["average_loss"],
            "stopped_early": stopped_early,
            "optimizer": self.optimizer.get_statistics()
        }
