
import math


class NexaMindBackpropagation:

    def __init__(self, learning_rate=0.01):
        self._validate_number(learning_rate, "Learning Rate")

        if learning_rate <= 0:
            raise ValueError("Learning rate অবশ্যই ০-এর বেশি হতে হবে।")

        self.learning_rate = float(learning_rate)
        self.steps = 0

    def _validate_number(self, value, name):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            raise TypeError(f"{name} অবশ্যই সংখ্যা হতে হবে।")

        if not math.isfinite(value):
            raise ValueError(f"{name} সীমিত সংখ্যা হতে হবে।")

    def _validate_vector(self, values, name):
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{name} List অথবা Tuple হতে হবে।")

        for value in values:
            self._validate_number(value, name)

    def sigmoid_derivative(self, output):
        self._validate_number(output, "Sigmoid Output")

        if not 0 <= output <= 1:
            raise ValueError("Sigmoid Output ০ থেকে ১-এর মধ্যে হতে হবে।")

        return output * (1 - output)

    def calculate_output_delta(self, predictions, targets):
        self._validate_vector(predictions, "Predictions")
        self._validate_vector(targets, "Targets")

        if not predictions:
            raise ValueError("Predictions খালি হতে পারবে না।")

        if len(predictions) != len(targets):
            raise ValueError("Prediction ও Target-এর সংখ্যা সমান হতে হবে।")

        return [
            (prediction - target)
            * self.sigmoid_derivative(prediction)
            for prediction, target in zip(predictions, targets)
        ]

    def calculate_hidden_delta(
        self,
        hidden_outputs,
        output_deltas,
        output_weights
    ):
        self._validate_vector(hidden_outputs, "Hidden Outputs")
        self._validate_vector(output_deltas, "Output Deltas")

        if not hidden_outputs or not output_deltas:
            raise ValueError("Hidden Outputs ও Output Deltas খালি হতে পারবে না।")

        if not isinstance(output_weights, (list, tuple)):
            raise TypeError("Output Weights Matrix হতে হবে।")

        if len(output_weights) != len(hidden_outputs):
            raise ValueError("Hidden Layer ও Weight Matrix-এর আকার সমান নয়।")

        for row in output_weights:
            self._validate_vector(row, "Output Weights")

            if len(row) != len(output_deltas):
                raise ValueError("Output Weight ও Delta-এর আকার সমান নয়।")

        hidden_deltas = []

        for hidden_index, hidden_value in enumerate(hidden_outputs):
            error = sum(
                output_deltas[output_index]
                * output_weights[hidden_index][output_index]
                for output_index in range(len(output_deltas))
            )

            delta = error * self.sigmoid_derivative(hidden_value)
            hidden_deltas.append(delta)

        return hidden_deltas

    def update_weights(self, weights, inputs, deltas):
        self._validate_vector(inputs, "Inputs")
        self._validate_vector(deltas, "Deltas")

        if not isinstance(weights, (list, tuple)):
            raise TypeError("Weights Matrix হতে হবে।")

        if not weights or not inputs or not deltas:
            raise ValueError("Weights, Inputs ও Deltas খালি হতে পারবে না।")

        if len(weights) != len(inputs):
            raise ValueError("Weight Row ও Input-এর সংখ্যা সমান হতে হবে।")

        for row in weights:
            self._validate_vector(row, "Weights")

            if len(row) != len(deltas):
                raise ValueError("Weight Column ও Delta-এর সংখ্যা সমান হতে হবে।")

        # সব যাচাইয়ের পরে Weight পরিবর্তন
        for input_index in range(len(weights)):
            for output_index in range(len(deltas)):
                weights[input_index][output_index] -= (
                    self.learning_rate
                    * inputs[input_index]
                    * deltas[output_index]
                )

        self.steps += 1
        return weights

    def update_biases(self, biases, deltas):
        self._validate_vector(biases, "Biases")
        self._validate_vector(deltas, "Deltas")

        if len(biases) != len(deltas):
            raise ValueError("Bias ও Delta-এর দৈর্ঘ্য সমান হতে হবে।")

        for index in range(len(biases)):
            biases[index] -= (
                self.learning_rate * deltas[index]
            )

        return biases

    def get_statistics(self):
        return {
            "learning_rate": self.learning_rate,
            "training_steps": self.steps
        }
