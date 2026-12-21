
class NexaMindBackpropagation:

    def __init__(self, learning_rate=0.01):
        if learning_rate <= 0:
            raise ValueError("Learning rate অবশ্যই ০-এর বেশি হতে হবে।")

        self.learning_rate = learning_rate
        self.steps = 0

    def sigmoid_derivative(self, output):
        return output * (1 - output)

    def calculate_output_delta(self, predictions, targets):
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
