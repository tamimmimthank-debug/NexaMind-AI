
import math
import random


class NexaMindNeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size, seed=42):
        if min(input_size, hidden_size, output_size) <= 0:
            raise ValueError("সব Layer-এর Size অবশ্যই ০-এর বেশি হতে হবে।")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.random = random.Random(seed)

        self.weights_input_hidden = [
            [
                self.random.uniform(-0.1, 0.1)
                for _ in range(hidden_size)
            ]
            for _ in range(input_size)
        ]

        self.bias_hidden = [0.0] * hidden_size

        self.weights_hidden_output = [
            [
                self.random.uniform(-0.1, 0.1)
                for _ in range(output_size)
            ]
            for _ in range(hidden_size)
        ]

        self.bias_output = [0.0] * output_size

    def sigmoid(self, value):
        value = max(-500, min(500, value))
        return 1 / (1 + math.exp(-value))

    def forward(self, inputs):
        if len(inputs) != self.input_size:
            raise ValueError("Input Size সঠিক নয়।")

        hidden = []

        for j in range(self.hidden_size):
            total = self.bias_hidden[j]

            for i in range(self.input_size):
                total += inputs[i] * self.weights_input_hidden[i][j]

            hidden.append(self.sigmoid(total))

        output = []

        for j in range(self.output_size):
            total = self.bias_output[j]

            for i in range(self.hidden_size):
                total += hidden[i] * self.weights_hidden_output[i][j]

            output.append(self.sigmoid(total))

        return output

    def predict(self, inputs):
        return self.forward(inputs)

    def get_architecture(self):
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "layers": 3
        }
