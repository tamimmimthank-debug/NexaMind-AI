
import math


class NexaMindActivations:

    @staticmethod
    def sigmoid(x):
        x = max(-500, min(500, x))
        return 1 / (1 + math.exp(-x))

    @staticmethod
    def sigmoid_derivative(x):
        value = NexaMindActivations.sigmoid(x)
        return value * (1 - value)

    @staticmethod
    def relu(x):
        return max(0, x)

    @staticmethod
    def relu_derivative(x):
        return 1.0 if x > 0 else 0.0

    @staticmethod
    def tanh(x):
        return math.tanh(x)

    @staticmethod
    def tanh_derivative(x):
        value = math.tanh(x)
        return 1 - (value * value)

    @staticmethod
    def softmax(values):
        if not values:
            return []

        maximum = max(values)

        exponentials = [
            math.exp(value - maximum)
            for value in values
        ]

        total = sum(exponentials)

        return [
            value / total
            for value in exponentials
        ]

    @staticmethod
    def linear(x):
        return x
