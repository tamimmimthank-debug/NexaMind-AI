
class NexaMindSGDOptimizer:

    def __init__(self, learning_rate=0.01):
        if learning_rate <= 0:
            raise ValueError("Learning rate অবশ্যই ০-এর বেশি হতে হবে।")

        self.learning_rate = learning_rate
        self.steps = 0

    def update(self, parameter, gradient):
        if not isinstance(parameter, (int, float)):
            raise TypeError("Parameter অবশ্যই সংখ্যা হতে হবে।")

        if not isinstance(gradient, (int, float)):
            raise TypeError("Gradient অবশ্যই সংখ্যা হতে হবে।")

        self.steps += 1

        return parameter - (
            self.learning_rate * gradient
        )

    def update_list(self, parameters, gradients):
        if len(parameters) != len(gradients):
            raise ValueError("Parameter ও Gradient-এর দৈর্ঘ্য সমান হতে হবে।")

        return [
            self.update(parameter, gradient)
            for parameter, gradient in zip(parameters, gradients)
        ]

    def set_learning_rate(self, learning_rate):
        if learning_rate <= 0:
            raise ValueError("Learning rate অবশ্যই ০-এর বেশি হতে হবে।")

        self.learning_rate = learning_rate

    def get_statistics(self):
        return {
            "learning_rate": self.learning_rate,
            "optimization_steps": self.steps
        }
