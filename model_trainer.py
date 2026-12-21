
from loss_functions import NexaMindLossFunctions
from model_metrics import NexaMindModelMetrics


class NexaMindModelTrainer:

    def __init__(self, model, optimizer, backpropagation):
        self.model = model
        self.optimizer = optimizer
        self.backpropagation = backpropagation
        self.metrics = NexaMindModelMetrics()
        self.epoch = 0

    def train_sample(self, inputs, targets):
        hidden = []
        for j in range(self.model.hidden_size):
            total = self.model.bias_hidden[j]
            for i in range(self.model.input_size):
                total += (
                    inputs[i]
                    * self.model.weights_input_hidden[i][j]
                )
            hidden.append(self.model.sigmoid(total))

        predictions = self.model.forward(inputs)

        if len(targets) != self.model.output_size:
            raise ValueError("Target Size সঠিক নয়।")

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

    def _predict_class(self, values):
        return max(range(len(values)), key=lambda i: values[i])

    def train(self, dataset, epochs=1):
        if epochs < 1:
            raise ValueError("Epoch অবশ্যই ১ বা তার বেশি হতে হবে।")

        history = []

        for epoch in range(epochs):
            total_loss = 0.0

            for sample in dataset:
                inputs = sample["inputs"]
                targets = sample["targets"]

                loss = self.train_sample(inputs, targets)
                total_loss += loss

            average_loss = (
                total_loss / len(dataset)
                if dataset else 0.0
            )

            self.epoch += 1

            history.append({
                "epoch": self.epoch,
                "average_loss": average_loss
            })

        return {
            "history": history,
            "metrics": self.metrics.get_statistics()
        }
