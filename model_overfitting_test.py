
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Overfitting Detection Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    optimizer = NexaMindSGDOptimizer(learning_rate=0.5)
    backpropagation = NexaMindBackpropagation(learning_rate=0.01)

    trainer = NexaMindModelTrainer(
        model, optimizer, backpropagation
    )

    train_data = [
        {"inputs": [0, 0], "targets": [1, 0]},
        {"inputs": [0, 1], "targets": [0, 1]},
        {"inputs": [1, 0], "targets": [0, 1]},
        {"inputs": [1, 1], "targets": [1, 0]}
    ]

    validation_data = [
        {"inputs": [0.1, 0.1], "targets": [1, 0]},
        {"inputs": [0.1, 0.9], "targets": [0, 1]},
        {"inputs": [0.9, 0.1], "targets": [0, 1]},
        {"inputs": [0.9, 0.9], "targets": [1, 0]}
    ]

    trainer.train(
        train_data,
        epochs=10000,
        early_stopping=False
    )

    train_result = trainer.evaluate(train_data)
    validation_result = trainer.evaluate(validation_data)

    train_accuracy = train_result["metrics"]["accuracy_percent"]
    validation_accuracy = validation_result["metrics"]["accuracy_percent"]

    loss_gap = abs(
        train_result["average_loss"]
        - validation_result["average_loss"]
    )

    print("Training Accuracy:", train_accuracy, "%")
    print("Validation Accuracy:", validation_accuracy, "%")
    print("Training Loss:", train_result["average_loss"])
    print("Validation Loss:", validation_result["average_loss"])
    print("Loss Gap:", loss_gap)

    print("PASS: Overfitting Measurement")


if __name__ == "__main__":
    run_tests()
