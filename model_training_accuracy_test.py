
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Training Accuracy Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    optimizer = NexaMindSGDOptimizer(learning_rate=0.5)
    backpropagation = NexaMindBackpropagation(learning_rate=0.01)

    trainer = NexaMindModelTrainer(
        model,
        optimizer,
        backpropagation
    )

    dataset = [
        {"inputs": [0, 0], "targets": [1, 0]},
        {"inputs": [0, 1], "targets": [0, 1]},
        {"inputs": [1, 0], "targets": [0, 1]},
        {"inputs": [1, 1], "targets": [1, 0]}
    ]

    initial = trainer.evaluate(dataset)
    print("Initial Accuracy:",
          initial["metrics"]["accuracy_percent"], "%")

    result = trainer.train(
        dataset,
        epochs=10000,
        early_stopping=False
    )

    final_accuracy = result["metrics"]["accuracy_percent"]

    print("Training Epochs:", result["total_epochs"])
    print("Correct Predictions:", result["metrics"]["correct"])
    print("Training Accuracy:", final_accuracy, "%")
    print("Final Loss:", result["final_loss"])

    assert final_accuracy >= 75, "Accuracy target not reached"

    print("\nPASS: Training Accuracy Test")


if __name__ == "__main__":
    run_tests()
