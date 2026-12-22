
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Training Accuracy Test ===")

    model = NexaMindNeuralNetwork(2, 4, 2, seed=42)
    optimizer = NexaMindSGDOptimizer(learning_rate=1.0)
    backpropagation = NexaMindBackpropagation(learning_rate=0.1)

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

    result = trainer.train(
        dataset,
        epochs=10000,
        early_stopping=False
    )

    accuracy = result["metrics"]["accuracy_percent"]

    print("Training Epochs:", result["total_epochs"])
    print("Correct Predictions:", result["metrics"]["correct"])
    print("Training Accuracy:", accuracy, "%")
    print("Final Loss:", result["final_loss"])

    assert accuracy >= 75

    print("\nPASS: Training Accuracy Test")


if __name__ == "__main__":
    run_tests()
