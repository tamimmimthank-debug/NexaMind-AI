
import time

from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Performance Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2, seed=42)
    optimizer = NexaMindSGDOptimizer(learning_rate=1.0)
    bp = NexaMindBackpropagation(learning_rate=0.1)
    trainer = NexaMindModelTrainer(model, optimizer, bp)

    dataset = [
        {"inputs": [0.0, 0.0], "targets": [1.0, 0.0]},
        {"inputs": [0.0, 1.0], "targets": [0.0, 1.0]},
        {"inputs": [1.0, 0.0], "targets": [0.0, 1.0]},
        {"inputs": [1.0, 1.0], "targets": [1.0, 0.0]}
    ]

    start = time.perf_counter()

    result = trainer.train(
        dataset,
        epochs=1000,
        early_stopping=False
    )

    elapsed = time.perf_counter() - start

    assert result["total_epochs"] == 1000
    assert result["metrics"]["total_samples"] == 4
    assert result["optimizer"]["optimization_steps"] == 168000
    assert elapsed > 0

    print("Epoch:", result["total_epochs"])
    print("Accuracy:", result["metrics"]["accuracy_percent"], "%")
    print("Final Loss:", result["final_loss"])
    print("Optimizer Steps:", result["optimizer"]["optimization_steps"])
    print("Training Time:", round(elapsed, 3), "seconds")

    print("\nPerformance Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
