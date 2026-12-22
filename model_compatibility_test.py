from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Model Compatibility Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)
    optimizer = NexaMindSGDOptimizer(learning_rate=0.01)
    backprop = NexaMindBackpropagation(learning_rate=0.01)

    print("PASS: Module Imports")

    trainer = NexaMindModelTrainer(
        model,
        optimizer,
        backprop
    )

    print("PASS: Trainer Integration")

    dataset = [
        {"inputs": [0, 0], "targets": [1, 0]},
        {"inputs": [0, 1], "targets": [0, 1]},
        {"inputs": [1, 0], "targets": [0, 1]},
        {"inputs": [1, 1], "targets": [1, 0]}
    ]

    result = trainer.evaluate(dataset)

    assert isinstance(result, dict)
    assert "average_loss" in result
    assert "metrics" in result

    print("PASS: Evaluation Compatibility")

    output = model.predict([0.5, 0.5])

    assert len(output) == 2

    print("PASS: Prediction Compatibility")
    print("\nসব Model Compatibility Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
