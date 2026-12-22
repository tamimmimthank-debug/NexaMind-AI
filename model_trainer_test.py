
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Trainer Regression Test ===")

    model = NexaMindNeuralNetwork(2, 4, 2, seed=42)
    optimizer = NexaMindSGDOptimizer(learning_rate=1.0)
    backpropagation = NexaMindBackpropagation(learning_rate=0.1)

    trainer = NexaMindModelTrainer(
        model,
        optimizer,
        backpropagation
    )

    dataset = [
        {"inputs": [0.0, 0.0], "targets": [1.0, 0.0]},
        {"inputs": [0.0, 1.0], "targets": [0.0, 1.0]},
        {"inputs": [1.0, 0.0], "targets": [0.0, 1.0]},
        {"inputs": [1.0, 1.0], "targets": [1.0, 0.0]}
    ]

    result = trainer.train(
        dataset,
        epochs=10000,
        early_stopping=False
    )

    assert result["total_epochs"] == 10000
    assert result["metrics"]["accuracy_percent"] == 100.0
    assert result["final_loss"] < 0.001
    assert result["optimizer"]["optimization_steps"] == 880000

    for sample in dataset:
        prediction = model.predict(sample["inputs"])
        predicted_class = max(
            range(len(prediction)),
            key=lambda i: prediction[i]
        )
        actual_class = max(
            range(len(sample["targets"])),
            key=lambda i: sample["targets"][i]
        )

        assert predicted_class == actual_class

    print("Epoch:", result["total_epochs"])
    print("Accuracy:", result["metrics"]["accuracy_percent"], "%")
    print("Final Loss:", result["final_loss"])
    print("Optimizer Steps:", result["optimizer"]["optimization_steps"])
    print("\nসব Regression Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
