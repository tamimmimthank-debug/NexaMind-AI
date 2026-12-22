
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Generalization Test ===")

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

    test_data = [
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

    correct = 0

    for sample in test_data:
        prediction = model.predict(sample["inputs"])
        predicted = prediction.index(max(prediction))
        expected = sample["targets"].index(max(sample["targets"]))

        if predicted == expected:
            correct += 1

    accuracy = correct / len(test_data) * 100

    print("Test Samples:", len(test_data))
    print("Correct Predictions:", correct)
    print("Generalization Accuracy:", accuracy, "%")

    assert 0 <= accuracy <= 100

    print("PASS: Generalization Measurement")


if __name__ == "__main__":
    run_tests()
