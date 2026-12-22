
from neural_network import NexaMindNeuralNetwork
from model_trainer import NexaMindModelTrainer


def run_tests():
    print("=== NexaMind Training Accuracy Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)
    trainer = NexaMindModelTrainer(model)

    dataset = [
        ([0, 0], [1, 0]),
        ([0, 1], [0, 1]),
        ([1, 0], [0, 1]),
        ([1, 1], [1, 0])
    ]

    result = trainer.train(
        dataset=dataset,
        epochs=10000,
        learning_rate=0.5
    )

    correct = 0

    for inputs, target in dataset:
        prediction = model.predict(inputs)
        predicted_class = prediction.index(max(prediction))
        expected_class = target.index(max(target))

        if predicted_class == expected_class:
            correct += 1

    accuracy = correct / len(dataset) * 100

    print("Training Epochs:", result["total_epochs"])
    print("Correct Predictions:", correct)
    print("Training Accuracy:", accuracy, "%")

    assert accuracy >= 75

    print("PASS: Training Accuracy Test")


if __name__ == "__main__":
    run_tests()
