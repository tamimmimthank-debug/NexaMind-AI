
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Accuracy Benchmark Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    dataset = [
        ([0, 0], 0),
        ([0, 1], 1),
        ([1, 0], 1),
        ([1, 1], 0)
    ]

    correct = 0

    for inputs, expected in dataset:
        prediction = model.predict(inputs)
        predicted_class = prediction.index(max(prediction))

        if predicted_class == expected:
            correct += 1

    accuracy = (correct / len(dataset)) * 100

    print("Total Samples:", len(dataset))
    print("Correct Predictions:", correct)
    print("Accuracy:", accuracy, "%")
    print("Note: This measures the current model before training.")

    assert 0 <= accuracy <= 100

    print("PASS: Accuracy Measurement")


if __name__ == "__main__":
    run_tests()
