from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Regression Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    test_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5]
    ]

    baseline = {}

    for inputs in test_inputs:
        output = model.predict(inputs)

        assert len(output) == 2
        assert all(0 <= value <= 1 for value in output)

        baseline[tuple(inputs)] = list(output)

    print("PASS: Baseline Predictions")

    for inputs in test_inputs:
        output = list(model.predict(inputs))
        assert output == baseline[tuple(inputs)]

    print("PASS: Prediction Regression")

    for _ in range(100):
        for inputs in test_inputs:
            output = model.predict(inputs)
            assert len(output) == 2
            assert all(0 <= value <= 1 for value in output)

    print("PASS: Repeated Regression")

    print("\nসব Model Regression Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
