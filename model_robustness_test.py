from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Robustness Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    test_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5],
        [0.01, 0.99],
        [0.99, 0.01],
        [0.25, 0.75],
        [0.75, 0.25]
    ]

    for inputs in test_inputs:
        output = model.predict(inputs)

        assert len(output) == 2
        assert all(
            isinstance(v, (int, float)) and 0 <= v <= 1
            for v in output
        )

        repeated = model.predict(inputs)
        assert list(output) == list(repeated)

    print("PASS: Valid Input Robustness")

    for inputs in test_inputs:
        for _ in range(100):
            output = model.predict(inputs)
            assert len(output) == 2
            assert all(0 <= v <= 1 for v in output)

    print("PASS: Repeated Input Stability")

    for value in [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0]:
        output = model.predict([value, 1 - value])

        assert len(output) == 2
        assert all(0 <= v <= 1 for v in output)

    print("PASS: Boundary Input Robustness")

    print("\nসব Model Robustness Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
