from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Reliability Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    test_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5]
    ]

    baseline = [
        list(model.predict(inputs))
        for inputs in test_inputs
    ]

    print("Baseline তৈরি হয়েছে")

    for cycle in range(1000):
        for inputs in test_inputs:
            output = model.predict(inputs)

            assert len(output) == 2
            assert all(
                isinstance(value, (int, float))
                and 0 <= value <= 1
                for value in output
            )

    print("PASS: Long Run Reliability")

    for index, inputs in enumerate(test_inputs):
        output = list(model.predict(inputs))
        assert output == baseline[index]

    print("PASS: Prediction Consistency")

    print("মোট Prediction:", 5000)
    print("\nসব Model Reliability Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
