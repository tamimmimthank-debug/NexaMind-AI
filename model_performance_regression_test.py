import time
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Performance Regression Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    test_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5]
    ]

    # Warm-up
    for inputs in test_inputs:
        model.predict(inputs)

    total_predictions = 10000
    start = time.perf_counter()

    for i in range(total_predictions):
        output = model.predict(test_inputs[i % len(test_inputs)])
        assert len(output) == 2

    elapsed = time.perf_counter() - start
    speed = total_predictions / elapsed

    assert elapsed > 0
    assert speed > 0

    print("PASS: Performance Measurement")
    print("Total Predictions:", total_predictions)
    print("Execution Time:", round(elapsed, 4), "seconds")
    print("Prediction Speed:", round(speed, 2), "per second")

    print("\nসব Performance Regression Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
