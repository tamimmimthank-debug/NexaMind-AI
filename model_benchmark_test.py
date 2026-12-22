
import time
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Benchmark Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)
    inputs = [0.5, 0.8]

    runs = 10000
    start = time.perf_counter()

    for _ in range(runs):
        model.predict(inputs)

    elapsed = time.perf_counter() - start
    predictions_per_second = runs / elapsed

    print("Total Predictions:", runs)
    print("Total Time:", round(elapsed, 4), "seconds")
    print("Predictions Per Second:", round(predictions_per_second, 2))

    assert elapsed > 0
    assert predictions_per_second > 0

    print("PASS: Benchmark Measurement")
    print("\nসব Model Benchmark Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
