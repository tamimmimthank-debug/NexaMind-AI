
import time
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Stress Test ===")

    model = NexaMindNeuralNetwork(
        input_size=2,
        hidden_size=8,
        output_size=2
    )

    start = time.time()

    for i in range(10000):
        inputs = [
            (i % 100) / 100,
            ((i * 7) % 100) / 100
        ]

        prediction = model.predict(inputs)

        assert len(prediction) == 2
        assert all(0 <= value <= 1 for value in prediction)

    elapsed = time.time() - start

    print("Total Predictions: 10000")
    print("Execution Time:", round(elapsed, 3), "seconds")
    print("PASS: Repeated Prediction Stress")
    print("PASS: Output Validation")

    print("\nসব Model Stress Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
