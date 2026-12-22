
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Consistency Test ===")

    model = NexaMindNeuralNetwork(
        input_size=2,
        hidden_size=4,
        output_size=2
    )

    inputs = [0.5, 0.8]

    first = model.predict(inputs)
    second = model.predict(inputs)

    assert first == second
    print("PASS: Repeat Prediction Consistency")

    assert len(first) == 2
    print("PASS: Output Size Consistency")

    assert all(0 <= value <= 1 for value in first)
    print("PASS: Output Range Consistency")

    architecture1 = model.get_architecture()
    architecture2 = model.get_architecture()

    assert architecture1 == architecture2
    print("PASS: Architecture Consistency")

    print("\nসব Model Consistency Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
