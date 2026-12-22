import math
from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Numerical Stability Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    test_inputs = [
        [0.0, 0.0],
        [1.0, 1.0],
        [0.000001, 0.999999],
        [0.5, 0.5],
        [0.999999, 0.000001],
    ]

    for inputs in test_inputs:
        output = model.predict(inputs)

        assert len(output) == 2
        assert all(math.isfinite(value) for value in output)
        assert all(0.0 <= value <= 1.0 for value in output)

    print("PASS: Finite Number Validation")

    for inputs in test_inputs:
        first = list(model.predict(inputs))
        second = list(model.predict(inputs))

        assert all(
            math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(first, second)
        )

    print("PASS: Numerical Repeatability")

    for value in [0.0, 0.000001, 0.5, 0.999999, 1.0]:
        output = model.predict([value, 1.0 - value])

        assert all(math.isfinite(v) for v in output)

    print("PASS: Boundary Numerical Stability")

    print("\nসব Numerical Stability Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
