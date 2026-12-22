
from neural_network import NexaMindNeuralNetwork
from model_health_check import NexaMindModelHealthCheck


def run_tests():
    print("=== NexaMind Model Integrity Test ===")

    model = NexaMindNeuralNetwork(
        input_size=2,
        hidden_size=4,
        output_size=2
    )

    checker = NexaMindModelHealthCheck()

    result = checker.check_model(model)

    assert isinstance(result, dict)
    print("PASS: Health Result Type")

    assert result["overall_status"] is True
    print("PASS: Initial Model Health")

    prediction = model.predict([0.5, 0.8])

    assert len(prediction) == 2
    assert all(0 <= value <= 1 for value in prediction)
    print("PASS: Prediction Integrity")

    architecture = model.get_architecture()

    assert architecture["input_size"] == 2
    assert architecture["hidden_size"] == 4
    assert architecture["output_size"] == 2
    print("PASS: Architecture Integrity")

    print("\nসব Model Integrity Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
