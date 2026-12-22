from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Architecture Validation Test ===")

    model = NexaMindNeuralNetwork(2, 8, 2)

    architecture = model.get_architecture()

    assert isinstance(architecture, dict)
    assert architecture["input_size"] == 2
    assert architecture["hidden_size"] == 8
    assert architecture["output_size"] == 2

    print("PASS: Architecture Dimensions")

    output = model.predict([0.5, 0.5])

    assert len(output) == architecture["output_size"]

    print("PASS: Output Dimension")

    assert hasattr(model, "forward")
    assert callable(model.forward)
    assert hasattr(model, "predict")
    assert callable(model.predict)

    print("PASS: Model Interface")

    print("\nসব Architecture Validation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
