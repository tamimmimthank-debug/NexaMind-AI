
import os
import tempfile

from neural_network import NexaMindNeuralNetwork


def run_tests():
    print("=== NexaMind Model Save Load Test ===")

    model = NexaMindNeuralNetwork(2, 4, 2, seed=42)

    test_inputs = [0.5, 0.8]
    original_prediction = model.predict(test_inputs)

    with tempfile.TemporaryDirectory() as folder:
        file_path = os.path.join(folder, "nexamind_model.json")

        model.save(file_path)
        assert os.path.exists(file_path)
        print("PASS: Model Save")

        loaded_model = NexaMindNeuralNetwork.load(file_path)
        print("PASS: Model Load")

        loaded_prediction = loaded_model.predict(test_inputs)

        assert original_prediction == loaded_prediction
        print("PASS: Prediction Match")

        assert loaded_model.get_architecture() == model.get_architecture()
        print("PASS: Architecture Match")

    print("\nসব Save Load Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
