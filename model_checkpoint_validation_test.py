import tempfile
from pathlib import Path

from model_manager import NexaMindModelManager


def run_tests():
    print("=== NexaMind Model Checkpoint Validation Test ===")

    with tempfile.TemporaryDirectory() as folder:
        manager = NexaMindModelManager()

        manager.model_path = str(
            Path(folder) / "nexamind_model.json"
        )

        model = manager.create_model(2, 4, 2)
        inputs = [0.5, 0.8]

        original_prediction = list(model.predict(inputs))

        assert manager.save() is True
        print("PASS: Checkpoint Save")

        manager.model = None

        assert manager.load() is True
        print("PASS: Checkpoint Load")

        restored_model = manager.get_model()
        restored_prediction = list(
            restored_model.predict(inputs)
        )

        assert original_prediction == restored_prediction
        print("PASS: Prediction Recovery")

        architecture = restored_model.get_architecture()

        assert architecture == {
            "input_size": 2,
            "hidden_size": 4,
            "output_size": 2,
            "layers": 3
        }

        print("PASS: Architecture Recovery")

    print("\nসব Checkpoint Validation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
