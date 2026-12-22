
import tempfile
from pathlib import Path

from model_manager import NexaMindModelManager


def run_tests():
    print("=== NexaMind Model Save Load Test ===")

    manager = NexaMindModelManager()

    with tempfile.TemporaryDirectory() as folder:
        manager.model_path = str(
            Path(folder) / "nexamind_model.json"
        )

        model = manager.create_model(
            input_size=2,
            hidden_size=4,
            output_size=2
        )

        inputs = [0.5, 0.8]
        original_prediction = model.predict(inputs)

        assert manager.save() is True
        print("PASS: Model Save")

        manager.model = None

        assert manager.load() is True
        print("PASS: Model Load")

        loaded_model = manager.get_model()
        loaded_prediction = loaded_model.predict(inputs)

        assert original_prediction == loaded_prediction
        print("PASS: Prediction Match")

        assert loaded_model.get_architecture() == {
            "input_size": 2,
            "hidden_size": 4,
            "output_size": 2,
            "layers": 3
        }
        print("PASS: Architecture Match")

    print("\nসব Save Load Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
