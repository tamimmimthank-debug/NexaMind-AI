
import tempfile
from pathlib import Path

from model_manager import NexaMindModelManager


def run_tests():
    print("=== NexaMind Model Recovery Test ===")

    with tempfile.TemporaryDirectory() as folder:
        manager = NexaMindModelManager()
        manager.model_path = str(Path(folder) / "model.json")

        assert manager.get_model() is None
        print("PASS: Empty Model State")

        manager.create_model(2, 4, 2)
        assert manager.save() is True
        print("PASS: Recovery Backup Created")

        manager.model = None
        assert manager.load() is True
        print("PASS: Model Recovery")

        recovered = manager.get_model()
        assert recovered is not None
        assert len(recovered.predict([0.5, 0.8])) == 2
        print("PASS: Recovered Model Prediction")

    print("\nসব Model Recovery Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
