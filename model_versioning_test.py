from model_manager import NexaMindModelManager
from pathlib import Path
import tempfile


def run_tests():
    print("=== NexaMind Model Versioning Test ===")

    with tempfile.TemporaryDirectory() as folder:

        v1_path = str(Path(folder) / "model_v1.json")
        v2_path = str(Path(folder) / "model_v2.json")

        v1 = NexaMindModelManager()
        v1.model_path = v1_path
        v1.create_model(2, 4, 2)

        assert v1.save()
        print("PASS: Version 1 Save")

        v2 = NexaMindModelManager()
        v2.model_path = v2_path
        v2.create_model(3, 5, 1)

        assert v2.save()
        print("PASS: Version 2 Save")

        load_v1 = NexaMindModelManager()
        load_v1.model_path = v1_path

        assert load_v1.load()
        assert load_v1.model.get_architecture()["input_size"] == 2
        print("PASS: Version 1 Recovery")

        load_v2 = NexaMindModelManager()
        load_v2.model_path = v2_path

        assert load_v2.load()
        assert load_v2.model.get_architecture()["input_size"] == 3
        print("PASS: Version 2 Recovery")

        assert load_v1.model.get_architecture() != load_v2.model.get_architecture()
        print("PASS: Version Isolation")

    print("সব Model Versioning Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
