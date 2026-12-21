
import tempfile
from pathlib import Path

from model_manager import NexaMindModelManager


def run_tests():

    manager = NexaMindModelManager()

    with tempfile.TemporaryDirectory() as temp_dir:

        manager.model_path = str(
            Path(temp_dir) / "test_model.json"
        )

        print("১. মডেল তৈরি পরীক্ষা")

        model = manager.create_model(
            input_size=4,
            hidden_size=8,
            output_size=3
        )

        assert model is not None
        print("সফল")

        print("২. মডেল স্বাস্থ্য পরীক্ষা")

        report = manager.health_check.check_model(model)

        assert report["overall_status"] is True
        print("সফল")

        print("৩. মডেল সংরক্ষণ পরীক্ষা")

        assert manager.save() is True
        print("সফল")

        print("৪. মডেল পুনরায় লোড পরীক্ষা")

        manager.model = None

        assert manager.load() is True
        print("সফল")

        print("৫. মডেল স্ট্যাটাস পরীক্ষা")

        assert manager.get_status() == "মডেল প্রস্তুত"
        print("সফল")

    print("\nসব পরীক্ষা সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
