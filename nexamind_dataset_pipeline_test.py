import tempfile
from pathlib import Path

from nexamind_dataset_pipeline import NexaMindDatasetPipeline


def run_tests():
    print("=== NexaMind Dataset Pipeline Tests ===")

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        data_dir = root / "raw"
        output_dir = root / "processed"

        data_dir.mkdir()

        # Create sample dataset
        with (data_dir / "data.txt").open(
            "w", encoding="utf-8"
        ) as file:
            file.write("আমি AI শিখছি\n")
            file.write("আমি AI শিখছি\n")
            file.write("NexaMind AI\n")
            file.write("   \n")
            file.write("বাংলা ভাষা\n")

            for i in range(15):
                file.write(f"Training sample {i}\n")

        pipeline = NexaMindDatasetPipeline(
            data_path=data_dir,
            seed=42
        )

        result = pipeline.process(
            output_dir=output_dir
        )

        # 1. Loaded Data
        assert result["loaded_count"] == 19
        print("PASS: Dataset Loading")

        # 2. Cleaning
        assert result["cleaned_count"] == 18
        print("PASS: Dataset Cleaning")

        # 3. Validation
        assert result["valid_count"] == 18
        assert result["invalid_count"] == 0
        print("PASS: Dataset Validation")

        # 4. Splitting
        stats = result["split_statistics"]

        assert sum(stats.values()) == 18
        print("PASS: Dataset Splitting")

        # 5. Saved Files
        for name in ("train", "validation", "test"):
            path = output_dir / f"{name}.txt"
            assert path.exists()
            assert path.is_file()

        print("PASS: Dataset File Saving")

        # 6. Saved Data Integrity
        saved_count = sum(
            len((output_dir / f"{name}.txt")
                .read_text(encoding="utf-8").splitlines())
            for name in ("train", "validation", "test")
        )

        assert saved_count == 18
        print("PASS: Saved Data Integrity")

        # 7. Output Directory
        assert result["output_dir"] == str(output_dir)
        print("PASS: Output Directory")

    print("=== ALL PIPELINE TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
