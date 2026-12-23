import random
from pathlib import Path


class NexaMindDatasetSplitter:

    def __init__(self, seed=42):
        self.seed = seed

    def split(
        self,
        data,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1
    ):
        if not isinstance(data, (list, tuple)):
            raise TypeError("Data must be a list or tuple")

        if not all(isinstance(item, str) for item in data):
            raise TypeError("Every dataset item must be a string")

        if not all(
            isinstance(ratio, (int, float)) and 0 <= ratio <= 1
            for ratio in (train_ratio, validation_ratio, test_ratio)
        ):
            raise ValueError("Ratios must be between 0 and 1")

        total_ratio = train_ratio + validation_ratio + test_ratio

        if abs(total_ratio - 1.0) > 1e-9:
            raise ValueError("Ratios must add up to 1")

        items = list(data)

        random.Random(self.seed).shuffle(items)

        total = len(items)

        train_end = int(total * train_ratio)
        validation_end = train_end + int(total * validation_ratio)

        train_data = items[:train_end]
        validation_data = items[train_end:validation_end]
        test_data = items[validation_end:]

        return {
            "train": train_data,
            "validation": validation_data,
            "test": test_data
        }

    def save_split(self, split_data, output_dir):
        if not isinstance(split_data, dict):
            raise TypeError("Split data must be a dictionary")

        required = ("train", "validation", "test")

        if any(key not in split_data for key in required):
            raise ValueError("Missing dataset split")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for name in required:
            if not isinstance(split_data[name], list):
                raise TypeError(f"{name} data must be a list")

            file_path = output_path / f"{name}.txt"

            with file_path.open("w", encoding="utf-8") as file:
                for text in split_data[name]:
                    if not isinstance(text, str):
                        raise TypeError("Dataset items must be strings")
                    file.write(text + "\n")

        return True

    def get_statistics(self, split_data):
        if not isinstance(split_data, dict):
            raise TypeError("Split data must be a dictionary")

        return {
            name: len(split_data[name])
            for name in ("train", "validation", "test")
        }
