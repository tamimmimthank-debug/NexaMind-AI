from pathlib import Path

from nexamind_dataset import NexaMindDataset
from nexamind_dataset_cleaner import NexaMindDatasetCleaner
from nexamind_dataset_validator import NexaMindDatasetValidator
from nexamind_dataset_splitter import NexaMindDatasetSplitter


class NexaMindDatasetPipeline:

    def __init__(self, data_path="data", seed=42):
        self.dataset = NexaMindDataset(data_path)
        self.cleaner = NexaMindDatasetCleaner()
        self.validator = NexaMindDatasetValidator()
        self.splitter = NexaMindDatasetSplitter(seed=seed)

    def process(
        self,
        output_dir="processed_data",
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1
    ):
        # 1. Load
        texts = self.dataset.load_all()

        # 2. Clean
        cleaned = self.cleaner.clean_dataset(texts)

        # 3. Validate
        validation = self.validator.validate_dataset(cleaned)

        valid_texts = validation["valid_texts"]

        # 4. Split
        split_data = self.splitter.split(
            valid_texts,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            test_ratio=test_ratio
        )

        # 5. Save
        self.splitter.save_split(split_data, output_dir)

        return {
            "loaded_count": len(texts),
            "cleaned_count": len(cleaned),
            "valid_count": validation["valid_count"],
            "invalid_count": validation["invalid_count"],
            "split_statistics": self.splitter.get_statistics(split_data),
            "output_dir": str(Path(output_dir))
        }
