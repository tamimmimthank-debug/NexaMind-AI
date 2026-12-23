from pathlib import Path

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_text_dataset import NexaMindTextDataset


class NexaMindTokenizerTrainer:

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer or NexaMindTokenizer()
        self.training_stats = {}

    def train(
        self,
        texts,
        min_frequency=1,
        save_path=None
    ):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        if not texts:
            raise ValueError("Training dataset cannot be empty")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("Every training item must be a string")

        if (
            not isinstance(min_frequency, int)
            or isinstance(min_frequency, bool)
            or min_frequency <= 0
        ):
            raise ValueError("min_frequency must be positive")

        clean_texts = [
            text.strip()
            for text in texts
            if text.strip()
        ]

        if not clean_texts:
            raise ValueError("No valid training texts")

        vocab_size = self.tokenizer.train(
            clean_texts,
            min_frequency=min_frequency
        )

        if save_path is not None:
            self.tokenizer.save(save_path)

        self.training_stats = {
            "total_texts": len(texts),
            "valid_texts": len(clean_texts),
            "vocabulary_size": vocab_size,
            "min_frequency": min_frequency,
            "saved": save_path is not None
        }

        return dict(self.training_stats)

    def train_from_dataset(
        self,
        dataset,
        min_frequency=1,
        save_path=None
    ):
        if not isinstance(dataset, NexaMindTextDataset):
            raise TypeError("Invalid text dataset")

        return self.train(
            dataset.get_all(),
            min_frequency=min_frequency,
            save_path=save_path
        )

    def get_statistics(self):
        return dict(self.training_stats)

    def save_tokenizer(self, file_path):
        return self.tokenizer.save(file_path)

    def load_tokenizer(self, file_path):
        return self.tokenizer.load(file_path)
