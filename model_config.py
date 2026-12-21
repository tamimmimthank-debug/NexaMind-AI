
import json
from pathlib import Path


class NexaMindModelConfig:

    DEFAULT_CONFIG = {
        "model_name": "NexaMind AI",
        "version": "0.1.0",
        "language": ["Bangla", "English"],
        "vocabulary_size": 10000,
        "embedding_dimension": 128,
        "hidden_dimension": 256,
        "number_of_layers": 2,
        "maximum_sequence_length": 128,
        "learning_rate": 0.001,
        "batch_size": 16,
        "epochs": 10,
        "use_pretrained_model": False,
        "use_external_ai_api": False
    }

    def __init__(self, file_path="data/model_config.json"):
        self.file_path = Path(file_path)
        self.config = dict(self.DEFAULT_CONFIG)

        self.load()

    def load(self):
        if not self.file_path.exists():
            self.save()
            return self.config

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                saved = json.load(file)

            if isinstance(saved, dict):
                self.config.update(saved)

        except (json.JSONDecodeError, OSError):
            self.save()

        return self.config

    def save(self):
        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(
                self.config,
                file,
                ensure_ascii=False,
                indent=2
            )

        return True

    def get(self, key, default=None):
        return self.config.get(key, default)

    def update(self, key, value):
        if key not in self.DEFAULT_CONFIG:
            return False

        self.config[key] = value
        self.save()

        return True

    def get_all(self):
        return dict(self.config)

    def reset(self):
        self.config = dict(self.DEFAULT_CONFIG)
        self.save()

        return self.config
