
import json
import re
import unicodedata
from pathlib import Path


class NexaMindDatasetCleaner:

    def __init__(self):
        self.cleaned_count = 0
        self.duplicate_count = 0
        self.rejected_count = 0

    def normalize(self, text):
        if not isinstance(text, str):
            return ""

        text = unicodedata.normalize("NFC", text)
        text = text.strip()
        text = re.sub(r"\s+", " ", text)

        return text.casefold()

    def is_valid_sample(self, sample):
        if not isinstance(sample, dict):
            return False

        prompt = sample.get("prompt")
        response = sample.get("response")

        if not isinstance(prompt, str):
            return False

        if not isinstance(response, str):
            return False

        if not prompt.strip() or not response.strip():
            return False

        if not self.normalize(prompt) or not self.normalize(response):
            return False

        return True

    def clean_samples(self, samples):
        cleaned = []
        rejected = []
        seen = set()

        self.cleaned_count = 0
        self.duplicate_count = 0
        self.rejected_count = 0

        if not isinstance(samples, list):
            self.rejected_count = 1

            return {
                "cleaned": [],
                "rejected": [samples],
                "statistics": self.get_statistics()
            }

        for sample in samples:

            if not self.is_valid_sample(sample):
                rejected.append(sample)
                self.rejected_count += 1
                continue

            prompt = unicodedata.normalize(
                "NFC", sample["prompt"]
            ).strip()

            response = unicodedata.normalize(
                "NFC", sample["response"]
            ).strip()

            prompt = re.sub(r"\s+", " ", prompt)
            response = re.sub(r"\s+", " ", response)

            key = (
                self.normalize(prompt),
                self.normalize(response)
            )

            if key in seen:
                self.duplicate_count += 1
                continue

            seen.add(key)

            cleaned_sample = dict(sample)
            cleaned_sample["prompt"] = prompt
            cleaned_sample["response"] = response

            cleaned.append(cleaned_sample)
            self.cleaned_count += 1

        return {
            "cleaned": cleaned,
            "rejected": rejected,
            "statistics": self.get_statistics()
        }

    def save_cleaned(
        self,
        samples,
        file_path="data/cleaned_dataset.json"
    ):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(path.suffix + ".tmp")

        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(
                samples,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_path.replace(path)

        return str(path)

    def load_dataset(self, file_path):
        path = Path(file_path)

        if not path.exists():
            return []

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError):
            return []

        return data if isinstance(data, list) else []

    def get_statistics(self):
        return {
            "cleaned": self.cleaned_count,
            "duplicates": self.duplicate_count,
            "rejected": self.rejected_count
        }
