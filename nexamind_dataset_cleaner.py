import re


class NexaMindDatasetCleaner:

    def __init__(self):
        self.stats = {
            "original_count": 0,
            "cleaned_count": 0,
            "removed_empty": 0,
            "removed_duplicates": 0
        }

    def clean_text(self, text):
        if not isinstance(text, str):
            return None

        text = text.strip()

        if not text:
            return None

        text = re.sub(r"\s+", " ", text)

        return text

    def clean_dataset(self, texts):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Dataset must be a list or tuple")

        self.stats = {
            "original_count": len(texts),
            "cleaned_count": 0,
            "removed_empty": 0,
            "removed_duplicates": 0
        }

        cleaned = []
        seen = set()

        for text in texts:
            cleaned_text = self.clean_text(text)

            if cleaned_text is None:
                self.stats["removed_empty"] += 1
                continue

            if cleaned_text in seen:
                self.stats["removed_duplicates"] += 1
                continue

            seen.add(cleaned_text)
            cleaned.append(cleaned_text)

        self.stats["cleaned_count"] = len(cleaned)

        return cleaned

    def get_statistics(self):
        return self.stats.copy()

    def save_dataset(self, texts, file_path):
        from pathlib import Path

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for text in texts:
                file.write(text + "\n")

        return True
