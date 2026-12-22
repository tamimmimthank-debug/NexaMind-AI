
import random


class NexaMindDatasetSplitter:

    def __init__(self, seed=42):
        self.seed = seed

    def split(
        self,
        samples,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1
    ):
        if not isinstance(samples, list):
            raise TypeError("ডেটা অবশ্যই একটি লিস্ট হতে হবে।")

        ratios = [
            train_ratio,
            validation_ratio,
            test_ratio
        ]

        for ratio in ratios:
            if (
                not isinstance(ratio, (int, float))
                or isinstance(ratio, bool)
            ):
                raise TypeError("অনুপাত সংখ্যা হতে হবে।")

            if ratio < 0 or ratio > 1:
                raise ValueError(
                    "প্রতিটি অনুপাত ০ থেকে ১-এর মধ্যে হতে হবে।"
                )

        total_ratio = sum(ratios)

        if abs(total_ratio - 1.0) > 0.000001:
            raise ValueError(
                "তিনটি অনুপাতের যোগফল ১ হতে হবে।"
            )

        if not all(isinstance(item, dict) for item in samples):
            raise TypeError(
                "Dataset-এর প্রতিটি নমুনা Dictionary হতে হবে।"
            )

        data = list(samples)

        random_generator = random.Random(self.seed)
        random_generator.shuffle(data)

        total = len(data)

        train_end = int(total * train_ratio)
        validation_end = (
            train_end + int(total * validation_ratio)
        )

        train_data = data[:train_end]
        validation_data = data[train_end:validation_end]
        test_data = data[validation_end:]

        return {
            "train": train_data,
            "validation": validation_data,
            "test": test_data,
            "statistics": {
                "total": total,
                "train": len(train_data),
                "validation": len(validation_data),
                "test": len(test_data),
                "seed": self.seed,
                "ratios": {
                    "train": train_ratio,
                    "validation": validation_ratio,
                    "test": test_ratio
                }
            }
        }

    def get_statistics(self, result):
        if not isinstance(result, dict):
            raise TypeError("ফলাফল Dictionary হতে হবে।")

        return result.get("statistics", {})
