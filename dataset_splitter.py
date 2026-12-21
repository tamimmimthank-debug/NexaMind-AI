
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
        total_ratio = (
            train_ratio
            + validation_ratio
            + test_ratio
        )

        if any(
            ratio < 0
            for ratio in [
                train_ratio,
                validation_ratio,
                test_ratio
            ]
        ):
            raise ValueError("অনুপাত ঋণাত্মক হতে পারবে না।")

        if abs(total_ratio - 1.0) > 0.000001:
            raise ValueError("তিনটি অনুপাতের যোগফল ১ হতে হবে।")

        if not isinstance(samples, list):
            raise TypeError("ডেটা অবশ্যই একটি লিস্ট হতে হবে।")

        data = list(samples)

        random_generator = random.Random(self.seed)
        random_generator.shuffle(data)

        total = len(data)

        train_end = int(total * train_ratio)

        validation_end = (
            train_end
            + int(total * validation_ratio)
        )

        train_data = data[:train_end]

        validation_data = data[
            train_end:validation_end
        ]

        test_data = data[validation_end:]

        return {
            "train": train_data,
            "validation": validation_data,
            "test": test_data,
            "statistics": {
                "total": total,
                "train": len(train_data),
                "validation": len(validation_data),
                "test": len(test_data)
            }
        }
