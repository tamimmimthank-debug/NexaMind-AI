from nexamind_tokenizer import NexaMindTokenizer
from nexamind_sequence_dataset import NexaMindSequenceDataset


class NexaMindLanguageModelDataset:

    def __init__(self, tokenizer=None, max_length=128):
        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length < 2
        ):
            raise ValueError("max_length must be at least 2")

        self.tokenizer = tokenizer or NexaMindTokenizer()
        self.max_length = max_length
        self.inputs = NexaMindSequenceDataset()
        self.targets = NexaMindSequenceDataset()

    def prepare(self, texts):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("Every item must be a string")

        self.inputs.clear()
        self.targets.clear()

        processed = 0

        for text in texts:
            text = text.strip()

            if not text:
                continue

            token_ids = self.tokenizer.encode(
                text,
                add_special_tokens=True
            )

            if len(token_ids) < 2:
                continue

            token_ids = token_ids[:self.max_length]

            input_ids = token_ids[:-1]
            target_ids = token_ids[1:]

            if input_ids and target_ids:
                self.inputs.add_sequence(input_ids)
                self.targets.add_sequence(target_ids)
                processed += 1

        return {
            "total_texts": len(texts),
            "processed_texts": processed,
            "input_sequences": len(self.inputs),
            "target_sequences": len(self.targets),
            "max_length": self.max_length
        }

    def get_inputs(self):
        return self.inputs.get_all()

    def get_targets(self):
        return self.targets.get_all()

    def get_item(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Index must be an integer")

        if index < 0 or index >= len(self.inputs):
            raise IndexError("Dataset index out of range")

        return {
            "input_ids": self.inputs.get_all()[index],
            "target_ids": self.targets.get_all()[index]
        }

    def get_statistics(self):
        return {
            "input": self.inputs.get_statistics(),
            "target": self.targets.get_statistics(),
            "total_samples": len(self.inputs)
        }

    def clear(self):
        self.inputs.clear()
        self.targets.clear()
        return True

    def __len__(self):
        return len(self.inputs)
