import torch
from torch.utils.data import Dataset


class NexaMindTorchDataset(Dataset):

    def __init__(
        self,
        language_dataset,
        pad_token_id=0
    ):
        if language_dataset is None:
            raise ValueError("Dataset cannot be None")

        if not hasattr(language_dataset, "get_inputs"):
            raise TypeError("Invalid language dataset")

        if not hasattr(language_dataset, "get_targets"):
            raise TypeError("Invalid target dataset")

        self.language_dataset = language_dataset
        self.pad_token_id = int(pad_token_id)

        self.inputs = language_dataset.get_inputs()
        self.targets = language_dataset.get_targets()

        if len(self.inputs) != len(self.targets):
            raise ValueError("Input and target sizes do not match")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):

        if not isinstance(index, int):
            raise TypeError("Index must be an integer")

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        input_ids = self.inputs[index]
        target_ids = self.targets[index]

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),
            "target_ids": torch.tensor(
                target_ids,
                dtype=torch.long
            )
        }

    def get_statistics(self):

        lengths = [
            len(sequence)
            for sequence in self.inputs
        ]

        return {
            "total_samples": len(self),
            "total_input_tokens": sum(lengths),
            "average_length": (
                sum(lengths) / len(lengths)
                if lengths else 0
            ),
            "max_length": max(lengths, default=0),
            "min_length": min(lengths, default=0)
        }

    def collate_fn(self, batch):

        if not batch:
            raise ValueError("Batch cannot be empty")

        max_length = max(
            len(item["input_ids"])
            for item in batch
        )

        input_batch = []
        target_batch = []
        attention_masks = []

        for item in batch:

            inputs = item["input_ids"]
            targets = item["target_ids"]

            input_padding = max_length - len(inputs)
            target_padding = max_length - len(targets)

            padded_inputs = torch.cat([
                inputs,
                torch.full(
                    (input_padding,),
                    self.pad_token_id,
                    dtype=torch.long
                )
            ])

            padded_targets = torch.cat([
                targets,
                torch.full(
                    (target_padding,),
                    self.pad_token_id,
                    dtype=torch.long
                )
            ])

            mask = torch.cat([
                torch.ones(len(inputs), dtype=torch.long),
                torch.zeros(input_padding, dtype=torch.long)
            ])

            input_batch.append(padded_inputs)
            target_batch.append(padded_targets)
            attention_masks.append(mask)

        return {
            "input_ids": torch.stack(input_batch),
            "target_ids": torch.stack(target_batch),
            "attention_mask": torch.stack(attention_masks)
        }
