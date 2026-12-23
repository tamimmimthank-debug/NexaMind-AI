from torch.utils.data import DataLoader


class NexaMindDataLoader:

    def __init__(
        self,
        dataset,
        batch_size=8,
        shuffle=True,
        drop_last=False,
        num_workers=0
    ):

        if dataset is None:
            raise ValueError("Dataset cannot be None")

        if not hasattr(dataset, "__len__"):
            raise TypeError("Invalid dataset")

        if not hasattr(dataset, "__getitem__"):
            raise TypeError("Dataset must support indexing")

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if not isinstance(num_workers, int) or num_workers < 0:
            raise ValueError("Invalid number of workers")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.num_workers = num_workers

        collate_fn = getattr(dataset, "collate_fn", None)

        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            num_workers=self.num_workers,
            collate_fn=collate_fn
        )

    def __iter__(self):
        return iter(self.loader)

    def __len__(self):
        return len(self.loader)

    def get_statistics(self):

        total_samples = len(self.dataset)
        total_batches = len(self.loader)

        return {
            "total_samples": total_samples,
            "total_batches": total_batches,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "num_workers": self.num_workers
        }

    def get_dataset(self):
        return self.dataset

    def get_loader(self):
        return self.loader
