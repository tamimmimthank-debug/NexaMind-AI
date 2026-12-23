class NexaMindSequenceDataset:

    def __init__(self, sequences=None):
        self.sequences = []

        if sequences is not None:
            self.add_many(sequences)

    def add_sequence(self, sequence):
        if not isinstance(sequence, (list, tuple)):
            raise TypeError("Sequence must be a list or tuple")

        if not sequence:
            return False

        if not all(
            isinstance(token, int) and not isinstance(token, bool)
            and token >= 0
            for token in sequence
        ):
            raise ValueError("Tokens must be non-negative integers")

        self.sequences.append(list(sequence))
        return True

    def add_many(self, sequences):
        if not isinstance(sequences, (list, tuple)):
            raise TypeError("Sequences must be a list or tuple")

        added = 0

        for sequence in sequences:
            if self.add_sequence(sequence):
                added += 1

        return added

    def get_all(self):
        return [list(sequence) for sequence in self.sequences]

    def get_statistics(self):
        lengths = [len(sequence) for sequence in self.sequences]

        return {
            "total_sequences": len(self.sequences),
            "total_tokens": sum(lengths),
            "average_length": (
                sum(lengths) / len(lengths) if lengths else 0
            ),
            "max_length": max(lengths, default=0),
            "min_length": min(lengths, default=0)
        }

    def pad_sequences(self, max_length, pad_token_id=0):
        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length <= 0
        ):
            raise ValueError("max_length must be positive")

        if (
            not isinstance(pad_token_id, int)
            or isinstance(pad_token_id, bool)
            or pad_token_id < 0
        ):
            raise ValueError("Invalid padding token ID")

        padded = []

        for sequence in self.sequences:
            trimmed = sequence[:max_length]
            padded.append(
                trimmed + [pad_token_id] * (max_length - len(trimmed))
            )

        return padded

    def clear(self):
        self.sequences.clear()
        return True

    def __len__(self):
        return len(self.sequences)
