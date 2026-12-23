from nexamind_tokenizer import NexaMindTokenizer


class NexaMindBatchTokenizer:

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer or NexaMindTokenizer()

    def tokenize_batch(self, texts):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("Every item must be a string")

        return [
            self.tokenizer.tokenize(text)
            for text in texts
        ]

    def encode_batch(
        self,
        texts,
        add_special_tokens=True,
        padding=False,
        max_length=None,
        truncation=False
    ):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("Every item must be a string")

        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be boolean")

        if not isinstance(padding, bool):
            raise TypeError("padding must be boolean")

        if not isinstance(truncation, bool):
            raise TypeError("truncation must be boolean")

        if max_length is not None:
            if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
                raise ValueError("max_length must be a positive integer")

        encoded = [
            self.tokenizer.encode(
                text,
                add_special_tokens=add_special_tokens
            )
            for text in texts
        ]

        if max_length is not None and truncation:
            for i, ids in enumerate(encoded):
                if len(ids) > max_length:
                    ids = ids[:max_length]

                    if add_special_tokens:
                        eos_id = self.tokenizer.vocab["<EOS>"]
                        ids[-1] = eos_id

                    encoded[i] = ids

        if padding:
            target_length = (
                max_length
                if max_length is not None
                else max((len(ids) for ids in encoded), default=0)
            )

            if any(len(ids) > target_length for ids in encoded):
                raise ValueError(
                    "Sequence exceeds padding length. Enable truncation."
                )

            pad_id = self.tokenizer.vocab["<PAD>"]

            encoded = [
                ids + [pad_id] * (target_length - len(ids))
                for ids in encoded
            ]

        return encoded

    def decode_batch(self, batch_ids, skip_special_tokens=True):
        if not isinstance(batch_ids, (list, tuple)):
            raise TypeError("Batch IDs must be a list or tuple")

        return [
            self.tokenizer.decode(
                ids,
                skip_special_tokens=skip_special_tokens
            )
            for ids in batch_ids
        ]
