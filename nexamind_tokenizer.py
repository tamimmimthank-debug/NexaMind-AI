import json
import re
from pathlib import Path


class NexaMindTokenizer:

    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    def __init__(self):
        self.special_tokens = [
            self.PAD,
            self.UNK,
            self.BOS,
            self.EOS
        ]

        self.vocab = {
            token: index
            for index, token in enumerate(self.special_tokens)
        }

        self.reverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

    def tokenize(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        return re.findall(
            r"\w+|[^\w\s]",
            text,
            flags=re.UNICODE
        )

    def train(self, texts, min_frequency=1):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        frequencies = {}

        for text in texts:
            for token in self.tokenize(text):
                frequencies[token] = (
                    frequencies.get(token, 0) + 1
                )

        self.vocab = {
            token: index
            for index, token in enumerate(self.special_tokens)
        }

        for token in sorted(frequencies):
            if frequencies[token] >= min_frequency:
                self.vocab[token] = len(self.vocab)

        self.reverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

        return len(self.vocab)

    def encode(self, text, add_special_tokens=True):
        tokens = self.tokenize(text)

        ids = [
            self.vocab.get(token, self.vocab[self.UNK])
            for token in tokens
        ]

        if add_special_tokens:
            ids = (
                [self.vocab[self.BOS]]
                + ids
                + [self.vocab[self.EOS]]
            )

        return ids

    def decode(self, ids, skip_special_tokens=True):
        tokens = []

        for token_id in ids:
            token = self.reverse_vocab.get(
                int(token_id),
                self.UNK
            )

            if skip_special_tokens and token in self.special_tokens:
                continue

            tokens.append(token)

        text = " ".join(tokens)

        return re.sub(
            r"\s+([.,!?;:।])",
            r"\1",
            text
        )

    def save(self, path="data/nexamind_vocab.json"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.vocab,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_path.replace(path)
        return True

    def load(self, path="data/nexamind_vocab.json"):
        path = Path(path)

        if not path.is_file():
            return False

        try:
            with path.open("r", encoding="utf-8") as file:
                vocab = json.load(file)

            if not isinstance(vocab, dict):
                return False

            if any(
                token not in vocab
                for token in self.special_tokens
            ):
                return False

            ids = list(vocab.values())

            if (
                not all(isinstance(i, int) and i >= 0 for i in ids)
                or len(set(ids)) != len(ids)
                or set(ids) != set(range(len(ids)))
            ):
                return False

            self.vocab = vocab
            self.reverse_vocab = {
                index: token
                for token, index in vocab.items()
            }

            return True

        except (OSError, json.JSONDecodeError, ValueError):
            return False
