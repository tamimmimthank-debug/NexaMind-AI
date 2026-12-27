
import json
import os
import tempfile
import unicodedata
from pathlib import Path


class NexaMindTokenizer:

    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    DEFAULT_FILENAME = "nexamind_vocab.json"

    def __init__(self):
        self.special_tokens = [
            self.PAD, self.UNK, self.BOS, self.EOS
        ]

        self.vocab = {
            token: index
            for index, token in enumerate(self.special_tokens)
        }

        self.reverse_vocab = {
            index: token for token, index in self.vocab.items()
        }

    @classmethod
    def _default_path(cls):
        storage_dir = os.environ.get(
            "NEXAMIND_STORAGE_DIR",
            "data"
        )
        return Path(storage_dir) / cls.DEFAULT_FILENAME

    def tokenize(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        tokens = []
        current = ""

        for char in text:
            category = unicodedata.category(char)

            if category[0] in ("L", "N", "M") or char == "_":
                current += char
            else:
                if current:
                    tokens.append(current)
                    current = ""

                if not char.isspace():
                    tokens.append(char)

        if current:
            tokens.append(current)

        return tokens

    def train(self, texts, min_frequency=1):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        if not isinstance(min_frequency, int) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")

        frequencies = {}

        for text in texts:
            for token in self.tokenize(text):
                frequencies[token] = frequencies.get(token, 0) + 1

        self.vocab = {
            token: index
            for index, token in enumerate(self.special_tokens)
        }

        for token in sorted(frequencies):
            if frequencies[token] >= min_frequency:
                self.vocab[token] = len(self.vocab)

        self.reverse_vocab = {
            index: token for token, index in self.vocab.items()
        }

        return len(self.vocab)

    def encode(self, text, add_special_tokens=True):
        ids = [
            self.vocab.get(token, self.vocab[self.UNK])
            for token in self.tokenize(text)
        ]

        if add_special_tokens:
            ids = [self.vocab[self.BOS]] + ids + [self.vocab[self.EOS]]

        return ids

    def decode(self, ids, skip_special_tokens=True):
        tokens = []

        for token_id in ids:
            token = self.reverse_vocab.get(int(token_id), self.UNK)

            if skip_special_tokens and token in self.special_tokens:
                continue

            tokens.append(token)

        text = ""
        previous_token = None

        for token in tokens:
            if not token:
                continue

            category = unicodedata.category(token[0])

            is_word = (
                category[0] in ("L", "N", "M")
                or token[0] == "_"
            )

            if text and is_word:
                if previous_token:
                    previous_category = unicodedata.category(
                        previous_token[-1]
                    )

                    if previous_category[0] in ("L", "N", "M"):
                        text += " "
                    elif previous_category in ("Ps", "Pi"):
                        pass
                    else:
                        text += " "

            text += token
            previous_token = token

        return text

    def save(self, path=None):
        path = Path(path) if path is not None else self._default_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                suffix=".tmp",
                delete=False
            ) as file:
                temporary_path = Path(file.name)

                json.dump(
                    self.vocab,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, path)
            return True

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def load(self, path=None):
        path = Path(path) if path is not None else self._default_path()

        if not path.is_file():
            return False

        try:
            with path.open("r", encoding="utf-8") as file:
                vocab = json.load(file)

            if not isinstance(vocab, dict):
                return False

            if any(token not in vocab for token in self.special_tokens):
                return False

            ids = list(vocab.values())

            if (
                not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)
                or len(set(ids)) != len(ids)
                or set(ids) != set(range(len(ids)))
            ):
                return False

            self.vocab = vocab
            self.reverse_vocab = {
                index: token for token, index in vocab.items()
            }

            return True

        except (OSError, json.JSONDecodeError, ValueError):
            return False
