
import json
import unicodedata
from pathlib import Path
from collections import Counter


class NexaMindTokenizer:

    SPECIAL_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>"
    ]

    CLOSING_PUNCTUATION = set("।,.;:!?%)]}»”’")
    OPENING_PUNCTUATION = set("([{«“‘")

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = []
        self.build_vocabulary([])

    def tokenize(self, text):
        if not isinstance(text, str):
            return []

        tokens = []
        current = ""

        for char in text:
            category = unicodedata.category(char)

            if char.isspace():
                if current:
                    tokens.append(current)
                    current = ""

            elif (
                char.isalnum()
                or category.startswith("M")
                or char in ("\u200c", "\u200d")
            ):
                current += char

            else:
                if current:
                    tokens.append(current)
                    current = ""

                tokens.append(char)

        if current:
            tokens.append(current)

        return tokens

    def build_vocabulary(
        self,
        texts,
        min_frequency=1,
        max_vocab_size=None
    ):
        counter = Counter()

        for text in texts:
            counter.update(self.tokenize(text))

        self.id_to_token = list(self.SPECIAL_TOKENS)

        available_size = None

        if max_vocab_size is not None:
            available_size = max(
                0,
                max_vocab_size - len(self.SPECIAL_TOKENS)
            )

        words = [
            token
            for token, frequency in counter.most_common()
            if frequency >= min_frequency
            and token not in self.SPECIAL_TOKENS
        ]

        if available_size is not None:
            words = words[:available_size]

        self.id_to_token.extend(words)

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.id_to_token)
        }

        return len(self.id_to_token)

    def encode(self, text, add_special_tokens=False):
        tokens = self.tokenize(text)
        unknown_id = self.token_to_id["<UNK>"]

        token_ids = [
            self.token_to_id.get(token, unknown_id)
            for token in tokens
        ]

        if add_special_tokens:
            token_ids = (
                [self.token_to_id["<BOS>"]]
                + token_ids
                + [self.token_to_id["<EOS>"]]
            )

        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        tokens = []

        for token_id in token_ids:
            if not isinstance(token_id, int):
                continue

            if 0 <= token_id < len(self.id_to_token):
                token = self.id_to_token[token_id]

                if (
                    skip_special_tokens
                    and token in self.SPECIAL_TOKENS
                ):
                    continue

                tokens.append(token)

        result = ""

        for token in tokens:
            if not result:
                result = token
            elif token in self.CLOSING_PUNCTUATION:
                result += token
            elif result[-1] in self.OPENING_PUNCTUATION:
                result += token
            else:
                result += " " + token

        return result

    def save_vocab(self, file_path="data/vocabulary.json"):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                self.id_to_token,
                file,
                ensure_ascii=False,
                indent=2
            )

        return str(path)

    def load_vocab(self, file_path="data/vocabulary.json"):
        path = Path(file_path)

        if not path.exists():
            return False

        with open(path, "r", encoding="utf-8") as file:
            tokens = json.load(file)

        if not isinstance(tokens, list):
            return False

        if not all(isinstance(token, str) for token in tokens):
            return False

        if tokens[:4] != self.SPECIAL_TOKENS:
            return False

        self.id_to_token = tokens

        self.token_to_id = {
            token: index
            for index, token in enumerate(tokens)
        }

        return True

    def vocabulary_size(self):
        return len(self.id_to_token)
