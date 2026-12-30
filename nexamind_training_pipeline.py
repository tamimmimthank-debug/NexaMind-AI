
import os
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset
from nexamind_dataloader import NexaMindDataLoader
from nexamind_transformer import NexaMindTransformer
from nexamind_language_model_trainer import NexaMindLanguageModelTrainer
from nexamind_model_checkpoint import NexaMindModelCheckpoint


class NexaMindTrainingPipeline:

    def __init__(
        self,
        max_seq_len=128,
        d_model=128,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        learning_rate=0.001,
        batch_size=8,
        device=None
    ):
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device

        storage_dir = Path(
            os.environ.get(
                "NEXAMIND_STORAGE_DIR",
                "data/persistent_model"
            )
        )

        storage_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer_path = storage_dir / "nexamind_vocab.json"
        self.checkpoint_path = storage_dir / "transformer_checkpoint.pt"

        self.tokenizer = NexaMindTokenizer()
        self.model = None
        self.trainer = None

    def prepare_tokenizer(self, texts):

        if self.tokenizer_path.is_file():
            if self.tokenizer.load(self.tokenizer_path):
                print("Tokenizer loaded from storage.")
                return len(self.tokenizer.vocab)

        vocab_size = self.tokenizer.train(texts)

        if not self.tokenizer.save(self.tokenizer_path):
            raise RuntimeError("Tokenizer could not be saved.")

        print("New tokenizer trained and saved.")

        return vocab_size

    def train(
        self,
        texts,
        epochs=10,
        resume=True
    ):
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("Training texts must be a non-empty list.")

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError("Every training text must be non-empty.")

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("Epochs must be a positive integer.")

        vocab_size = self.prepare_tokenizer(texts)

        language_dataset = NexaMindLanguageModelDataset(
            tokenizer=self.tokenizer,
            max_length=self.max_seq_len
        )

        dataset_stats = language_dataset.prepare(texts)

        if dataset_stats["processed_texts"] == 0:
            raise RuntimeError("No usable training samples found.")

        torch_dataset = NexaMindTorchDataset(
            language_dataset,
            pad_token_id=self.tokenizer.vocab[self.tokenizer.PAD]
        )

        dataloader = NexaMindDataLoader(
            dataset=torch_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        self.model = NexaMindTransformer(
            vocab_size=vocab_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout
        )

        self.trainer = NexaMindLanguageModelTrainer(
            model=self.model,
            dataloader=dataloader,
            learning_rate=self.learning_rate,
            epochs=epochs,
            device=self.device,
            pad_token_id=self.tokenizer.vocab[self.tokenizer.PAD],
            checkpoint_path=str(self.checkpoint_path)
        )

        checkpoint = NexaMindModelCheckpoint(
            self.checkpoint_path
        )

        resumed = False

        if resume and checkpoint.exists():

            if not self.tokenizer_path.is_file():
                raise RuntimeError(
                    "Checkpoint exists but tokenizer file is missing."
                )

            self.trainer.load_checkpoint()
            resumed = True

            print(
                "Previous training restored from checkpoint."
            )

        result = self.trainer.train()

        return {
            "success": result["training_successful"],
            "resumed": resumed,
            "vocab_size": vocab_size,
            "dataset": dataset_stats,
            "training": result,
            "statistics": self.trainer.get_statistics(),
            "checkpoint_path": str(self.checkpoint_path),
            "tokenizer_path": str(self.tokenizer_path)
        }

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer

    def get_trainer(self):
        return self.trainer

    def checkpoint_exists(self):
        return self.checkpoint_path.is_file()
