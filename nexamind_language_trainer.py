import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW


class NexaMindLanguageTrainer:

    def __init__(
        self,
        model,
        tokenizer,
        learning_rate=0.0003,
        batch_size=8
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.learning_rate = learning_rate
        self.batch_size = batch_size

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.history = []

    def prepare_dataset(self, texts):

        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("Texts must be a non-empty list")

        sequences = []

        eos_id = self.tokenizer.vocab[
            self.tokenizer.EOS
        ]

        for text in texts:
            ids = self.tokenizer.encode(
                text,
                add_special_tokens=False
            )

            ids.append(eos_id)
            sequences.extend(ids)

        sequence_length = self.model.max_seq_len

        inputs = []
        targets = []

        for start in range(
            0,
            len(sequences) - sequence_length,
            sequence_length
        ):
            chunk = sequences[
                start:start + sequence_length + 1
            ]

            if len(chunk) == sequence_length + 1:
                inputs.append(chunk[:-1])
                targets.append(chunk[1:])

        if not inputs:
            raise ValueError(
                "Not enough tokens for training. Add more text."
            )

        return TensorDataset(
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long)
        )

    def train(
        self,
        texts,
        epochs=5,
        batch_size=None
    ):

        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")

        dataset = self.prepare_dataset(texts)

        loader = DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=True
        )

        self.model.train()
        self.history = []

        for epoch in range(epochs):

            total_loss = 0.0
            total_batches = 0

            for inputs, targets in loader:

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                self.optimizer.zero_grad()

                result = self.model(inputs, targets)

                loss = result["loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError("Training loss is not finite")

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                self.optimizer.step()

                total_loss += loss.item()
                total_batches += 1

            average_loss = total_loss / total_batches

            self.history.append({
                "epoch": epoch + 1,
                "average_loss": average_loss
            })

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.6f}"
            )

        return {
            "history": self.history,
            "total_epochs": epochs,
            "final_loss": self.history[-1]["average_loss"],
            "training_samples": len(dataset)
        }

    def save_checkpoint(self, path="data/nexamind_language_model.pt"):

        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history
        }, path)

        return True

    def load_checkpoint(self, path="data/nexamind_language_model.pt"):

        from pathlib import Path

        path = Path(path)

        if not path.is_file():
            return False

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.history = checkpoint.get("history", [])

        return True
