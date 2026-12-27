
import json
import os
import tempfile
from pathlib import Path

import torch


class NexaMindModelCheckpoint:

    VERSION = 1
    DEFAULT_FILENAME = "transformer_checkpoint.pt"

    def __init__(self, path=None):
        if path is None:
            storage_dir = os.environ.get(
                "NEXAMIND_STORAGE_DIR",
                "data/persistent_model"
            )
            path = Path(storage_dir) / self.DEFAULT_FILENAME

        self.path = Path(path)

    def save(
        self,
        model,
        optimizer=None,
        epoch=0,
        global_step=0,
        history=None,
        metadata=None
    ):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")

        if not isinstance(global_step, int) or global_step < 0:
            raise ValueError("global_step must be a non-negative integer")

        history = history or []
        metadata = metadata or {}

        json.dumps(history)
        json.dumps(metadata)

        checkpoint = {
            "version": self.VERSION,
            "model_state": model.state_dict(),
            "optimizer_state": (
                optimizer.state_dict()
                if optimizer is not None else None
            ),
            "epoch": epoch,
            "global_step": global_step,
            "history": history,
            "metadata": metadata,
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent,
                suffix=".tmp",
                delete=False
            ) as temp_file:
                temp_path = Path(temp_file.name)

            torch.save(checkpoint, temp_path)
            os.replace(temp_path, self.path)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return {
            "success": True,
            "path": str(self.path),
            "epoch": epoch,
            "global_step": global_step,
        }

    def load(
        self,
        model,
        optimizer=None,
        map_location="cpu",
        strict=True
    ):
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.path}"
            )

        try:
            checkpoint = torch.load(
                self.path,
                map_location=map_location,
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                self.path,
                map_location=map_location
            )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format")

        required = {
            "version",
            "model_state",
            "optimizer_state",
            "epoch",
            "global_step",
            "history",
            "metadata",
        }

        if not required.issubset(checkpoint):
            raise ValueError("Checkpoint is missing required fields")

        if checkpoint["version"] != self.VERSION:
            raise ValueError("Unsupported checkpoint version")

        if not isinstance(checkpoint["model_state"], dict):
            raise ValueError("Invalid model state")

        model.load_state_dict(
            checkpoint["model_state"],
            strict=strict
        )

        optimizer_state = checkpoint["optimizer_state"]

        if optimizer is not None and optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)

        return {
            "success": True,
            "epoch": checkpoint["epoch"],
            "global_step": checkpoint["global_step"],
            "history": checkpoint["history"],
            "metadata": checkpoint["metadata"],
            "optimizer_restored": (
                optimizer is not None and optimizer_state is not None
            ),
        }

    def exists(self):
        return self.path.is_file()

    def delete(self):
        if self.path.is_file():
            self.path.unlink()
            return True
        return False
