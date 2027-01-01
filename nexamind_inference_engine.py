
import os
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_model_checkpoint import NexaMindModelCheckpoint
from nexamind_text_generator import NexaMindTextGenerator


class NexaMindInferenceEngine:

    def __init__(
        self,
        max_seq_len=128,
        d_model=128,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        device=None
    ):
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        storage_dir = Path(
            os.environ.get(
                "NEXAMIND_STORAGE_DIR",
                "data/persistent_model"
            )
        )

        self.tokenizer_path = (
            storage_dir / "nexamind_vocab.json"
        )

        self.checkpoint_path = (
            storage_dir / "transformer_checkpoint.pt"
        )

        self.tokenizer = None
        self.model = None
        self.generator = None
        self.loaded = False
        self.architecture = None

    def load(self):

        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer not found: {self.tokenizer_path}"
            )

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        tokenizer = NexaMindTokenizer()

        if not tokenizer.load(self.tokenizer_path):
            raise RuntimeError(
                "Tokenizer could not be loaded."
            )

        if not tokenizer.vocab:
            raise RuntimeError(
                "Tokenizer vocabulary is empty."
            )

        checkpoint = NexaMindModelCheckpoint(
            self.checkpoint_path
        )

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        try:
            saved = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True
            )
        except TypeError:
            saved = torch.load(
                self.checkpoint_path,
                map_location="cpu"
            )

        if not isinstance(saved, dict):
            raise ValueError("Invalid checkpoint format")

        metadata = saved.get("metadata") or {}

        if not isinstance(metadata, dict):
            raise ValueError("Invalid checkpoint metadata")

        vocab_size = len(tokenizer.vocab)

        if "vocab_size" in metadata:
            if metadata["vocab_size"] != vocab_size:
                raise ValueError(
                    "Tokenizer vocabulary size does not match checkpoint."
                )

        architecture = {
            "d_model": metadata.get(
                "d_model", self.d_model
            ),
            "nhead": metadata.get(
                "nhead", self.nhead
            ),
            "num_layers": metadata.get(
                "num_layers", self.num_layers
            ),
            "max_seq_len": metadata.get(
                "max_seq_len", self.max_seq_len
            ),
            "dropout": metadata.get(
                "dropout", self.dropout
            )
        }

        model = NexaMindTransformer(
            vocab_size=vocab_size,
            d_model=architecture["d_model"],
            nhead=architecture["nhead"],
            num_layers=architecture["num_layers"],
            max_seq_len=architecture["max_seq_len"],
            dropout=architecture["dropout"]
        )

        model.to(self.device)

        checkpoint_info = checkpoint.load(
            model=model,
            map_location=self.device
        )

        model.eval()

        generator = NexaMindTextGenerator(
            model=model,
            tokenizer=tokenizer
        )

        self.tokenizer = tokenizer
        self.model = model
        self.generator = generator
        self.architecture = architecture
        self.loaded = True

        return {
            "success": True,
            "device": str(self.device),
            "vocab_size": vocab_size,
            "architecture": architecture,
            "checkpoint": str(self.checkpoint_path),
            "epoch": checkpoint_info["epoch"],
            "global_step": checkpoint_info["global_step"]
        }

    def generate(
        self,
        prompt,
        max_new_tokens=50,
        temperature=1.0,
        top_k=None
    ):

        if not self.loaded:
            raise RuntimeError(
                "Inference engine is not loaded."
            )

        return self.generator.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

    def is_loaded(self):
        return self.loaded

    def unload(self):
        self.generator = None
        self.model = None
        self.tokenizer = None
        self.architecture = None
        self.loaded = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return True
