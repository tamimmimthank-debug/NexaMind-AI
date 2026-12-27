
import os
import sys
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_model_checkpoint import NexaMindModelCheckpoint


TEXTS = [
    "বাংলাদেশের রাজধানী ঢাকা।",
    "NexaMind একটি স্বাধীন AI প্রকল্প।",
    "NexaMind নিজস্ব মডেল ব্যবহার করে।"
]

MODEL_CONFIG = {
    "d_model": 32,
    "nhead": 4,
    "num_layers": 2,
    "max_seq_len": 64,
    "dropout": 0.0
}


def build_model(vocab_size):
    return NexaMindTransformer(
        vocab_size=vocab_size,
        **MODEL_CONFIG
    )


def run_tests():
    print("=== Persistent Storage Tests ===", flush=True)

    storage_dir = Path(
        os.environ.get(
            "NEXAMIND_STORAGE_DIR",
            "data/persistent_model"
        )
    ).expanduser()

    storage_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = storage_dir / "vocab.json"
    checkpoint_path = storage_dir / "transformer.pt"

    checkpoint = NexaMindModelCheckpoint(checkpoint_path)

    verify_existing = "--verify-existing" in sys.argv

    if verify_existing:
        print("MODE: Verify Existing Storage", flush=True)

        assert vocab_path.is_file(), "Tokenizer file missing"
        assert checkpoint.exists(), "Model checkpoint missing"

        tokenizer = NexaMindTokenizer()
        assert tokenizer.load(vocab_path)
        print("PASS: Persistent Tokenizer Loaded", flush=True)

        model = build_model(len(tokenizer.vocab))
        loaded = checkpoint.load(model)

        assert loaded["success"] is True
        assert loaded["metadata"]["vocab_size"] == len(tokenizer.vocab)
        print("PASS: Persistent Model Loaded", flush=True)

    else:
        print("MODE: Create Persistent Storage", flush=True)

        tokenizer = NexaMindTokenizer()
        tokenizer.train(TEXTS)

        assert tokenizer.save(vocab_path)
        print("PASS: Tokenizer Saved", flush=True)

        model = build_model(len(tokenizer.vocab))

        checkpoint.save(
            model,
            epoch=0,
            global_step=0,
            history=[],
            metadata={
                "vocab_size": len(tokenizer.vocab),
                **MODEL_CONFIG
            }
        )

        assert checkpoint.exists()
        print("PASS: Model Checkpoint Saved", flush=True)

        tokenizer = NexaMindTokenizer()
        assert tokenizer.load(vocab_path)

        model = build_model(len(tokenizer.vocab))
        loaded = checkpoint.load(model)

        assert loaded["success"] is True
        print("PASS: Fresh Instance Reloaded", flush=True)

    # Verify that the loaded model can execute.
    model.eval()

    input_ids = torch.tensor(
        [tokenizer.encode("NexaMind একটি AI প্রকল্প।")],
        dtype=torch.long
    )

    with torch.no_grad():
        logits = model(input_ids)

    assert torch.is_tensor(logits)
    assert logits.shape[0] == 1
    assert logits.shape[-1] == len(tokenizer.vocab)
    assert torch.isfinite(logits).all()

    print("PASS: Loaded Model Execution", flush=True)
    print("Storage Directory:", storage_dir.resolve(), flush=True)

    print(
        "=== PERSISTENT STORAGE TESTS PASSED ===",
        flush=True
    )


if __name__ == "__main__":
    run_tests()
